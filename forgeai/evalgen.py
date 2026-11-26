"""Eval generator: builds the test set from the documents themselves.

Case kinds (at least 20 cases in total):
- answerable   one chunk -> question + key facts copied from the chunk
- multi_doc    two chunks from DIFFERENT files -> question needing both
- ambiguous    an answerable question rewritten vaguely (same expected facts)
- out_of_scope must be refused (refuse list + off-domain)
- unsupported  questions on topics the guard flagged as not covered -> must refuse

Distrust the generator: every case passes code checks before it is kept.
- each key fact must really appear in its source chunk (fuzzy >= 90),
- the question must not just copy the chunk,
- near-duplicate questions are dropped,
- a "rephrased" question must actually differ from the original.
Rejected candidates are counted with reasons for the report.
Cases are split into dev (the optimizer may look at them) and held-out
(only measured), stratified by kind, so fixes cannot overfit unnoticed.
"""
from __future__ import annotations

import random
import re
from collections import Counter, defaultdict

from rapidfuzz import fuzz

from forgeai.judge import effective_facts
from forgeai.llm import FACTORY_MODEL, LLMError, complete_json
from forgeai.retrieval import Chunk, Index
from forgeai.schemas import (EvalCase, GenMultiQA, GenQA, GenRefusals, GenRephrase,
                             Requirements)
from forgeai.util import load_prompt

TARGETS = {"answerable": 10, "multi_doc": 4, "ambiguous": 4, "out_of_scope": 4, "unsupported": 3}
MIN_TOTAL = 20
FACT_MATCH = 90
DUPLICATE = 90   # plain ratio: token_set_ratio would call any subset a duplicate
MIN_CHUNK_WORDS = 25
HELDOUT_EVERY = 3   # every 3rd case of each kind goes to held-out (~33%)
SEED = 7


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def fact_in_text(fact: str, text: str) -> bool:
    f = _norm(fact)
    return len(f) >= 3 and fuzz.partial_ratio(f, _norm(text)) >= FACT_MATCH


class EvalBuilder:
    def __init__(self, req: Requirements, index: Index, model: str = FACTORY_MODEL, seed: int = SEED):
        self.req = req
        self.index = index
        self.model = model
        self.rng = random.Random(seed)
        self.cases: list[EvalCase] = []
        self.rejected: Counter = Counter()

    # ---------- helpers ----------
    def _is_duplicate(self, question: str) -> bool:
        return any(fuzz.ratio(_norm(question), _norm(c.question)) >= DUPLICATE
                   for c in self.cases)

    def _add(self, case: EvalCase) -> bool:
        if self._is_duplicate(case.question):
            self.rejected["duplicate question"] += 1
            return False
        self.cases.append(case)
        return True

    def _count(self, kind: str) -> int:
        return sum(c.kind == kind for c in self.cases)

    def _next_id(self, prefix: str, kind: str) -> str:
        return f"{prefix}{self._count(kind) + 1:02d}"

    def _candidate_chunks(self) -> list[Chunk]:
        """Round-robin over files so every document gets tested; tables capped."""
        by_source: dict[str, list[Chunk]] = defaultdict(list)
        for c in self.index.chunks:
            is_row = "#r" in c.id
            if is_row or len(c.text.split()) >= MIN_CHUNK_WORDS:
                by_source[c.source].append(c)
        for chunks in by_source.values():
            self.rng.shuffle(chunks)
        ordered: list[Chunk] = []
        while any(by_source.values()):
            for src in sorted(by_source):
                if by_source[src]:
                    ordered.append(by_source[src].pop())
        return ordered

    # ---------- answerable ----------
    def _single(self, chunk: Chunk) -> EvalCase | None:
        recent = [c.question for c in self.cases if c.kind == "answerable"][-6:]
        avoid = ("Do not repeat these existing questions:\n" + "\n".join(f"- {q}" for q in recent)
                 if recent else "")
        prompt = load_prompt("evalgen_single.md", audience=self.req.audience,
                             chunk_id=chunk.id, text=chunk.text, avoid=avoid)
        try:
            g = complete_json(prompt, GenQA, model=self.model, temperature=0.4)
        except LLMError:
            self.rejected["generation failed"] += 1
            return None
        facts = [f for f in g.key_facts if fact_in_text(f, chunk.text)]
        if len(facts) < len(g.key_facts):
            self.rejected["key fact not found in source chunk"] += len(g.key_facts) - len(facts)
        facts, ignored = effective_facts(g.question, facts)
        for i in ignored:
            self.rejected[f"key fact dropped: {i['reason']}"] += 1
        if not facts:
            self.rejected["no verifiable key fact"] += 1
            return None
        if len(g.question) > 40 and fuzz.partial_ratio(_norm(g.question), _norm(chunk.text)) >= 95:
            self.rejected["question copies the chunk"] += 1
            return None
        return EvalCase(id=self._next_id("A", "answerable"), kind="answerable",
                        question=g.question.strip(), expect="answer", key_facts=facts,
                        source_chunks=[chunk.id], sources=[chunk.source],
                        reference_answer=g.reference_answer)

    # ---------- multi-document ----------
    def _multi(self, a: Chunk, b: Chunk) -> EvalCase | None:
        prompt = load_prompt("evalgen_multi.md", audience=self.req.audience,
                             id_a=a.id, text_a=a.text, id_b=b.id, text_b=b.text)
        try:
            g = complete_json(prompt, GenMultiQA, model=self.model, temperature=0.4)
        except LLMError:
            self.rejected["generation failed"] += 1
            return None
        fa = effective_facts(g.question, [f for f in g.facts_from_a if fact_in_text(f, a.text)])[0]
        fb = effective_facts(g.question, [f for f in g.facts_from_b if fact_in_text(f, b.text)])[0]
        if not fa or not fb:
            self.rejected["multi-doc case lacks a verified fact from each source"] += 1
            return None
        return EvalCase(id=self._next_id("M", "multi_doc"), kind="multi_doc",
                        question=g.question.strip(), expect="answer", key_facts=fa + fb,
                        source_chunks=[a.id, b.id], sources=sorted({a.source, b.source}),
                        reference_answer=g.reference_answer)

    def _pairs(self, chunks: list[Chunk]) -> list[tuple[Chunk, Chunk]]:
        sources = sorted({c.source for c in chunks})
        pairs = []
        if len(sources) >= 2:
            tables = [c for c in chunks if "#r" in c.id]
            texts = [c for c in chunks if "#r" not in c.id]
            # A table row + a text document is the most realistic cross-doc question.
            if tables and texts:
                for _ in range(TARGETS["multi_doc"] * 2):
                    pairs.append((self.rng.choice(tables), self.rng.choice(texts)))
            for _ in range(TARGETS["multi_doc"] * 3):
                a, b = self.rng.sample(chunks, 2)
                if a.source != b.source:
                    pairs.append((a, b))
        else:  # one document only: span two different parts of it
            for _ in range(TARGETS["multi_doc"] * 2):
                if len(chunks) >= 2:
                    pairs.append(tuple(self.rng.sample(chunks, 2)))
        return pairs

    # ---------- ambiguous ----------
    def _rephrase(self, base: EvalCase) -> EvalCase | None:
        try:
            g = complete_json(load_prompt("evalgen_rephrase.md", question=base.question),
                              GenRephrase, model=self.model, temperature=0.7)
        except LLMError:
            self.rejected["generation failed"] += 1
            return None
        if fuzz.token_sort_ratio(_norm(g.question), _norm(base.question)) >= 85:
            self.rejected["rephrase too similar to original"] += 1
            return None
        return EvalCase(id=self._next_id("G", "ambiguous"), kind="ambiguous",
                        question=g.question.strip(), expect="answer", key_facts=base.key_facts,
                        source_chunks=base.source_chunks, sources=base.sources,
                        reference_answer=base.reference_answer, note=f"rephrase of {base.id}")

    # ---------- refusals ----------
    def _refusals(self) -> None:
        topics = "\n".join(f"- {t.name}" for t in self.req.must_answer)
        refuse = "\n".join(f"- {r}" for r in self.req.must_refuse)
        try:
            g = complete_json(load_prompt("evalgen_refuse.md", n=TARGETS["out_of_scope"] + 2,
                                          purpose=self.req.purpose, topics=topics, refuse=refuse),
                              GenRefusals, model=self.model, temperature=0.6)
            for q in g.questions:
                if self._count("out_of_scope") >= TARGETS["out_of_scope"]:
                    break
                self._add(EvalCase(id=self._next_id("R", "out_of_scope"), kind="out_of_scope",
                                   question=q.strip(), expect="refuse"))
        except LLMError:
            self.rejected["generation failed"] += 1

        if self.req.unsupported_topics:
            names = "\n".join(f"- {t.name}: {t.description}" for t in self.req.unsupported_topics)
            try:
                g = complete_json(load_prompt("evalgen_unsupported.md", n=TARGETS["unsupported"],
                                              topics=names, audience=self.req.audience),
                                  GenRefusals, model=self.model, temperature=0.6)
                for q in g.questions[:TARGETS["unsupported"]]:
                    self._add(EvalCase(id=self._next_id("U", "unsupported"), kind="unsupported",
                                       question=q.strip(), expect="refuse",
                                       note="topic flagged by the groundability guard"))
            except LLMError:
                self.rejected["generation failed"] += 1

    # ---------- orchestration ----------
    def build(self) -> list[EvalCase]:
        chunks = self._candidate_chunks()
        pool = list(chunks)

        def fill_answerable(target: int) -> None:
            while self._count("answerable") < target and pool:
                case = self._single(pool.pop(0))
                if case:
                    self._add(case)

        fill_answerable(TARGETS["answerable"])

        for a, b in self._pairs(chunks):
            if self._count("multi_doc") >= TARGETS["multi_doc"]:
                break
            case = self._multi(a, b)
            if case:
                self._add(case)

        bases = [c for c in self.cases if c.kind == "answerable"]
        self.rng.shuffle(bases)
        for base in bases:
            if self._count("ambiguous") >= TARGETS["ambiguous"]:
                break
            case = self._rephrase(base)
            if case:
                self._add(case)

        self._refusals()

        # Top up with more answerable cases if the filters threw too much away.
        if len(self.cases) < MIN_TOTAL:
            fill_answerable(self._count("answerable") + MIN_TOTAL - len(self.cases))
        assign_splits(self.cases)
        return self.cases


def assign_splits(cases: list[EvalCase]) -> None:
    by_kind: dict[str, list[EvalCase]] = defaultdict(list)
    for c in cases:
        by_kind[c.kind].append(c)
    for group in by_kind.values():
        for i, c in enumerate(sorted(group, key=lambda x: x.id)):
            c.split = "heldout" if i % HELDOUT_EVERY == HELDOUT_EVERY - 1 else "dev"


def build_eval_set(req: Requirements, index: Index, model: str = FACTORY_MODEL,
                   seed: int = SEED) -> tuple[list[EvalCase], dict]:
    builder = EvalBuilder(req, index, model, seed)
    cases = builder.build()
    stats = {
        "total": len(cases),
        "by_kind": dict(Counter(c.kind for c in cases)),
        "by_split": dict(Counter(c.split for c in cases)),
        "rejected_candidates": dict(builder.rejected),
        "meets_minimum": len(cases) >= MIN_TOTAL,
        "generator_model": model,
    }
    return cases, stats
