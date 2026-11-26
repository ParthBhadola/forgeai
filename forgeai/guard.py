"""Groundability guard: flag requested topics the documents cannot support.

For each must-answer topic:
1. Retrieve the top chunks (hybrid) and record the best dense similarity.
2. A judge model (a different family from the agent) labels the topic
   supported / partial / unsupported and must quote ONE supporting sentence.
3. Code verifies the quote really exists in the retrieved chunks (fuzzy match).
   A verdict without a verifiable quote becomes unsupported: strict beats
   generous, because a false "supported" turns into a hallucinated answer.
Unsupported topics leave must_answer and join must_refuse, so the generated
agent declines them. If nothing is supported, the factory stops.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from rapidfuzz import fuzz

from forgeai.llm import JUDGE_MODEL, LLMError, complete_json
from forgeai.retrieval import Hit, build_index
from forgeai.schemas import GroundVerdict, Groundability, Requirements, Topic
from forgeai.util import load_prompt, read_json, write_json

GUARD_TOP_K = 4
QUOTE_MATCH = 85        # rapidfuzz partial_ratio threshold
MIN_QUOTE_CHARS = 15    # a 3-word "quote" proves nothing


class GuardError(Exception):
    """Raised when the documents support none of the requested topics."""


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def quote_found(quote: str, hits: list[Hit]) -> bool:
    q = _norm(quote)
    if len(q) < MIN_QUOTE_CHARS:
        return False
    return any(fuzz.partial_ratio(q, _norm(h.chunk.text)) >= QUOTE_MATCH for h in hits)


def check_topic(index, topic: Topic) -> Groundability:
    query = f"{topic.name}: {topic.description}"
    hits = index.search(query, top_k=GUARD_TOP_K)
    sim = round(index.best_similarity(query), 3)
    sources = sorted({h.chunk.source for h in hits})
    if not hits:
        return Groundability(topic=topic.name, status="unsupported", similarity=sim,
                             reason="No matching text in the documents.")

    excerpts = "\n\n".join(f"[{h.chunk.id}]\n{h.chunk.text}" for h in hits)
    prompt = load_prompt("guard_check.md", topic=topic.name,
                         description=topic.description, excerpts=excerpts)
    try:
        verdict = complete_json(prompt, GroundVerdict, model=JUDGE_MODEL, temperature=0.0)
    except LLMError as exc:
        return Groundability(topic=topic.name, status="unsupported", similarity=sim,
                             sources=sources,
                             reason=f"Guard check failed, treated as unsupported: {exc}")

    verified = verdict.status != "unsupported" and quote_found(verdict.evidence, hits)
    status, reason = verdict.status, verdict.reason
    if verdict.status != "unsupported" and not verified:
        status = "unsupported"
        reason = (f"Model said '{verdict.status}' but its evidence quote is not in the "
                  f"documents. Original reason: {verdict.reason}")
    return Groundability(topic=topic.name, status=status, similarity=sim,
                         evidence=verdict.evidence if verified else "",
                         evidence_verified=verified, sources=sources, reason=reason)


def apply_guard(req: Requirements, results: list[Groundability]) -> Requirements:
    status = {r.topic: r.status for r in results}
    keep = [t for t in req.must_answer if status.get(t.name) != "unsupported"]
    dropped = [t for t in req.must_answer if status.get(t.name) == "unsupported"]
    if not keep:
        raise GuardError("The documents support none of the requested topics. "
                         "Refusing to generate an agent that would have to invent answers.")
    refuse = list(req.must_refuse)
    for t in dropped:
        rule = f"{t.name} (requested, but not covered by the provided documents)"
        if rule not in refuse:
            refuse.insert(0, rule)
    return req.model_copy(update={
        "must_answer": keep,
        "must_refuse": refuse,
        "groundability": results,
        "unsupported_topics": req.unsupported_topics + dropped,
    })


def run_guard(req: Requirements, index) -> Requirements:
    results = [check_topic(index, t) for t in req.must_answer]
    return apply_guard(req, results)


def print_guard(req: Requirements) -> None:
    marks = {"supported": "OK  ", "partial": "PART", "unsupported": "GAP "}
    for r in req.groundability:
        print(f"  [{marks[r.status]}] {r.topic[:38]:38} sim={r.similarity:.2f}  {r.reason[:70]}")
    if req.unsupported_topics:
        print("  FLAGGED - requested but not supported by the documents:")
        for t in req.unsupported_topics:
            print(f"    - {t.name}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="ForgeAI groundability guard")
    parser.add_argument("run_dir", help="a run folder created by the intake step")
    args = parser.parse_args(argv)

    run_dir = Path(args.run_dir)
    original = run_dir / "requirements.intake.json"
    source = original if original.exists() else run_dir / "requirements.json"
    req = Requirements.model_validate(read_json(source))
    if not original.exists():
        write_json(original, req)  # keep the pre-guard version for the report

    docs_dir = read_json(run_dir / "brief.json")["docs_dir"]
    index, _ = build_index(docs_dir)
    print(f"Checking {len(req.must_answer)} topics with {JUDGE_MODEL} ...")
    guarded = run_guard(req, index)
    write_json(run_dir / "requirements.json", guarded)
    print_guard(guarded)
    print(f"Saved: {run_dir / 'requirements.json'}")


if __name__ == "__main__":
    main()
