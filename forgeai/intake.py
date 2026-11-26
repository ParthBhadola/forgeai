"""Intake interviewer: brief + document folder -> requirements.json.

1. Inventory and per-document summaries (one small LLM call per document).
   Small documents are read whole; large ones are sampled per page.
2. At most 5 clarifying questions, each with a default answer, so the factory
   can run unattended; defaults are recorded as assumptions, not answers.
3. Structured requirements from brief + summaries + answers.
4. Deterministic clean-up: the LLM proposes, code enforces the contract.
   Requested topics are never dropped in code, so gaps reach the guard.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Callable

from forgeai.llm import FACTORY_MODEL, LLMError, complete_json
from forgeai.retrieval import DocInfo, Page, load_folder
from forgeai.schemas import (QA, ClarifyingQuestions, DocSummary, Requirements,
                             RequirementsDraft)
from forgeai.util import load_prompt, make_run_dir, write_json

MAX_QUESTIONS = 5
FULL_DOC_WORDS = 2500   # docs up to this size are summarized in full
DIGEST_WORDS = 1500     # larger docs: bounded sample
WORDS_PER_PAGE = 300
OUT_OF_SCOPE_RULE = "Any request unrelated to the assistant's scope"

AskFn = Callable[[str, str], str]  # (question, default_answer) -> answer typed by the user


# ---------- step 1: documents ----------

def digest(pages: list[Page]) -> str:
    """Tables show sample rows; small docs are sent whole; large docs are sampled per page."""
    if pages and pages[0].atomic:
        sample = "\n".join(p.text for p in pages[:5])
        return f"Table with {len(pages)} rows. First rows:\n{sample}"
    all_words = [w for p in pages for w in p.text.split()]
    if len(all_words) <= FULL_DOC_WORDS:
        return " ".join(all_words)
    words: list[str] = []
    for p in pages:
        words += p.text.split()[:WORDS_PER_PAGE]
        if len(words) >= DIGEST_WORDS:
            break
    return " ".join(words[:DIGEST_WORDS]) + " [... document continues ...]"


def summarize_docs(pages: list[Page], inventory: list[DocInfo]) -> list[DocSummary]:
    by_source: dict[str, list[Page]] = defaultdict(list)
    for p in pages:
        by_source[p.source].append(p)
    summaries = []
    for info in inventory:
        if info.status != "ok":
            continue
        prompt = load_prompt("intake_summarize.md", source=info.source, kind=info.kind,
                             pages=info.pages, words=info.words,
                             digest=digest(by_source[info.source]))
        try:
            s = complete_json(prompt, DocSummary, model=FACTORY_MODEL)
        except LLMError as exc:
            s = DocSummary(source=info.source, title=info.source, kind="other",
                           summary=f"(automatic summary failed: {exc})", topics=["unknown"])
        s.source = info.source  # identifiers come from code, never from the model
        summaries.append(s)
    return summaries


def _documents_text(summaries: list[DocSummary]) -> str:
    return "\n".join(f"- {s.source} [{s.kind}] {s.title}: {s.summary} "
                     f"Topics: {', '.join(s.topics)}" for s in summaries) or "(none readable)"


def _problems_text(inventory: list[DocInfo]) -> str:
    bad = [d for d in inventory if d.status != "ok"]
    if not bad:
        return ""
    return "Files that could not be used:\n" + "\n".join(
        f"- {d.source}: {d.status} ({d.note})" for d in bad)


# ---------- step 2: clarifying questions ----------

def interview(brief: str, summaries: list[DocSummary], inventory: list[DocInfo],
              ask: AskFn | None) -> list[QA]:
    prompt = load_prompt("intake_questions.md", brief=brief, max_questions=MAX_QUESTIONS,
                         documents=_documents_text(summaries),
                         problems=_problems_text(inventory))
    try:
        questions = complete_json(prompt, ClarifyingQuestions,
                                  model=FACTORY_MODEL).questions[:MAX_QUESTIONS]
    except LLMError:
        return []  # no questions is a valid degraded outcome
    qas = []
    for q in questions:
        reply = "" if ask is None else ask(q.question, q.default_answer).strip()
        qas.append(QA(question=q.question, answer=reply or q.default_answer, assumed=not reply))
    return qas


# ---------- steps 3 + 4: requirements ----------

def finalize(draft: RequirementsDraft, summaries: list[DocSummary], qas: list[QA],
             inventory: list[DocInfo]) -> Requirements:
    known = {s.source for s in summaries}
    seen, topics = set(), []
    for t in draft.must_answer:
        key = t.name.strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        t.likely_sources = [src for src in t.likely_sources if src in known]
        topics.append(t)

    refuse = list(dict.fromkeys(r.strip() for r in draft.must_refuse if r.strip()))
    if OUT_OF_SCOPE_RULE not in refuse:
        refuse.append(OUT_OF_SCOPE_RULE)

    data = draft.model_dump()
    data.update(must_answer=topics, must_refuse=refuse)
    return Requirements(**data, clarifications=qas, documents=summaries,
                        inventory=[asdict(d) for d in inventory])


def draft_requirements(brief: str, summaries: list[DocSummary], qas: list[QA],
                       inventory: list[DocInfo]) -> Requirements:
    clar = "\n".join(f"- Q: {qa.question}\n  A: {qa.answer}"
                     f"{' (assumed default)' if qa.assumed else ''}" for qa in qas) or "(none)"
    prompt = load_prompt("intake_requirements.md", brief=brief, clarifications=clar,
                         documents=_documents_text(summaries),
                         problems=_problems_text(inventory))
    draft = complete_json(prompt, RequirementsDraft, model=FACTORY_MODEL)  # no requirements = cannot continue: let it raise
    return finalize(draft, summaries, qas, inventory)


def run_intake(brief: str, docs_dir: Path, run_dir: Path, ask: AskFn | None) -> Requirements:
    run_dir.mkdir(parents=True, exist_ok=True)
    pages, inventory = load_folder(docs_dir)
    summaries = summarize_docs(pages, inventory)
    qas = interview(brief, summaries, inventory, ask)
    req = draft_requirements(brief, summaries, qas, inventory)
    write_json(run_dir / "requirements.json", req)
    write_json(run_dir / "brief.json", {"brief": brief, "docs_dir": str(docs_dir)})
    return req


# ---------- CLI ----------

def _cli_ask(question: str, default: str) -> str:
    print(f"\nQ: {question}\n   [Enter = {default}]")
    return input("> ")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="ForgeAI intake interviewer")
    parser.add_argument("demo", help="folder containing brief.md and docs/")
    parser.add_argument("--auto", action="store_true",
                        help="unattended: accept every default answer")
    args = parser.parse_args(argv)

    demo = Path(args.demo)
    brief = (demo / "brief.md").read_text(encoding="utf-8").strip()
    run_dir = make_run_dir(demo.name)
    req = run_intake(brief, demo / "docs", run_dir, ask=None if args.auto else _cli_ask)

    print(f"\n=== {req.agent_name} ===")
    print("Must answer:", *[f"  - {t.name} {t.likely_sources}" for t in req.must_answer], sep="\n")
    print("Must refuse:", *[f"  - {r}" for r in req.must_refuse], sep="\n")
    print("Capabilities:", req.capabilities.model_dump())
    print(f"Assumed answers: {sum(q.assumed for q in req.clarifications)}/{len(req.clarifications)}")
    print(f"Saved: {run_dir / 'requirements.json'}")


if __name__ == "__main__":
    main()