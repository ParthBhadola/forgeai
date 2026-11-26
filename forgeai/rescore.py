"""Re-judge a finished run with the current judge, without re-running the agent.

Why this exists: the first real runs showed judge defects (facts already in the
question were required, 500.00 != 500, a 2-of-3 rounding bug) and that some
cases were "answered" by provider quota errors. Re-running the agent would
spend quota for answers we already have, so this re-scores the saved answers:

- contexts are rebuilt from the saved chunk ids (same docs, same chunking)
- tool calls are taken from the saved traces
- cases whose agent call failed on the provider's quota are NOT scored; a
  version with any such case is marked discarded instead of getting 0%
- originals are kept next to the new files (*.original.json / .md)
"""
from __future__ import annotations

import shutil
from pathlib import Path

from forgeai.judge import Judge, pass_rate
from forgeai.llm import USAGE
from forgeai.optimizer import scorecard
from forgeai.report import build_report
from forgeai.retrieval import build_index
from forgeai.runner import resolve_docs
from forgeai.schemas import (AgentDefinition, AgentResponse, CaseResult, Change, EvalCase,
                             Requirements, Scorecard, ToolCallRecord, ToolDecision)
from forgeai.util import read_json, read_yaml, write_json

QUOTA_MARKERS = ("rate limit", "rate_limit", "429", "tokens per day", "provider")


def is_quota_error(error: str) -> bool:
    e = error.lower()
    return any(m in e for m in QUOTA_MARKERS)


def _keep_original(path: Path) -> None:
    backup = path.with_name(path.stem + ".original" + path.suffix)
    if path.exists() and not backup.exists():
        shutil.copy2(path, backup)


def _load_original(path: Path):
    backup = path.with_name(path.stem + ".original" + path.suffix)
    return read_json(backup if backup.exists() else path)


def rescore_run(run_dir: str | Path, progress=print) -> Path:
    run_dir = Path(run_dir)
    brief_info = read_json(run_dir / "brief.json")
    docs_dir = str(resolve_docs(brief_info["docs_dir"]))
    req = Requirements.model_validate(read_json(run_dir / "requirements.json"))
    cases = [EvalCase.model_validate(c) for c in read_json(run_dir / "eval_set.json")]
    by_id = {c.id: c for c in cases}
    n_dev = sum(c.split == "dev" for c in cases)
    decisions = [ToolDecision.model_validate(d) for d in read_json(run_dir / "tool_decisions.json")]
    stats = read_json(run_dir / "eval_stats.json")
    iters = _load_original(run_dir / "iterations.json")  # never stack notes on a re-judged log
    old_cards = {s["version"]: s for s in _load_original(run_dir / "scorecard.json")}
    final_version = AgentDefinition.model_validate(read_yaml(run_dir / "agent_final.yaml")).version

    usage_file = run_dir / "usage.json"
    original_usage = read_json(usage_file) if usage_file.exists() else {}

    versions = sorted(int(p.stem.split("_v")[1]) for p in run_dir.glob("agent_v*.yaml"))
    judge = None
    indexes: dict[tuple, dict[str, str]] = {}
    history: dict[int, list[CaseResult]] = {}
    discarded: dict[int, int] = {}
    cards: list[Scorecard] = []

    for v in versions:
        defn = AgentDefinition.model_validate(read_yaml(run_dir / f"agent_v{v}.yaml"))
        if judge is None:
            judge = Judge(max_words=defn.output_contract.max_words)
        key = (defn.retrieval.chunk_size, defn.retrieval.chunk_overlap)
        if key not in indexes:
            index, _ = build_index(docs_dir, defn.retrieval)
            indexes[key] = {c.id: c.text for c in index.chunks}
        texts = indexes[key]

        results_path = run_dir / f"results_v{v}.json"
        raw = _load_original(results_path)
        results, saved, quota_hits = [], [], 0
        for item in raw:
            r, t = item["result"], item["trace"]
            if t.get("error") and is_quota_error(t["error"]):
                quota_hits += 1
                continue
            case = by_id[r["case_id"]]
            context = "\n\n".join(f"[{i}]\n{texts[i]}" for i in t["retrieved"] if i in texts)
            resp = AgentResponse(question=case.question, answer=r["answer"],
                                 citations=t.get("citations", []), refused=r["refused"],
                                 retrieved=t["retrieved"], context=context or "(no excerpts)",
                                 tool_calls=[ToolCallRecord.model_validate(c)
                                             for c in t.get("tool_calls", [])],
                                 invalid_citations=t.get("invalid_citations", []),
                                 error=t.get("error", ""))
            res = judge.score(case, resp)
            results.append(res)
            saved.append({"result": res, "trace": t})
        history[v] = results
        _keep_original(results_path)
        write_json(results_path, saved)

        old = old_cards.get(v, {})
        if quota_hits:
            discarded[v] = quota_hits
            label = f"v{v} (discarded: provider quota hit on {quota_hits}/{len(raw)} cases)"
            card = scorecard(defn, results, label, n_dev, complete=False)
            card.heldout_pass_rate = card.overall_pass_rate = None
            card.discarded = True
        else:
            card = scorecard(defn, results, old.get("label", f"v{v}"), n_dev,
                             complete=old.get("complete", True))
        card.tokens_used = old.get("tokens_used", card.tokens_used)
        cards.append(card)
        progress(f"  v{v}: dev {pass_rate(results, 'dev'):.0%}  held-out "
                 f"{pass_rate(results, 'heldout'):.0%}  ({card.label})")

    # Re-state each change's before/after with the re-judged scores.
    changes = [Change.model_validate(c) for c in iters["changes"]]
    best = 0
    for it in sorted({c.iteration for c in changes}):
        cand = it if it in history else None
        before = pass_rate(history[best], "dev")
        complete = cand is not None and cand not in discarded and len(
            [r for r in history[cand] if r.split == "dev"]) == n_dev
        after = pass_rate(history[cand], "dev") if complete else None
        for c in changes:
            if c.iteration == it:
                c.score_before, c.score_after = before, after
                if cand in discarded:
                    c.kept = False
                    c.detail += " [candidate discarded: provider quota ran out during its evaluation]"
        if any(c.kept for c in changes if c.iteration == it) and cand is not None:
            best = cand

    stop_reason = iters["stop_reason"]
    if discarded:
        stop_reason += (". Re-judged later: " + ", ".join(f"v{v}" for v in discarded) +
                        " hit the provider's daily token quota mid-evaluation, so those cases "
                        "were not scored and the version was discarded")
    _keep_original(run_dir / "iterations.json")
    write_json(run_dir / "iterations.json", {"changes": changes, "stop_reason": stop_reason})
    _keep_original(run_dir / "scorecard.json")
    write_json(run_dir / "scorecard.json", cards)

    # Re-run the judge self-test with the current judge.
    index, _ = build_index(docs_dir)
    text = {c.id: c.text for c in index.chunks}
    context_of = {c.id: "\n".join(text.get(i, "") for i in c.source_chunks) for c in cases}
    selftest = judge.self_test(cases, context_of)
    _keep_original(run_dir / "judge_selftest.json")
    write_json(run_dir / "judge_selftest.json", selftest)

    # The report states what the RUN cost, not this re-judging pass.
    USAGE.tokens_by_model = {}
    for k, v in original_usage.items():
        if hasattr(USAGE, k):
            setattr(USAGE, k, v)
    final = AgentDefinition.model_validate(read_yaml(run_dir / "agent_final.yaml"))
    report = build_report(
        brief=brief_info["brief"], docs_dir=brief_info["docs_dir"], req=req, final=final,
        decisions=decisions, cases=cases, eval_stats=stats, selftest=selftest, scorecards=cards,
        changes=changes, final_results=history[final_version], stop_reason=stop_reason,
        judge_model=judge.model, elapsed_s=USAGE.seconds,
        notes=["This report was re-judged after the run with a corrected judge (see "
               "KNOWN_ISSUES.md: facts already in the question, pasted table rows, 500.00 vs "
               "500, a 2-of-3 rounding bug). The agent's answers are unchanged. The original "
               "report and results are kept as *.original files."])
    _keep_original(run_dir / "report.md")
    (run_dir / "report.md").write_text(report, encoding="utf-8")
    return run_dir / "report.md"
