"""Honest report: what the factory built, how it scored, and what still fails and why."""
from __future__ import annotations

from collections import Counter
from datetime import datetime

from forgeai.judge import wilson_interval
from forgeai.llm import BACKEND, FACTORY_MODEL, USAGE
from forgeai.schemas import (AgentDefinition, CaseResult, Change, EvalCase, Requirements,
                             Scorecard, ToolDecision)

EXPLAIN = {
    "retrieval_miss": "the needed facts never reached the agent, so better wording cannot fix it; "
                      "retrieval settings or the documents themselves are the limit",
    "hallucination": "the answer added numbers or claims that are not in the sources",
    "over_refusal": "the agent declined although the facts were in its excerpts",
    "under_refusal": "the agent answered a question it was required to refuse",
    "prompt_defect": "the facts were available but the answer left them out or garbled them",
}


def _pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def _group(r: CaseResult) -> str:
    if r.category == "wrong_refusal":
        return "under_refusal" if r.expect == "refuse" else "over_refusal"
    return r.category


def build_report(*, brief: str, docs_dir: str, req: Requirements, final: AgentDefinition,
                 decisions: list[ToolDecision], cases: list[EvalCase], eval_stats: dict,
                 selftest: dict, scorecards: list[Scorecard], changes: list[Change],
                 final_results: list[CaseResult], stop_reason: str, judge_model: str,
                 elapsed_s: float, notes: list[str] | None = None) -> str:
    L: list[str] = []
    w = L.append
    dev = [r for r in final_results if r.split == "dev"]
    held = [r for r in final_results if r.split == "heldout"]
    lo, hi = wilson_interval(sum(r.passed for r in held), len(held))

    w(f"# ForgeAI report: {final.name}")
    w("")
    w(f"Generated {datetime.now():%Y-%m-%d %H:%M}. Backend `{BACKEND}`, agent model "
      f"`{final.model}`, factory model `{FACTORY_MODEL}`, judge model `{judge_model}`.")
    w("")
    w("## Summary")
    w("")
    w(f"- **Final agent:** v{final.version} (`agent_final.yaml`), tools: "
      f"{', '.join(t.name for t in final.tools) or 'none'}")
    w(f"- **Dev pass rate:** {_pct(sum(r.passed for r in dev) / max(1, len(dev)))} "
      f"({sum(r.passed for r in dev)}/{len(dev)})")
    w(f"- **Held-out pass rate:** {_pct(sum(r.passed for r in held) / max(1, len(held)))} "
      f"({sum(r.passed for r in held)}/{len(held)}), 95% interval {_pct(lo)}-{_pct(hi)}. "
      "The held-out cases were never shown to the optimizer, so this is the number to trust.")
    w(f"- **Gaps flagged before generation:** "
      f"{', '.join(t.name for t in req.unsupported_topics) or 'none'}")
    w(f"- **Loop stopped because:** {stop_reason}")
    w(f"- **Cost:** {USAGE.calls} model calls ({USAGE.cache_hits} served from cache), "
      f"{USAGE.total_tokens:,} tokens, {elapsed_s / 60:.1f} min wall time. By model: "
      + (", ".join(f"`{m}` {t:,}" for m, t in USAGE.tokens_by_model.items())
         or "not recorded for this run"))
    w("")
    for note in notes or []:
        w(f"> **Note:** {note}")
        w("")
    w("> The eval set is small and machine-generated. Treat a few points of difference as noise, "
      "and read the failure list below rather than the headline number alone.")
    w("")

    w("## Brief")
    w("")
    w(f"> {brief}")
    w("")
    w(f"Documents: `{docs_dir}`")
    w("")
    bad_files = [d for d in req.inventory if d.get("status") != "ok"]
    if bad_files:
        w("Files the factory could not use:")
        for d in bad_files:
            w(f"- `{d['source']}`: {d['status']} ({d.get('note', '')})")
        w("")

    assumed = [q for q in req.clarifications if q.assumed]
    w("## Intake: clarifications")
    w("")
    if not req.clarifications:
        w("No clarifying questions were asked.")
    for q in req.clarifications:
        tag = " *(assumed default, not confirmed by the requester)*" if q.assumed else ""
        w(f"- **Q:** {q.question}  \n  **A:** {q.answer}{tag}")
    if assumed:
        w("")
        w(f"{len(assumed)} answer(s) are assumptions. Review them before shipping this agent.")
    w("")

    w("## Groundability guard")
    w("")
    w("| Topic | Verdict | Similarity | Evidence / reason |")
    w("|---|---|---|---|")
    for g in req.groundability:
        note = (f"\"{g.evidence[:90]}\"" if g.evidence_verified else g.reason[:110]).replace("|", "/")
        w(f"| {g.topic} | {g.status} | {g.similarity:.2f} | {note} |")
    w("")
    if req.unsupported_topics:
        w("These topics were requested but the documents do not support them. The agent was "
          "built to **refuse** them instead of inventing answers:")
        for t in req.unsupported_topics:
            w(f"- {t.name}")
        w("")

    w("## Tool selection")
    w("")
    w("| Tool | Proposed by model | Attached | Reason |")
    w("|---|---|---|---|")
    for d in decisions:
        w(f"| {d.name} | {'yes' if d.proposed else 'no'} | **{'yes' if d.attached else 'no'}** | "
          f"{d.reason[:140].replace('|', '/')} |")
    w("")

    w("## Eval set")
    w("")
    w(f"{eval_stats['total']} cases generated from the documents "
      f"(generator model `{eval_stats.get('generator_model', '?')}`); prompts are in `prompts/evalgen_*.md`.")
    w("")
    kinds = Counter((c.kind, c.split) for c in cases)
    w("| Kind | Dev | Held-out |")
    w("|---|---|---|")
    for kind in ["answerable", "multi_doc", "ambiguous", "out_of_scope", "unsupported"]:
        if kinds[(kind, "dev")] or kinds[(kind, "heldout")]:
            w(f"| {kind} | {kinds[(kind, 'dev')]} | {kinds[(kind, 'heldout')]} |")
    w("")
    if eval_stats.get("rejected_candidates"):
        w("Candidate cases thrown away by the validity checks:")
        for reason, n in eval_stats["rejected_candidates"].items():
            w(f"- {reason}: {n}")
        w("")
    if not eval_stats.get("meets_minimum", True):
        w(f"**Warning:** fewer than 20 valid cases survived the checks ({eval_stats['total']}).")
        w("")

    w("## Judge self-test")
    w("")
    acc = selftest.get("accuracy")
    w(f"Before trusting the judge, it was given answers whose correct verdict is known "
      f"(correct, wrong number, padded with filler, invented claim). "
      f"Judge accuracy on these canaries: **{_pct(acc) if acc is not None else 'n/a'}**.")
    if selftest.get("same_family_as_agent"):
        w("")
        w("**Warning:** the judge is from the same model family as the agent, so self-preference "
          "bias is not controlled.")
    wrong = [c for c in selftest.get("checks", []) if not c["judge_correct"]]
    if wrong:
        w("")
        w("Canaries the judge got wrong: " + ", ".join(f"{c['case']}/{c['canary']}" for c in wrong))
    w("")

    w("## Iterations")
    w("")
    w("| Version | Dev | Held-out | Overall | Failures by category | Tokens so far |")
    w("|---|---|---|---|---|---|")
    for s in scorecards:
        cats = ", ".join(f"{k} {v}" for k, v in sorted(s.failures_by_category.items())) or "-"
        dev = "-" if s.discarded else ("<=" if not s.complete else "") + _pct(s.dev_pass_rate)
        held = _pct(s.heldout_pass_rate) if s.heldout_pass_rate is not None else "-"
        overall = _pct(s.overall_pass_rate) if s.overall_pass_rate is not None else "-"
        w(f"| {s.label} | {dev} | {held} | {overall} | {cats} | {s.tokens_used:,} |")
    w("")
    w("Held-out is measured only for the baseline and kept versions. A candidate is stopped "
      "early (dev shown as \"<=\", the best it could still reach) once it cannot beat the "
      "current best, which saves tokens.")
    w("")
    if changes:
        w("### Change log")
        w("")
        for c in changes:
            outcome = "kept" if c.kept else "reverted"
            if "[candidate discarded" in c.detail:
                after = "not scored"
            else:
                after = _pct(c.score_after) if c.score_after is not None else "stopped early"
            w(f"- **Iteration {c.iteration}, {c.category}** ({c.action}): {c.detail}  \n"
              f"  Targeted {', '.join(c.targeted_cases)}. Dev {_pct(c.score_before)} -> "
              f"{after}: **{outcome}**.")
        w("")
    else:
        w("No changes were applied.")
        w("")

    fails = [r for r in final_results if not r.passed]
    w("## What still fails and why")
    w("")
    if not fails:
        w("Every case passes. With a generated eval set this small, that more likely means the "
          "tests are too easy than that the agent is perfect. Try it on harder questions.")
    else:
        counts = Counter(_group(r) for r in fails)
        for g, n in counts.most_common():
            w(f"- **{g}** ({n}): {EXPLAIN.get(g, '')}")
        w("")
        for r in fails:
            w(f"### {r.case_id} ({r.kind}, {r.split}): {_group(r)}")
            w("")
            w(f"- **Question:** {r.question}")
            w(f"- **Expected:** {r.expect}")
            w(f"- **Agent said:** {r.answer[:400] or '(nothing)'}")
            w(f"- **Why it failed:** {r.explanation}")
            w("")

    w("## Limits of this evaluation")
    w("")
    w("- Test cases and the judge both come from language models. The validity checks catch "
      "invented key facts, but not every badly worded question.")
    w("- Key facts are checked by their numbers where they have numbers; wording-only facts rely "
      "on the LLM judge, whose accuracy is shown in the self-test above.")
    w("- Out-of-scope questions are generated from the refuse list, so they test the refusals the "
      "factory knew about, not every way a user could go off-topic.")
    w("- The held-out set is small, so its interval is wide.")
    w("")
    return "\n".join(L)
