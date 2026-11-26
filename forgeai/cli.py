"""ForgeAI command line.

  python -m forgeai run demos/hr --auto            # a folder with brief.md + docs/
  python -m forgeai run --brief "I need..." --docs path/to/folder --auto
  python -m forgeai run demos/hr --approve         # human checkpoint on the requirements
  python -m forgeai chat runs/hr-20261126-...      # chat with the produced agent

A run folder ends up holding every artifact: requirements (before and after the
guard), tool decisions, agent definitions per version, the eval set, judge
self-test, per-version results, the iteration log, scorecards and report.md.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from forgeai import llm
from forgeai.evalgen import build_eval_set
from forgeai.generator import generate_agent
from forgeai.guard import GuardError, print_guard, run_guard
from forgeai.intake import _cli_ask, run_intake
from forgeai.judge import Judge
from forgeai.optimizer import Optimizer
from forgeai.report import build_report
from forgeai.retrieval import build_index
from forgeai.schemas import Requirements
from forgeai.util import make_run_dir, read_json, write_json, write_yaml


def _say(msg: str) -> None:
    print(msg, flush=True)


def _resolve_inputs(args) -> tuple[str, Path, str]:
    if args.demo:
        demo = Path(args.demo)
        brief_file = demo / "brief.md"
        docs = demo / "docs"
        if not brief_file.exists() or not docs.is_dir():
            sys.exit(f"{demo} must contain brief.md and a docs/ folder")
        return brief_file.read_text(encoding="utf-8-sig").strip(), docs, args.name or demo.name
    if not args.docs or not (args.brief or args.brief_file):
        sys.exit("Give a demo folder, or --docs plus --brief / --brief-file")
    brief = args.brief or Path(args.brief_file).read_text(encoding="utf-8-sig").strip()
    return brief, Path(args.docs), args.name or Path(args.docs).name


def _checkpoint(run_dir: Path, req: Requirements) -> Requirements:
    path = run_dir / "requirements.json"
    _say(f"\n  CHECKPOINT: review or edit {path}")
    _say("  (scope, must_answer, must_refuse). Save the file, then press Enter to continue.")
    while True:
        input("  > ")
        try:
            return Requirements.model_validate(read_json(path))
        except Exception as exc:  # invalid edit: show why, let the user fix it
            _say(f"  The file is not valid: {str(exc)[:300]}\n  Fix it and press Enter again.")


def cmd_run(args) -> int:
    brief, docs, name = _resolve_inputs(args)
    run_dir = make_run_dir(name)
    t0 = time.time()
    _say(f"ForgeAI run -> {run_dir}")
    _say(f"backend={llm.BACKEND} agent={llm.AGENT_MODEL} factory={llm.FACTORY_MODEL} "
         f"judge={llm.JUDGE_MODEL}")
    if llm.model_family(llm.AGENT_MODEL) == llm.model_family(llm.JUDGE_MODEL):
        _say("WARNING: agent and judge are the same model family (self-preference bias).")

    _say("\n[1/7] Intake")
    req = run_intake(brief, docs, run_dir, ask=None if args.auto else _cli_ask)
    write_json(run_dir / "requirements.intake.json", req)
    _say(f"  {len(req.must_answer)} topics, {len(req.clarifications)} clarifications "
         f"({sum(q.assumed for q in req.clarifications)} assumed)")

    _say(f"  tokens so far: {llm.USAGE.total_tokens:,}")
    _say("\n[2/7] Groundability guard")
    index, _ = build_index(docs)
    try:
        req = run_guard(req, index)
    except GuardError as exc:
        write_json(run_dir / "requirements.json", req)
        (run_dir / "report.md").write_text(
            f"# ForgeAI stopped at the groundability guard\n\n{exc}\n\nBrief:\n\n> {brief}\n",
            encoding="utf-8")
        _say(f"  STOPPED: {exc}")
        return 2
    write_json(run_dir / "requirements.json", req)
    print_guard(req)
    if args.approve:
        req = _checkpoint(run_dir, req)

    _say("\n[3/7] Agent generator")
    agent, decisions = generate_agent(req, str(docs))
    write_yaml(run_dir / "agent_v0.yaml", agent)
    write_json(run_dir / "tool_decisions.json", decisions)
    for d in decisions:
        _say(f"  {'+' if d.attached else '-'} {d.name}: {d.reason[:90]}")

    _say("\n[4/7] Eval generator")
    cases, stats = build_eval_set(req, index)
    write_json(run_dir / "eval_set.json", cases)
    write_json(run_dir / "eval_stats.json", stats)
    _say(f"  {stats['total']} cases {stats['by_kind']}  split {stats['by_split']}")
    if stats["rejected_candidates"]:
        _say(f"  rejected by validity checks: {stats['rejected_candidates']}")

    _say(f"  tokens so far: {llm.USAGE.total_tokens:,}")
    _say("\n[5/7] Judge self-test")
    judge = Judge(max_words=agent.output_contract.max_words)
    chunk_text = {c.id: c.text for c in index.chunks}
    context_of = {c.id: "\n".join(chunk_text.get(i, "") for i in c.source_chunks) for c in cases}
    selftest = judge.self_test(cases, context_of)
    write_json(run_dir / "judge_selftest.json", selftest)
    _say(f"  judge accuracy on canaries: {selftest['accuracy']}")

    _say(f"\n[6/7] Evaluate + optimize (max {args.max_iterations} iterations)")
    opt = Optimizer(cases, judge, max_iterations=args.max_iterations,
                    budget_tokens=args.budget_tokens,
                    progress=_say if args.verbose else (lambda m: None if m.startswith("    ")
                                                        else _say(m)))
    final = opt.run(agent)
    for version, (results, responses) in opt.history.items():
        write_yaml(run_dir / f"agent_v{version}.yaml", opt.versions[version])
        write_json(run_dir / f"results_v{version}.json",
                   [{"result": r, "trace": {"retrieved": t.retrieved, "citations": t.citations,
                                            "invalid_citations": t.invalid_citations,
                                            "tool_calls": t.tool_calls, "error": t.error}}
                    for r, t in zip(results, responses)])
    write_yaml(run_dir / "agent_final.yaml", final)
    write_json(run_dir / "iterations.json", {"changes": opt.changes, "stop_reason": opt.stop_reason})
    write_json(run_dir / "scorecard.json", opt.scorecards)
    _say(f"  stopped: {opt.stop_reason}")
    for s in opt.scorecards:
        held = f"{s.heldout_pass_rate:.0%}" if s.heldout_pass_rate is not None else "-"
        dev = f"{'<=' if not s.complete else ''}{s.dev_pass_rate:.0%}"
        _say(f"  {s.label:20} dev {dev:6} held-out {held}")

    _say("\n[7/7] Report")
    final_results = opt.history[final.version][0]
    report = build_report(brief=brief, docs_dir=str(docs), req=req, final=final,
                          decisions=decisions, cases=cases, eval_stats=stats, selftest=selftest,
                          scorecards=opt.scorecards, changes=opt.changes,
                          final_results=final_results, stop_reason=opt.stop_reason,
                          judge_model=judge.model, elapsed_s=time.time() - t0)
    (run_dir / "report.md").write_text(report, encoding="utf-8")
    write_json(run_dir / "usage.json", llm.USAGE.snapshot())
    _say(f"  {run_dir / 'report.md'}")
    for m, t in llm.USAGE.tokens_by_model.items():
        _say(f"  tokens on {m}: {t:,}")
    _say(f"\nDone in {(time.time() - t0) / 60:.1f} min. Chat with the agent:")
    _say(f"  python -m forgeai chat {run_dir}")
    return 0


def cmd_run_safe(args) -> int:
    try:
        return cmd_run(args)
    except llm.ProviderLimitError as exc:
        _say(f"\nSTOPPED: {exc}")
        _say("Nothing was scored with a failed call. Every model answer so far is cached,")
        _say("so running the same command again later replays them instantly and continues.")
        _say(f"Tokens used this run: {llm.USAGE.total_tokens:,} ({llm.USAGE.cache_hits} cache hits).")
        return 3


def cmd_rescore(args) -> int:
    from forgeai.rescore import rescore_run
    try:
        path = rescore_run(args.run_dir, progress=_say)
    except llm.ProviderLimitError as exc:
        _say(f"STOPPED: {exc}. Run the same command again later; finished calls are cached.")
        return 3
    _say(f"Re-judged report: {path}")
    return 0


def cmd_chat(args) -> int:
    from forgeai.runner import main as chat_main
    argv = [args.agent] + (["--trace"] if args.trace else []) + \
           (["-q", args.question] if args.question else [])
    chat_main(argv)
    return 0


def main(argv: list[str] | None = None) -> int:
    # Windows consoles and redirected output may not be UTF-8: never crash on a character.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(prog="forgeai", description="The agent that builds agents")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="brief + documents -> tested agent + report")
    run.add_argument("demo", nargs="?", help="folder containing brief.md and docs/")
    run.add_argument("--brief", help="the brief as text")
    run.add_argument("--brief-file", help="file containing the brief")
    run.add_argument("--docs", help="document folder")
    run.add_argument("--name", help="label for the run folder")
    run.add_argument("--auto", action="store_true",
                     help="unattended: accept default answers to clarifying questions")
    run.add_argument("--approve", action="store_true",
                     help="pause after the guard so the requester can edit the requirements")
    run.add_argument("--max-iterations", type=int, default=3)
    run.add_argument("--budget-tokens", type=int, default=None,
                     help="stop optimizing once this many tokens are used")
    run.add_argument("-v", "--verbose", action="store_true", help="print every eval case")
    run.set_defaults(func=cmd_run_safe)

    rescore = sub.add_parser("rescore", help="re-judge a finished run's saved answers "
                                             "with the current judge (no agent calls)")
    rescore.add_argument("run_dir")
    rescore.set_defaults(func=cmd_rescore)

    chat = sub.add_parser("chat", help="chat with a produced agent")
    chat.add_argument("agent", help="run folder or agent_*.yaml")
    chat.add_argument("-q", "--question")
    chat.add_argument("--trace", action="store_true")
    chat.set_defaults(func=cmd_chat)

    args = parser.parse_args(argv)
    if getattr(args, "max_iterations", 3) > 3:
        parser.error("the assignment allows at most 3 iterations")
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
