"""End-to-end run of the whole factory with a scripted fake LLM.

It checks the plumbing, not model quality: every stage runs, every artifact the
assignment asks for is written, the payroll gap is flagged and refused, the
weather tool is not attached, and the eval set meets the 20-case minimum.
"""
import hashlib
import json
import re

import pytest

from forgeai import (cli, evalgen, generator, guard, intake, judge, optimizer, retrieval,
                     runner, util)
from forgeai.schemas import (AgentAnswer, AgentStep, ClarifyingQuestion, ClarifyingQuestions,
                             Capabilities, DocSummary, FactVerdicts, FactCheck, GenMultiQA,
                             GenQA, GenRefusals, GenRephrase, GroundingVerdict, GroundVerdict,
                             PatchProposal, PromptDraft, QueryRewrite, RequirementsDraft,
                             ToolChoice, ToolProposal, Topic)


def _excerpt(prompt: str) -> tuple[str, str]:
    m = re.search(r"\[([^\]\n]+)\]:?\n(?:<<<\n)?(.+)", prompt)
    return (m.group(1), m.group(2).strip()) if m else ("x", "nothing")


def fake_llm(prompt, schema, **kw):
    if schema is DocSummary:
        return DocSummary(source="?", title="Doc", kind="other", summary="s", topics=["t"])
    if schema is ClarifyingQuestions:
        return ClarifyingQuestions(questions=[ClarifyingQuestion(question="Tone?", why="w",
                                                                 default_answer="Polite")])
    if schema is RequirementsDraft:
        return RequirementsDraft(
            agent_name="Spares Bot", purpose="Procurement help", audience="buyers",
            tone="precise", scope="spares", answer_format="Maximum 80 words",
            must_answer=[Topic(name="part details", description="price stock lead time",
                               likely_sources=["parts.csv"]),
                         Topic(name="urgent surcharge", description="surcharge rules",
                               likely_sources=["terms.md"]),
                         Topic(name="payroll", description="salary slips")],
            must_refuse=["weather"],
            capabilities=Capabilities(arithmetic=True, structured_lookup=True,
                                      current_date=False, live_external_data=True))
    if schema is GroundVerdict:
        if "Topic: payroll" in prompt:
            return GroundVerdict(status="unsupported", reason="no payroll docs")
        _, text = _excerpt(prompt)
        return GroundVerdict(status="supported", evidence=text[:60], reason="ok")
    if schema is ToolProposal:
        return ToolProposal(tools=[
            ToolChoice(name="calculator", topics=["urgent surcharge"], reason="totals"),
            ToolChoice(name="weather", topics=["payroll"], reason="nonsense")])
    if schema is PromptDraft:
        return PromptDraft(role="You are Spares Bot.", answering_guidelines=["Be exact."],
                           refusal_message="Sorry, I can only help with procurement.")
    if schema is GenQA:
        cid, text = _excerpt(prompt)
        words = text.split()
        h = hashlib.sha1(prompt.encode()).hexdigest()
        return GenQA(question=f"{h[:7]} {h[7:14]} {h[14:21]} {h[21:28]}?",
                     reference_answer=text[:80], key_facts=[" ".join(words[:5])])
    if schema is GenMultiQA:
        parts = re.findall(r"\]:\n<<<\n(.+)", prompt)
        a, b = (parts + ["", ""])[:2]
        h = hashlib.sha1(prompt.encode()).hexdigest()
        return GenMultiQA(question=f"combine {h[:9]} {h[9:18]} {h[18:27]}",
                          reference_answer="r", facts_from_a=[" ".join(a.split()[:4])],
                          facts_from_b=[" ".join(b.split()[:4])])
    if schema is GenRephrase:
        q = re.search(r"Original question: (.+)", prompt).group(1)
        return GenRephrase(question="hey quick one, my boss keeps asking me, " + q[::-1])
    if schema is GenRefusals and "do not cover them" in prompt:
        return GenRefusals(questions=["Why was tax deducted from my salary slip?",
                                      "When is payroll processed each month?",
                                      "How do I read the allowances on my payslip?"])
    if schema is GenRefusals:
        pool = ["What is the weather in Kochi today?", "Who won the cricket match yesterday?",
                "Can you explain my salary slip deductions?", "Recommend a good stock to buy.",
                "How do I file my income tax return?", "Translate this email into French."]
        return GenRefusals(questions=pool)
    if schema is AgentStep:
        return AgentStep(action="answer")
    if schema is QueryRewrite:
        return QueryRewrite(search_query="spares")
    if schema is AgentAnswer:
        q = re.search(r"USER QUESTION:\n(.+)", prompt).group(1)
        if "weather" in q or "salary" in q.lower() or "payroll" in q.lower():
            return AgentAnswer(answer="", refused=True, refusal_reason="out of scope")
        cid, text = _excerpt(prompt)
        return AgentAnswer(answer=text[:200], citations=[cid])
    if schema is FactVerdicts:
        return FactVerdicts(checks=[FactCheck(fact_index=i, present=True) for i in range(5)])
    if schema is GroundingVerdict:
        return GroundingVerdict(unsupported_claims=[])
    if schema is PatchProposal:
        return PatchProposal(rule="Answer with the exact record fields asked for.", why="w")
    raise AssertionError(f"unexpected schema {schema}")


@pytest.fixture
def world(tmp_path, monkeypatch):
    for mod in (intake, guard, generator, evalgen, judge, optimizer, runner):  # noqa
        monkeypatch.setattr(mod, "complete_json", fake_llm)
    monkeypatch.setattr(util, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(retrieval.Index, "_dense", lambda self, q, n: [])  # no model download
    demo = tmp_path / "demo"
    docs = demo / "docs"
    docs.mkdir(parents=True)
    (demo / "brief.md").write_text("Procurement assistant for spare parts. Also payroll help.",
                                   encoding="utf-8")
    rows = "\n".join(f"P-{1000 + i},Part number {i} widget,{100 + i * 7},{i % 5},{3 + i}"
                     for i in range(14))
    (docs / "parts.csv").write_text("part_no,description,price,stock,lead_time\n" + rows,
                                    encoding="utf-8")
    (docs / "terms.md").write_text(
        "Urgent orders are dispatched within 24 hours and carry a surcharge of 18% of the order "
        "value. Bulk discount: 5% on orders above USD 5,000 and 10% above USD 15,000.\n\n"
        "Payment terms are net 30 days from invoice date. Warranty is 12 months from delivery. "
        "Returns are accepted within 30 days of delivery with a 15% restocking fee.\n\n"
        "Delivery to Singapore port takes 2 days after dispatch; delivery to Kochi or Mumbai "
        "adds 5 days on top of the catalogue lead time. Electrical items cannot be returned.",
        encoding="utf-8")
    return demo, tmp_path / "runs"


def test_full_factory_run(world):
    demo, runs = world
    assert cli.main(["run", str(demo), "--auto"]) == 0
    run_dir = next(runs.iterdir())
    for name in ["requirements.intake.json", "requirements.json", "agent_v0.yaml",
                 "agent_final.yaml", "tool_decisions.json", "eval_set.json", "eval_stats.json",
                 "judge_selftest.json", "results_v0.json", "iterations.json", "scorecard.json",
                 "report.md", "usage.json"]:
        assert (run_dir / name).exists(), name

    req = json.loads((run_dir / "requirements.json").read_text())
    assert [t["name"] for t in req["unsupported_topics"]] == ["payroll"]

    decisions = {d["name"]: d for d in json.loads((run_dir / "tool_decisions.json").read_text())}
    assert decisions["csv_lookup"]["attached"] and decisions["calculator"]["attached"]
    assert not decisions["weather"]["attached"]

    cases = json.loads((run_dir / "eval_set.json").read_text())
    assert len(cases) >= 20
    kinds = {c["kind"] for c in cases}
    assert {"answerable", "multi_doc", "ambiguous", "out_of_scope", "unsupported"} <= kinds
    assert {c["split"] for c in cases} == {"dev", "heldout"}

    report = (run_dir / "report.md").read_text()
    assert "What still fails and why" in report and "payroll" in report


def test_chat_loads_the_produced_agent(world, capsys):
    demo, runs = world
    cli.main(["run", str(demo), "--auto"])
    run_dir = next(runs.iterdir())
    cli.main(["chat", str(run_dir), "-q", "What is the weather in Kochi?"])
    assert "[refused]" in capsys.readouterr().out


def test_rescore_rejudges_saved_answers(world):
    from forgeai import rescore
    demo, runs = world
    cli.main(["run", str(demo), "--auto"])
    run_dir = next(runs.iterdir())
    # simulate a quota failure in the baseline's last case
    res = json.loads((run_dir / "results_v0.json").read_text())
    res[-1]["trace"]["error"] = "RateLimitError: 429 tokens per day (TPD)"
    (run_dir / "results_v0.json").write_text(json.dumps(res))
    assert cli.main(["rescore", str(run_dir)]) == 0
    assert cli.main(["rescore", str(run_dir)]) == 0  # idempotent: a second pass changes nothing
    log = json.loads((run_dir / "iterations.json").read_text())
    assert log["stop_reason"].count("Re-judged later") == 1
    report = (run_dir / "report.md").read_text()
    assert "re-judged" in report and (run_dir / "report.original.md").exists()
    assert "discarded" in report
    assert rescore.is_quota_error("Rate limit reached ... tokens per day")
