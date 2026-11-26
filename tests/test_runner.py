from forgeai import runner
from forgeai.schemas import AgentAnswer, AgentDefinition, AgentStep, RetrievalConfig, ToolSpec


def _defn(docs, tools=()):
    return AgentDefinition(
        name="Bot", description="d", docs_dir=str(docs), model="m", role="You are Bot.",
        answering_guidelines=["g"], guardrails=["r"], supported_topics=["parts"],
        refused_topics=["weather"], refusal_message="Sorry, I can't help.",
        retrieval=RetrievalConfig(mode="bm25"),
        tools=[ToolSpec(name=t, reason="x",
                        config={"columns": {"parts.csv": ["part_no", "price"]}}
                        if t == "csv_lookup" else {}) for t in tools])


def _docs(tmp_path):
    (tmp_path / "parts.csv").write_text("part_no,price\nP-4471,12000\nP-9902,3500\n",
                                        encoding="utf-8")
    (tmp_path / "terms.md").write_text("Urgent orders carry a surcharge of 18%.", encoding="utf-8")
    return tmp_path


def test_tool_loop_then_answer_with_valid_citations(monkeypatch, tmp_path):
    steps = iter([
        AgentStep(action="tool", tool="csv_lookup", args={"filters": {"part_no": "P-9902"}}),
        AgentStep(action="tool", tool="calculator", args={"expression": "2 * 3500"}),
        AgentStep(action="answer")])

    def fake(prompt, schema, **kw):
        if schema is AgentStep:
            return next(steps)
        return AgentAnswer(answer="Two units cost 7000 USD.",
                           citations=["parts.csv#r2", "calculator", "made-up#c9"])
    monkeypatch.setattr(runner, "complete_json", fake)
    rt = runner.AgentRuntime(_defn(_docs(tmp_path), tools=("csv_lookup", "calculator")))
    r = rt.answer("price of 2 x P-9902")
    assert [c.tool for c in r.tool_calls] == ["csv_lookup", "calculator"]
    assert "7000" in r.tool_calls[1].result
    assert r.citations == ["parts.csv#r2", "calculator"]
    assert r.invalid_citations == ["made-up#c9"]


def test_unattached_tool_is_not_run(monkeypatch, tmp_path):
    steps = iter([AgentStep(action="tool", tool="weather", args={"city": "Kochi"}),
                  AgentStep(action="answer")])

    def fake(prompt, schema, **kw):
        if schema is AgentStep:
            return next(steps)
        return AgentAnswer(answer="", refused=True)
    monkeypatch.setattr(runner, "complete_json", fake)
    rt = runner.AgentRuntime(_defn(_docs(tmp_path), tools=("calculator",)))
    r = rt.answer("weather in Kochi?")
    assert not r.tool_calls[0].ok
    assert r.refused and r.answer == "Sorry, I can't help."
