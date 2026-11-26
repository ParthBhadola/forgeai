from forgeai import generator
from forgeai.schemas import (Capabilities, PromptDraft, Requirements, ToolChoice,
                             ToolProposal, Topic)


def _req(topics, unsupported=(), csv=False):
    inv = [{"source": "policy.pdf", "kind": "pdf", "status": "ok"}]
    if csv:
        inv.append({"source": "parts.csv", "kind": "csv", "status": "ok"})
    return Requirements(
        agent_name="Bot", purpose="p", audience="a", tone="t", scope="s",
        must_answer=[Topic(name=n, description="d", likely_sources=src) for n, src in topics],
        must_refuse=["legal advice"], answer_format="Maximum 50 words",
        capabilities=Capabilities(arithmetic=True, structured_lookup=True,
                                  current_date=False, live_external_data=True),
        inventory=inv, unsupported_topics=[Topic(name=n, description="d") for n in unsupported])


def _fake(proposal):
    def fake(prompt, schema, **kw):
        if schema is ToolProposal:
            return proposal
        if schema is PromptDraft:
            return PromptDraft(role="You are Bot.", answering_guidelines=["Quote exactly."],
                               refusal_message="Sorry.")
        raise AssertionError(schema)
    return fake


def test_hr_agent_gets_no_weather_or_csv(monkeypatch, tmp_path):
    monkeypatch.setattr(generator, "complete_json", _fake(ToolProposal(tools=[
        ToolChoice(name="weather", topics=["travel"], reason="trips"),
        ToolChoice(name="csv_lookup", topics=["annual leave"], reason="lookup"),
        ToolChoice(name="calculator", topics=["salary slip"], reason="tax maths")])))
    req = _req([("annual leave", ["policy.pdf"])], unsupported=["salary slip"])
    defn, decisions = generator.generate_agent(req, str(tmp_path))
    assert defn.tools == []
    why = {d.name: d.reason for d in decisions}
    assert "no supported topic" in why["weather"]
    assert "no readable CSV" in why["csv_lookup"]
    assert "unsupported" in why["calculator"]


def test_spares_agent_gets_csv_and_calculator(monkeypatch, tmp_path):
    (tmp_path / "parts.csv").write_text("part_no,price\nP-1,10\n", encoding="utf-8")
    monkeypatch.setattr(generator, "complete_json", _fake(ToolProposal(tools=[
        ToolChoice(name="calculator", topics=["order total"], reason="totals")])))
    req = _req([("part price", ["parts.csv"]), ("order total", [])], csv=True)
    defn, _ = generator.generate_agent(req, str(tmp_path))
    names = sorted(t.name for t in defn.tools)
    assert names == ["calculator", "csv_lookup"]  # csv_lookup via the evidence rule
    csv_tool = next(t for t in defn.tools if t.name == "csv_lookup")
    assert csv_tool.config["columns"]["parts.csv"] == ["part_no", "price"]


def test_system_prompt_contains_guardrails_and_refusals(monkeypatch, tmp_path):
    monkeypatch.setattr(generator, "complete_json", _fake(ToolProposal()))
    req = _req([("annual leave", ["policy.pdf"])])
    defn, _ = generator.generate_agent(req, str(tmp_path))
    sp = defn.system_prompt()
    assert "Never use outside knowledge" in sp
    assert "legal advice" in sp
    assert defn.output_contract.max_words == 50
