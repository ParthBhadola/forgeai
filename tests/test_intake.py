from forgeai import intake
from forgeai.schemas import (Capabilities, ClarifyingQuestion, ClarifyingQuestions,
                             DocSummary, RequirementsDraft, Topic)

BRIEF = "Assistant for HR leave questions."


def fake_complete_json(prompt, schema, **kwargs):
    if schema is DocSummary:
        return DocSummary(source="WRONG.pdf", title="Leave", kind="policy",
                          summary="Leave rules.", topics=["annual leave"])
    if schema is ClarifyingQuestions:
        return ClarifyingQuestions(questions=[
            ClarifyingQuestion(question=f"q{i}", why="w", default_answer=f"d{i}")
            for i in range(7)])  # model asks too many on purpose
    if schema is RequirementsDraft:
        return RequirementsDraft(
            agent_name="HR Helper", purpose="p", audience="staff", tone="polite", scope="s",
            must_answer=[Topic(name="Annual leave", description="d",
                               likely_sources=["leave.md", "ghost.pdf"]),
                         Topic(name="annual leave ", description="duplicate")],
            must_refuse=["legal advice"], answer_format="short",
            capabilities=Capabilities(arithmetic=False, structured_lookup=False,
                                      current_date=False, live_external_data=False))
    raise AssertionError(schema)


def _setup(tmp_path, monkeypatch):
    monkeypatch.setattr(intake, "complete_json", fake_complete_json)
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "leave.md").write_text("Employees get 24 days of annual leave.", encoding="utf-8")
    return docs


def test_unattended_caps_questions_and_uses_defaults(tmp_path, monkeypatch):
    docs = _setup(tmp_path, monkeypatch)
    req = intake.run_intake(BRIEF, docs, tmp_path / "run", ask=None)
    assert len(req.clarifications) == 5
    assert all(q.assumed for q in req.clarifications)
    assert [q.answer for q in req.clarifications] == ["d0", "d1", "d2", "d3", "d4"]
    assert (tmp_path / "run" / "requirements.json").exists()


def test_interactive_answers_override_defaults(tmp_path, monkeypatch):
    docs = _setup(tmp_path, monkeypatch)
    replies = iter(["", "custom", "custom", "custom", "custom"])
    req = intake.run_intake(BRIEF, docs, tmp_path / "run", ask=lambda q, d: next(replies))
    assert req.clarifications[0].answer == "d0" and req.clarifications[0].assumed
    assert req.clarifications[1].answer == "custom" and not req.clarifications[1].assumed


def test_model_output_is_sanitized(tmp_path, monkeypatch):
    docs = _setup(tmp_path, monkeypatch)
    req = intake.run_intake(BRIEF, docs, tmp_path / "run", ask=None)
    assert req.documents[0].source == "leave.md"           # model's file name overwritten
    assert len(req.must_answer) == 1                        # duplicate topic removed
    assert req.must_answer[0].likely_sources == ["leave.md"]  # invented file dropped
    assert intake.OUT_OF_SCOPE_RULE in req.must_refuse