import pytest

from forgeai import guard
from forgeai.retrieval import Chunk, Hit
from forgeai.schemas import Capabilities, GroundVerdict, Requirements, Topic

CHUNK = Chunk("leave.pdf#p1#c0", "leave.pdf", 1,
              "Permanent shore employees get 24 days of paid annual leave per calendar year.")


class FakeIndex:
    def search(self, query, top_k=None, mode=None):
        return [Hit(CHUNK, 1.0, 1)]

    def best_similarity(self, query):
        return 0.7


def _req(*names):
    return Requirements(
        agent_name="HR", purpose="p", audience="a", tone="t", scope="s",
        must_answer=[Topic(name=n, description="d") for n in names],
        must_refuse=["legal advice"], answer_format="short",
        capabilities=Capabilities(arithmetic=False, structured_lookup=False,
                                  current_date=False, live_external_data=False))


def _fake_judge(verdicts):
    def fake(prompt, schema, **kwargs):
        for name, verdict in verdicts.items():
            if f"Topic: {name}\n" in prompt:
                return verdict
        raise AssertionError("unexpected topic")
    return fake


def test_supported_with_real_quote_is_kept(monkeypatch):
    monkeypatch.setattr(guard, "complete_json", _fake_judge({
        "annual leave": GroundVerdict(status="supported", reason="r",
                                      evidence="get 24 days of paid annual leave per calendar year")}))
    out = guard.run_guard(_req("annual leave"), FakeIndex())
    assert out.groundability[0].status == "supported"
    assert out.groundability[0].evidence_verified
    assert [t.name for t in out.must_answer] == ["annual leave"]


def test_fabricated_quote_is_downgraded(monkeypatch):
    monkeypatch.setattr(guard, "complete_json", _fake_judge({
        "annual leave": GroundVerdict(status="supported", reason="r",
                                      evidence="Employees receive a free car and 40 days of holiday."),
        "sick leave": GroundVerdict(status="supported", reason="r",
                                    evidence="get 24 days of paid annual leave per calendar year")}))
    out = guard.run_guard(_req("annual leave", "sick leave"), FakeIndex())
    result = {r.topic: r for r in out.groundability}
    assert result["annual leave"].status == "unsupported"
    assert not result["annual leave"].evidence_verified


def test_unsupported_topic_is_flagged_and_refused(monkeypatch):
    monkeypatch.setattr(guard, "complete_json", _fake_judge({
        "annual leave": GroundVerdict(status="supported", reason="r",
                                      evidence="get 24 days of paid annual leave per calendar year"),
        "payroll": GroundVerdict(status="unsupported", reason="no payroll info")}))
    out = guard.run_guard(_req("annual leave", "payroll"), FakeIndex())
    assert [t.name for t in out.must_answer] == ["annual leave"]
    assert [t.name for t in out.unsupported_topics] == ["payroll"]
    assert any("payroll" in rule for rule in out.must_refuse)


def test_nothing_supported_stops_the_factory(monkeypatch):
    monkeypatch.setattr(guard, "complete_json", _fake_judge({
        "payroll": GroundVerdict(status="unsupported", reason="none")}))
    with pytest.raises(guard.GuardError):
        guard.run_guard(_req("payroll"), FakeIndex())
