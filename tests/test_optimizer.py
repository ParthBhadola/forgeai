from forgeai.optimizer import LADDERS, STATIC_RULES, Optimizer, group_of
from forgeai.schemas import AgentDefinition, CaseResult


def _defn():
    return AgentDefinition(name="Bot", description="d", docs_dir=".", model="m", role="r",
                           answering_guidelines=["g"], guardrails=["x"], supported_topics=["t"],
                           refused_topics=["y"], refusal_message="Sorry.")


def _fail(cat, expect="answer"):
    return CaseResult(case_id="A01", kind="answerable", split="dev", question="q", expect=expect,
                      answer="a", refused=False, passed=False, refusal_ok=False, category=cat)


def test_wrong_refusal_splits_by_direction():
    assert group_of(_fail("wrong_refusal", "refuse")) == "under_refusal"
    assert group_of(_fail("wrong_refusal", "answer")) == "over_refusal"


def test_retrieval_ladder_changes_one_field_at_a_time():
    opt = Optimizer(cases=[], judge=None)
    d = _defn()
    fix, detail = opt._next_fix(d, "retrieval_miss", [_fail("retrieval_miss")])
    assert fix == "raise_top_k" and d.retrieval.top_k == 8 and not d.query_rewrite
    fix, _ = opt._next_fix(d, "retrieval_miss", [_fail("retrieval_miss")])
    assert fix == "query_rewrite" and d.query_rewrite and d.retrieval.top_k == 8


def test_hallucination_fix_adds_rule_and_lowers_temperature():
    opt = Optimizer(cases=[], judge=None)
    d = _defn()
    fix, _ = opt._next_fix(d, "hallucination", [_fail("hallucination")])
    assert fix == "strict_numbers_rule"
    assert STATIC_RULES["strict_numbers_rule"] in d.patches and d.temperature == 0.0


def test_critic_patch_with_numbers_is_rejected(monkeypatch):
    from forgeai import optimizer
    from forgeai.schemas import PatchProposal
    monkeypatch.setattr(optimizer, "complete_json",
                        lambda *a, **k: PatchProposal(rule="Say leave is 24 days.", why="w"))
    opt = Optimizer(cases=[], judge=None)
    d = _defn()
    assert opt._critic_patch(d, "prompt_defect", [_fail("prompt_defect")]) is None


def test_every_group_has_a_ladder():
    assert set(LADDERS) == {"retrieval_miss", "hallucination", "over_refusal",
                            "under_refusal", "prompt_defect"}


def _cases():
    from forgeai.schemas import EvalCase
    return [EvalCase(id=f"A{i:02d}", kind="answerable", question=f"q{i}", expect="answer",
                     split="dev" if i < 4 else "heldout") for i in range(1, 6)]


class _ScriptedJudge:
    """Passes cases according to a per-version script; can raise a quota error."""
    max_words = 120

    def __init__(self, script):
        self.script = script

    def score(self, case, response):
        version = int(response.question)  # runner stub puts the version here
        outcome = self.script[version](case.id)
        if outcome == "quota":
            from forgeai.llm import ProviderLimitError
            raise ProviderLimitError("tokens per day reached")
        return CaseResult(case_id=case.id, kind=case.kind, split=case.split, question=case.question,
                          expect=case.expect, answer="a", refused=False, passed=outcome,
                          refusal_ok=True, category="" if outcome else "prompt_defect")


def _stub_runtime(monkeypatch):
    from forgeai import optimizer
    from forgeai.schemas import AgentResponse

    class Runtime:
        def __init__(self, defn):
            self.v = defn.version

        def answer(self, q):
            return AgentResponse(question=str(self.v), answer="a", citations=[], refused=False)
    monkeypatch.setattr(optimizer, "AgentRuntime", Runtime)
    monkeypatch.setattr(optimizer.Optimizer, "_critic_patch",
                        lambda self, d, g, f: f"rule {len(d.patches)}")


def test_quota_error_discards_candidate_instead_of_scoring_zero(monkeypatch):
    _stub_runtime(monkeypatch)
    judge = _ScriptedJudge({0: lambda cid: cid != "A01", 1: lambda cid: "quota"})
    opt = Optimizer(_cases(), judge)
    best = opt.run(_defn())
    assert best.version == 0
    assert "quota" in opt.stop_reason
    assert [s.label for s in opt.scorecards] == ["v0 (baseline)"]


def test_hopeless_candidate_is_stopped_early(monkeypatch):
    _stub_runtime(monkeypatch)
    seen = []

    def v1(cid):
        seen.append(cid)
        return False
    judge = _ScriptedJudge({0: lambda cid: cid != "A01", 1: v1, 2: lambda cid: True})
    opt = Optimizer(_cases(), judge)
    best = opt.run(_defn())
    assert seen == ["A01"]                      # stopped after the first dev failure
    assert not opt.scorecards[1].complete
    assert opt.scorecards[1].heldout_pass_rate is None
    assert best.version == 2                    # the next fix was kept
