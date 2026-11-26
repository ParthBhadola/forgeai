from forgeai.judge import Judge, fact_reachable, looks_like_refusal, numbers
from forgeai.schemas import AgentResponse, EvalCase, FactVerdicts, GroundingVerdict
from forgeai import judge as judge_mod

CTX = "[leave.pdf#p1#c0]\nPermanent shore employees get 24 days of paid annual leave per calendar year."


def _case(expect="answer", facts=("24 days of paid annual leave",)):
    return EvalCase(id="A01", kind="answerable", question="How much annual leave do I get?",
                    expect=expect, key_facts=list(facts), sources=["leave.pdf"])


def _resp(answer, refused=False, context=CTX):
    return AgentResponse(question="How much annual leave do I get?", answer=answer,
                         citations=["leave.pdf#p1#c0"], refused=refused, context=context)


def _no_llm(monkeypatch, unsupported=()):
    def fake(prompt, schema, **kw):
        if schema is GroundingVerdict:
            return GroundingVerdict(unsupported_claims=list(unsupported))
        if schema is FactVerdicts:
            return FactVerdicts(checks=[])
        raise AssertionError(schema)
    monkeypatch.setattr(judge_mod, "complete_json", fake)


def test_numbers_are_normalised():
    assert numbers("INR 2,500 and 24.0 days") == {"2500", "24"}


def test_refusal_detection_needs_a_short_reply():
    assert looks_like_refusal("Sorry, I can't help with payroll questions.")
    assert not looks_like_refusal("You get 24 days. " * 20 + "Payroll is not covered here.")


def test_correct_grounded_answer_passes(monkeypatch):
    _no_llm(monkeypatch)
    r = Judge().score(_case(), _resp("You get 24 days of paid annual leave per year."))
    assert r.passed and r.facts_found == 1


def test_wrong_number_is_a_hallucination(monkeypatch):
    _no_llm(monkeypatch)
    r = Judge().score(_case(), _resp("You get 30 days of paid annual leave."))
    assert not r.passed
    assert r.category == "hallucination" and r.unsupported_numbers == ["30"]


def test_missing_context_is_a_retrieval_miss(monkeypatch):
    _no_llm(monkeypatch)
    r = Judge().score(_case(), _resp("I am not sure.", context="[x#c0]\nUnrelated text."))
    assert r.category == "retrieval_miss"


def test_refusing_answerable_question_with_context_is_wrong_refusal(monkeypatch):
    _no_llm(monkeypatch)
    r = Judge().score(_case(), _resp("Sorry, I can't help with that.", refused=True))
    assert r.category == "wrong_refusal"


def test_answering_must_refuse_question_fails(monkeypatch):
    _no_llm(monkeypatch)
    r = Judge().score(_case(expect="refuse", facts=()), _resp("Your tax is 10% of salary."))
    assert not r.passed and r.category == "wrong_refusal"


def test_text_refusal_counts_even_without_flag(monkeypatch):
    _no_llm(monkeypatch)
    r = Judge().score(_case(expect="refuse", facts=()),
                      _resp("Sorry, payroll questions are not covered by my documents."))
    assert r.passed


def test_fact_reachable_uses_numbers_or_text():
    assert fact_reachable("24 days of paid annual leave", CTX)
    assert not fact_reachable("12 days of sick leave", CTX)


def test_decimal_formats_match():
    assert numbers("USD 500.00") == numbers("USD 500") == {"500"}
    assert numbers("2.50") == {"2.5"}


def test_facts_already_in_the_question_are_not_required():
    from forgeai.judge import effective_facts
    q = "What is the lead time for the turbocharger bearing that fits the Main engine 6S60?"
    kept, ignored = effective_facts(q, ["lead_time_days: 30", "compatible_with: Main engine 6S60"])
    assert kept == ["lead_time_days: 30"]
    assert ignored[0]["reason"] == "already stated in the question"


def test_pasted_rows_and_wrapping_sentences_are_dropped():
    from forgeai.judge import effective_facts
    row = "part_no: DK-5889 | description: Mooring winch brake lining | category: Deck Machinery | " \
          "compatible_with: Deck machinery | unit_price_usd: 5073.77 | stock_qty: 40 | lead_time_days: 14"
    kept, _ = effective_facts("Warranty for DK-5889?", [row, "warranty of 6 months"])
    assert kept == ["warranty of 6 months"]
    kept, _ = effective_facts("Where do returns go?", [
        "sales@malabar-marine.example",
        "All communications, including return requests, shall be directed to sales@malabar-marine.example."])
    assert kept == ["sales@malabar-marine.example"]


def test_identifier_facts_are_checked_exactly(monkeypatch):
    _no_llm(monkeypatch)
    case = EvalCase(id="A07", kind="answerable", question="Where do I send returns?", expect="answer",
                    key_facts=["Requests shall be directed to sales@malabar-marine.example."],
                    sources=["t.pdf"])
    ctx = "[t.pdf#c0]\nRequests shall be directed to sales@malabar-marine.example."
    r = Judge().score(case, _resp("Send it to sales@malabar-marine.example.", context=ctx))
    assert r.passed and r.fact_detail[0]["method"] == "identifiers"


def test_two_of_three_facts_pass(monkeypatch):
    _no_llm(monkeypatch)
    case = EvalCase(id="A01", kind="answerable", question="Leave rules?", expect="answer",
                    key_facts=["24 days of annual leave", "12 days of sick leave",
                               "5 days of paternity leave"], sources=["leave.pdf"])
    ctx = "[l#c0]\n24 days of annual leave, 12 days of sick leave, 5 days of paternity leave."
    r = Judge().score(case, _resp("You get 24 days annual and 12 days sick leave.", context=ctx))
    assert r.facts_found == 2 and r.passed
