import pytest
from pydantic import BaseModel, Field

from forgeai import llm


class Item(BaseModel):
    name: str
    tags: list[str] = Field(min_length=1)


def test_retries_then_succeeds(monkeypatch):
    replies = iter(['{"name": "x", "tags": []}',          # invalid: empty tags
                    '{"name": "x", "tags": ["a"]}'])      # valid
    monkeypatch.setattr(llm, "_chat", lambda *a, **k: next(replies))
    out = llm.complete_json("q", Item)
    assert out.tags == ["a"]


def test_raises_after_max_retries(monkeypatch):
    monkeypatch.setattr(llm, "_chat", lambda *a, **k: "not json at all")
    with pytest.raises(llm.LLMError):
        llm.complete_json("q", Item, max_retries=2)

def test_daily_limit_raises_provider_error_without_waiting(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("Error code: 429 rate_limit tokens per day (TPD). "
                           "Please try again in 12m12.6s.")
    monkeypatch.setattr(llm, "_call_backend", boom)
    monkeypatch.setattr(llm, "CACHE_ON", False)
    monkeypatch.setattr(llm.time, "sleep", lambda s: (_ for _ in ()).throw(AssertionError("slept")))
    with pytest.raises(llm.ProviderLimitError):
        llm.complete_text("hi")


def test_short_rate_limit_is_waited_out(monkeypatch):
    calls = {"n": 0}

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("429 Rate limit reached. Please try again in 2.5s.")
        return "ok", 1, 1
    slept = []
    monkeypatch.setattr(llm, "_call_backend", flaky)
    monkeypatch.setattr(llm, "CACHE_ON", False)
    monkeypatch.setattr(llm.time, "sleep", slept.append)
    assert llm.complete_text("hi") == "ok"
    assert slept and slept[0] >= 2.5


def test_provider_error_is_not_swallowed_as_llm_error():
    assert not issubclass(llm.ProviderLimitError, llm.LLMError)


def test_groq_json_mode_rejection_retries_without_json_mode(monkeypatch):
    seen = []

    def backend(model, messages, temperature, fmt):
        seen.append(fmt is not None)
        if fmt is not None:
            raise RuntimeError("Error code: 400 json_validate_failed failed_generation ''")
        return 'Sure! ```json\n{"name": "x", "tags": ["a"]}\n```', 1, 1
    monkeypatch.setattr(llm, "_call_backend", backend)
    monkeypatch.setattr(llm, "CACHE_ON", False)
    out = llm.complete_json("q", Item)
    assert out.tags == ["a"] and seen == [True, False]
