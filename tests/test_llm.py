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