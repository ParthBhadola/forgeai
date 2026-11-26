"""Single gateway for every LLM call in ForgeAI.

Rules:
- Every structured call is schema-constrained, validated with Pydantic
  and retried with the error fed back.
- A failure raises LLMError; callers decide how to degrade.
- All usage (calls, tokens, time) is tracked for budgets and reports.
- Backend is swappable: FORGE_BACKEND=ollama (local) or groq (cloud).
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from typing import Type, TypeVar

import ollama
from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

load_dotenv()

BACKEND = os.getenv("FORGE_BACKEND", "ollama")  # "ollama" or "groq"
_DEFAULTS = {
    # (agent model, judge model) - judge is a different family on purpose
    "ollama": ("qwen2.5:7b", "llama3.1:8b"),
    "groq": ("openai/gpt-oss-20b", "qwen/qwen3.8-27b"),
}
AGENT_MODEL = os.getenv("FORGE_AGENT_MODEL", _DEFAULTS[BACKEND][0])
JUDGE_MODEL = os.getenv("FORGE_JUDGE_MODEL", _DEFAULTS[BACKEND][1])
NUM_CTX = int(os.getenv("FORGE_NUM_CTX", "8192"))

_groq_client = None
if BACKEND == "groq":
    from groq import Groq
    _groq_client = Groq(max_retries=5)  # SDK backs off automatically on 429 rate limits

T = TypeVar("T", bound=BaseModel)


class LLMError(Exception):
    """Raised when the model cannot produce valid output after retries."""


@dataclass
class Usage:
    calls: int = 0
    invalid_outputs: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0

    def snapshot(self) -> dict:
        return asdict(self)


USAGE = Usage()


def _groq_kwargs(model: str, messages: list[dict], temperature: float, fmt: dict | None) -> dict:
    kwargs = {"model": model, "messages": messages, "temperature": temperature}
    if fmt is not None:
        kwargs["response_format"] = {"type": "json_object"}
    # Reasoning models: keep thinking out of the reply and keep it short.
    if "qwen" in model:
        kwargs["reasoning_format"] = "hidden"
    elif "gpt-oss" in model:
        kwargs["reasoning_effort"] = "low"
    return kwargs


def _chat(model: str, messages: list[dict], temperature: float, fmt: dict | None = None) -> str:
    start = time.perf_counter()
    if BACKEND == "groq":
        resp = _groq_client.chat.completions.create(
            **_groq_kwargs(model, messages, temperature, fmt))
        content = resp.choices[0].message.content or ""
        p_tok, o_tok = resp.usage.prompt_tokens, resp.usage.completion_tokens
    else:
        resp = ollama.chat(model=model, messages=messages, format=fmt,
                           options={"temperature": temperature, "num_ctx": NUM_CTX})
        content = resp.message.content or ""
        p_tok, o_tok = resp.prompt_eval_count or 0, resp.eval_count or 0
    USAGE.calls += 1
    USAGE.seconds += time.perf_counter() - start
    USAGE.prompt_tokens += p_tok
    USAGE.output_tokens += o_tok
    return content


def complete_text(prompt: str, system: str | None = None,
                  model: str = AGENT_MODEL, temperature: float = 0.3) -> str:
    messages = [{"role": "system", "content": system}] if system else []
    messages.append({"role": "user", "content": prompt})
    return _chat(model, messages, temperature)


def _short_errors(err: ValidationError) -> str:
    parts = []
    for e in err.errors()[:5]:
        loc = ".".join(str(x) for x in e["loc"]) or "root"
        parts.append(f"{loc}: {e['msg']}")
    return "; ".join(parts)


def complete_json(prompt: str, schema: Type[T], system: str | None = None,
                  model: str = AGENT_MODEL, temperature: float = 0.1,
                  max_retries: int = 2) -> T:
    """Return a validated `schema` instance or raise LLMError."""
    json_schema = schema.model_json_schema()
    sys_msg = (system + "\n\n" if system else "") + (
        "Respond ONLY with JSON matching this schema:\n" + json.dumps(json_schema)
    )
    messages = [{"role": "system", "content": sys_msg},
                {"role": "user", "content": prompt}]

    last_error = ""
    for _attempt in range(max_retries + 1):
        raw = _chat(model, messages, temperature, fmt=json_schema)
        try:
            return schema.model_validate_json(raw)
        except ValidationError as err:
            USAGE.invalid_outputs += 1
            last_error = _short_errors(err)
            messages += [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": f"Your output was invalid: {last_error}. "
                                            "Return the corrected JSON only."},
            ]
    raise LLMError(f"{schema.__name__} failed after {max_retries + 1} attempts: {last_error}")


if __name__ == "__main__":
    import sys

    from pydantic import Field

    class Capital(BaseModel):
        country: str
        capital: str
        facts: list[str] = Field(min_length=2)

    model = sys.argv[1] if len(sys.argv) > 1 else AGENT_MODEL
    print(f"backend={BACKEND} model={model}")
    out = complete_json("Tell me about France.", Capital, model=model)
    print(out.model_dump_json(indent=2))
    print(USAGE.snapshot())