"""Single gateway for every LLM call in ForgeAI.

Rules:
- Every structured call is schema-constrained, validated with Pydantic
  and retried with the error fed back.
- A failure raises LLMError; callers decide how to degrade.
- All usage (calls, tokens, time, cache hits) is tracked for budgets and reports.
- Backend is swappable: FORGE_BACKEND=ollama (local) or groq (cloud).
- Responses are cached on disk (FORGE_CACHE=0 turns it off). Identical calls
  return identical answers, which makes runs reproducible and keeps re-runs
  inside free-tier rate limits.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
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
_FACTORY_DEFAULTS = {"ollama": "qwen2.5:7b", "groq": "openai/gpt-oss-120b"}
# Three roles, three quotas on a free tier:
#   agent   - the produced agent at runtime (the "small open model" under test)
#   factory - intake, generator, eval generation, critic
#   judge   - groundability guard and judging (a different family from the agent)
AGENT_MODEL = os.getenv("FORGE_AGENT_MODEL", _DEFAULTS[BACKEND][0])
JUDGE_MODEL = os.getenv("FORGE_JUDGE_MODEL", _DEFAULTS[BACKEND][1])
FACTORY_MODEL = os.getenv("FORGE_FACTORY_MODEL", _FACTORY_DEFAULTS.get(BACKEND, AGENT_MODEL))
NUM_CTX = int(os.getenv("FORGE_NUM_CTX", "8192"))
CACHE_ON = os.getenv("FORGE_CACHE", "1") != "0"
CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache" / "llm"

_groq_client = None
if BACKEND == "groq":
    from groq import Groq
    _groq_client = Groq(max_retries=2)  # rate limits are handled below, with real wait times

T = TypeVar("T", bound=BaseModel)


class LLMError(Exception):
    """Raised when the model cannot produce valid output after retries."""


class ProviderLimitError(Exception):
    """The provider's quota is used up; retrying now will not help.

    Deliberately NOT an LLMError: stages that degrade gracefully on a bad model
    answer must not swallow this, or quota errors get scored as agent failures.
    """


MAX_RATE_LIMIT_WAIT_S = int(os.getenv("FORGE_MAX_WAIT", "90"))
_WAIT_RE = re.compile(r"try again in (?:(\d+)h)?(?:(\d+)m)?(?:([\d.]+)s)?", re.I)


def _retry_after(message: str) -> float | None:
    m = _WAIT_RE.search(message)
    if not m or not any(m.groups()):
        return None
    h, mins, secs = (float(x) if x else 0.0 for x in m.groups())
    return h * 3600 + mins * 60 + secs


def _is_rate_limit(message: str) -> bool:
    return "rate_limit" in message or "429" in message or "Rate limit" in message


@dataclass
class Usage:
    calls: int = 0
    cache_hits: int = 0
    invalid_outputs: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    tokens_by_model: dict = field(default_factory=dict)

    def snapshot(self) -> dict:
        return asdict(self)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.output_tokens


USAGE = Usage()


def model_family(model: str) -> str:
    """Rough family name, used to check the judge is not the agent's family."""
    m = model.lower()
    for fam in ("qwen", "llama", "gpt-oss", "mistral", "gemma", "phi", "deepseek", "allam"):
        if fam in m:
            return fam
    return m.split("/")[0].split(":")[0]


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


def _cache_key(model: str, messages: list[dict], temperature: float, json_mode: bool) -> str:
    raw = json.dumps([BACKEND, model, messages, temperature, json_mode], sort_keys=True,
                     ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _call_backend(model: str, messages: list[dict], temperature: float,
                  fmt: dict | None) -> tuple[str, int, int]:
    if BACKEND == "groq":
        resp = _groq_client.chat.completions.create(
            **_groq_kwargs(model, messages, temperature, fmt))
        return (resp.choices[0].message.content or "",
                resp.usage.prompt_tokens, resp.usage.completion_tokens)
    resp = ollama.chat(model=model, messages=messages, format=fmt,
                       options={"temperature": temperature, "num_ctx": NUM_CTX})
    return resp.message.content or "", resp.prompt_eval_count or 0, resp.eval_count or 0


def _chat(model: str, messages: list[dict], temperature: float, fmt: dict | None = None) -> str:
    key = _cache_key(model, messages, temperature, fmt is not None)
    path = CACHE_DIR / key[:2] / f"{key}.json"
    if CACHE_ON and path.exists():
        USAGE.cache_hits += 1
        return json.loads(path.read_text(encoding="utf-8"))["content"]

    start = time.perf_counter()
    for attempt in range(4):
        try:
            content, p_tok, o_tok = _call_backend(model, messages, temperature, fmt)
            break
        except Exception as exc:  # network, rate limit, missing model...
            msg = str(exc)
            if "json_validate_failed" in msg and fmt is not None:
                # Groq's JSON mode rejected the output. Ask again without it; the
                # caller extracts and validates the JSON itself.
                fmt = None
                continue
            if not _is_rate_limit(msg):
                raise LLMError(f"{type(exc).__name__}: {msg}") from exc
            wait = _retry_after(msg)
            if wait is not None and wait <= MAX_RATE_LIMIT_WAIT_S and attempt < 3:
                time.sleep(wait + 1)  # per-minute limit: worth waiting
                continue
            kind = "tokens per day" if "per day" in msg else "rate limit"
            when = f" Try again in about {wait / 60:.0f} min." if wait else ""
            raise ProviderLimitError(f"{model}: provider {kind} reached.{when}") from exc
    USAGE.calls += 1
    USAGE.seconds += time.perf_counter() - start
    USAGE.prompt_tokens += p_tok
    USAGE.output_tokens += o_tok
    USAGE.tokens_by_model[model] = USAGE.tokens_by_model.get(model, 0) + p_tok + o_tok

    if CACHE_ON and content.strip():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"model": model, "content": content}), encoding="utf-8")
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


def extract_json(raw: str) -> str:
    """Strip code fences or chatter around a JSON object."""
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S)
    start, end = text.find("{"), text.rfind("}")
    return text[start:end + 1] if start != -1 and end > start else text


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
            return schema.model_validate_json(extract_json(raw))
        except ValidationError as err:
            USAGE.invalid_outputs += 1
            last_error = _short_errors(err)
            messages = messages + [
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
