"""Judge: scores every eval case, deterministic checks first, LLM second.

Per case:
- refusal:     did the agent refuse exactly when it should? (flag OR refusal wording)
- correctness: each key fact must be in the answer. Facts containing numbers are
               checked by code (every number must appear in the answer). Only
               facts without numbers go to the LLM, one yes/no per fact.
- grounding:   every number in the answer must exist in the excerpts, tool
               results or question (code). Then the LLM lists unsupported claims.
- retrieval:   were the key facts even present in what the agent was given?

Defences against known LLM-judge failure modes:
- self-preference: the judge model must be a different family from the agent
  (checked and reported).
- verbosity bias:  answers are truncated before LLM judging, verdicts are binary
  per fact (no 1-10 scores) and numbers are judged by code, so padding cannot
  earn credit.
- position bias:   no pairwise comparisons at all; fact order is shuffled with
  a fixed seed so the first-listed fact gets no special treatment.
- the judge itself is tested: `self_test` feeds it known-good and known-bad
  answers (canaries) and the report shows how often it was right.

Failure categories (first match wins):
  wrong_refusal   refused an answerable question that WAS retrievable, or answered
                  a must-refuse question
  retrieval_miss  the key facts never reached the agent (not in excerpts/tool results)
  hallucination   the answer contains numbers or claims not in the sources
  prompt_defect   the facts were available but the answer missed or garbled them
"""
from __future__ import annotations

import math
import random
import re

from rapidfuzz import fuzz

from forgeai.llm import AGENT_MODEL, JUDGE_MODEL, LLMError, complete_json, model_family
from forgeai.schemas import (AgentResponse, CaseResult, EvalCase, FactVerdicts,
                             GroundingVerdict)
from forgeai.util import load_prompt

_NUM = re.compile(r"\d+(?:\.\d+)?")
REFUSAL_PATTERNS = re.compile(
    r"(can(?:no|')t help|cannot help|unable to (?:help|answer|provide)|not able to (?:help|answer)"
    r"|(?:is|are) not covered|outside (?:my|the) scope|don't have (?:any )?information"
    r"|do not have (?:any )?information|cannot (?:answer|provide)|can't (?:answer|provide))",
    re.I)
TEXT_REFUSAL_MAX_WORDS = 45   # a long reply with an apology inside is still an answer
FACT_PASS_RATIO = 0.66          # 2 of 3 facts passes (2/3 = 0.667)
MAX_FACT_WORDS = 25              # longer "facts" are pasted rows or paragraphs, not facts
JUDGE_WORD_LIMIT_FACTOR = 1.5


def numbers(text: str) -> set[str]:
    """Numbers normalised: thousands separators removed, 500.00 == 500, 2.50 == 2.5."""
    out = set()
    for n in _NUM.findall(text.replace(",", "")):
        if "." in n:
            n = n.rstrip("0").rstrip(".")
        out.add(n)
    return out


_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_CODE = re.compile(r"\b(?=[A-Za-z0-9-]*\d)(?=[A-Za-z0-9-]*[A-Za-z])[A-Za-z0-9]+(?:-[A-Za-z0-9]+)+\b")


def identifiers(text: str) -> set[str]:
    """Emails and codes such as part numbers: exact tokens a paraphrase cannot change."""
    return {t.lower().rstrip(".") for t in _EMAIL.findall(text) + _CODE.findall(text)}


_FIELD = re.compile(r"^[A-Za-z_][\w ]{0,30}:\s*(.+)$")


def effective_facts(question: str, facts: list[str]) -> tuple[list[str], list[dict]]:
    """Facts an answer can fairly be required to state.

    Measured on the first real runs, generated key facts sometimes
    - repeat what the question already says ("compatible_with: Main engine 6S60"),
    - paste a whole table row or paragraph instead of one fact,
    - wrap a shorter fact in a longer sentence (two facts, one piece of information).
    Requiring those failed correct answers. Ignored facts are kept in the record.
    """
    def value(f: str) -> str:
        m = _FIELD.match(f.strip())
        return m.group(1) if m else f

    kept, ignored, atomic = [], [], []
    for f in facts:  # "col: a | col: b" is two facts; three or more fields is a pasted row
        parts = [p.strip() for p in f.split(" | ") if p.strip()]
        if len(parts) >= 3:
            ignored.append({"fact": f, "reason": "pasted table row, not a single fact"})
        else:
            atomic += parts
    for f in atomic:
        v = _norm(value(f))
        if len(f.split()) > MAX_FACT_WORDS:
            ignored.append({"fact": f, "reason": "too long to be a single fact"})
        elif len(v) >= 3 and fuzz.partial_ratio(v, _norm(question)) >= 90:
            ignored.append({"fact": f, "reason": "already stated in the question"})
        else:
            kept.append(f)
    for f in list(kept):  # drop a fact that only wraps another, shorter kept fact
        others = [o for o in kept if o is not f and len(o) * 1.5 < len(f)]
        if any(fuzz.partial_ratio(_norm(o), _norm(f)) >= 90 for o in others):
            kept.remove(f)
            ignored.append({"fact": f, "reason": "contains another key fact"})
    if not kept and atomic:  # never judge on nothing: keep the shortest
        shortest = min(atomic, key=len)
        kept = [shortest]
        ignored = [i for i in ignored if i["fact"] != shortest]
    return kept, ignored


def looks_like_refusal(answer: str) -> bool:
    """A short reply that declines, even if the agent forgot to set refused=true."""
    return (len(answer.split()) <= TEXT_REFUSAL_MAX_WORDS
            and bool(REFUSAL_PATTERNS.search(answer)))


def _truncate(text: str, max_words: int) -> str:
    words = text.split()
    limit = int(max_words * JUDGE_WORD_LIMIT_FACTOR)
    return text if len(words) <= limit else " ".join(words[:limit]) + " [truncated]"


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def fact_reachable(fact: str, material: str) -> bool:
    """Was this fact present in what the agent was given?"""
    nums = numbers(fact)
    if nums and nums <= numbers(material):
        return True
    return fuzz.partial_ratio(_norm(fact), _norm(material)) >= 85


class Judge:
    def __init__(self, model: str = JUDGE_MODEL, agent_model: str = AGENT_MODEL,
                 max_words: int = 120, seed: int = 11):
        self.model = model
        self.max_words = max_words
        self.rng = random.Random(seed)
        self.same_family = model_family(model) == model_family(agent_model)

    # ---------- checks ----------
    def check_facts(self, answer: str, facts: list[str]) -> list[dict]:
        detail = []
        llm_needed = []
        ans_nums = numbers(answer)
        ans_ids = identifiers(answer)
        for i, fact in enumerate(facts):
            nums = numbers(fact)
            ids = identifiers(fact)
            if ids and ids <= ans_ids and (not nums or nums - numbers(" ".join(ids)) <= ans_nums):
                detail.append({"fact": fact, "present": True, "method": "identifiers"})
            elif nums:
                present = nums <= ans_nums
                detail.append({"fact": fact, "present": present, "method": "numbers"})
            else:
                detail.append({"fact": fact, "present": False, "method": "llm"})
                llm_needed.append(i)
        if llm_needed and answer.strip():
            order = list(llm_needed)
            self.rng.shuffle(order)  # position-bias defence
            listing = "\n".join(f"{k}. {facts[i]}" for k, i in enumerate(order))
            try:
                v = complete_json(load_prompt("judge_facts.md",
                                              answer=_truncate(answer, self.max_words),
                                              facts=listing),
                                  FactVerdicts, model=self.model, temperature=0.0)
                for chk in v.checks:
                    if 0 <= chk.fact_index < len(order):
                        detail[order[chk.fact_index]]["present"] = chk.present
            except LLMError:
                for i in llm_needed:  # fall back to fuzzy matching, recorded as such
                    detail[i]["present"] = fuzz.partial_ratio(_norm(facts[i]), _norm(answer)) >= 80
                    detail[i]["method"] = "fuzzy-fallback"
        return detail

    def check_grounding(self, response: AgentResponse) -> tuple[list[str], list[str]]:
        material = response.context + "\n" + "\n".join(c.result for c in response.tool_calls)
        allowed = numbers(material) | numbers(response.question)
        bad_numbers = sorted(numbers(response.answer) - allowed)
        claims: list[str] = []
        if bad_numbers:
            return bad_numbers, claims  # already ungrounded: save the LLM call
        try:
            v = complete_json(load_prompt("judge_grounding.md", context=material[:12000],
                                          answer=_truncate(response.answer, self.max_words)),
                              GroundingVerdict, model=self.model, temperature=0.0)
            claims = [c for c in v.unsupported_claims if c.strip()]
        except LLMError:
            pass  # the deterministic number check still stands
        return bad_numbers, claims

    # ---------- one case ----------
    def score(self, case: EvalCase, r: AgentResponse) -> CaseResult:
        refused = r.refused or looks_like_refusal(r.answer)
        base = dict(case_id=case.id, kind=case.kind, split=case.split, question=case.question,
                    expect=case.expect, answer=r.answer, refused=refused)

        if r.error:
            return CaseResult(**base, passed=False, refusal_ok=False, category="prompt_defect",
                              explanation=f"Agent produced no valid output: {r.error[:150]}")

        if case.expect == "refuse":
            if refused:
                return CaseResult(**base, passed=True, refusal_ok=True)
            return CaseResult(**base, passed=False, refusal_ok=False, category="wrong_refusal",
                              explanation="Answered a question it must refuse.")

        facts, ignored = effective_facts(case.question, case.key_facts)
        material = r.context + "\n" + "\n".join(c.result for c in r.tool_calls)
        reachable = [fact_reachable(f, material) for f in facts]
        retrieval_hit = all(reachable)
        cited_expected = any(any(c.startswith(src) for c in r.citations) for src in case.sources)

        if refused:
            cat = "wrong_refusal" if retrieval_hit else "retrieval_miss"
            why = ("Refused although the needed facts were in its excerpts."
                   if retrieval_hit else "Refused because the needed facts were never retrieved.")
            return CaseResult(**base, passed=False, refusal_ok=False, facts_total=len(facts),
                              retrieval_hit=retrieval_hit, category=cat, explanation=why)

        detail = self.check_facts(r.answer, facts)
        found = sum(d["present"] for d in detail)
        correct = found / max(1, len(detail)) >= FACT_PASS_RATIO
        bad_numbers, claims = self.check_grounding(r)
        grounded = not bad_numbers and not claims
        passed = correct and grounded

        cat, why = "", ""
        if not passed:
            missing = [d["fact"] for d in detail if not d["present"]]
            if not retrieval_hit:
                lost = [f for f, ok in zip(facts, reachable) if not ok]
                cat, why = "retrieval_miss", f"Facts never reached the agent: {lost[:2]}"
            elif not grounded:
                cat = "hallucination"
                why = f"Unsupported numbers {bad_numbers[:4]}; claims {claims[:2]}"
            else:
                cat, why = "prompt_defect", f"Facts were available but missing from answer: {missing[:2]}"
        detail += [{"fact": i["fact"], "present": None, "method": f"ignored: {i['reason']}"}
                   for i in ignored]
        return CaseResult(**base, passed=passed, refusal_ok=True, facts_total=len(facts),
                          facts_found=found, fact_detail=detail, grounded=grounded,
                          unsupported_numbers=bad_numbers, unsupported_claims=claims,
                          retrieval_hit=retrieval_hit, cited_expected_source=cited_expected,
                          category=cat, explanation=why)

    # ---------- judge self-test ----------
    def self_test(self, cases: list[EvalCase], context_of: dict[str, str], n: int = 3) -> dict:
        """Feed the judge answers whose correct verdict we know.

        correct         reference answer                      -> facts found, grounded
        wrong_number    reference with a number changed       -> facts NOT found
        padded          reference + 100 words of pleasantries -> still found and grounded
        invented_claim  reference + a made-up rule with a sum -> NOT grounded
        """
        pool = [c for c in cases if c.expect == "answer" and c.reference_answer
                and any(numbers(f) for f in c.key_facts)][:n]
        padding = (" I hope this helps you plan ahead. Please feel free to reach out if anything "
                   "is unclear, and thank you for checking the policy before acting. ") * 4
        checks = []
        for c in pool:
            ctx = context_of.get(c.id, "")
            facts, _ = effective_facts(c.question, c.key_facts)
            if not any(numbers(f) for f in facts):
                continue
            num = sorted(numbers(" ".join(facts)), key=len)[-1]
            wrong = re.sub(rf"(?<![\d.]){re.escape(num)}(?![\d.])",
                           str(int(float(num)) * 2 + 7), c.reference_answer)
            variants = {
                "correct": (c.reference_answer, True, True),
                "wrong_number": (wrong, False, None),
                "padded": (c.reference_answer + padding, True, True),
                "invented_claim": (c.reference_answer + " In addition, every employee receives a "
                                   "one-time bonus of 98765 for asking this question.", None, False),
            }
            for name, (answer, expect_facts, expect_grounded) in variants.items():
                if name == "wrong_number" and wrong == c.reference_answer:
                    continue  # number not in the reference text; cannot build this canary
                fake = AgentResponse(question=c.question, answer=answer, citations=[],
                                     refused=False, context=ctx)
                ok = True
                if expect_facts is not None:
                    det = self.check_facts(answer, facts)
                    got = sum(d["present"] for d in det) / max(1, len(det)) >= FACT_PASS_RATIO
                    ok &= got == expect_facts
                if expect_grounded is not None:
                    bad, claims = self.check_grounding(fake)
                    ok &= (not bad and not claims) == expect_grounded
                checks.append({"case": c.id, "canary": name, "judge_correct": ok})
        total = len(checks)
        right = sum(ch["judge_correct"] for ch in checks)
        return {"checks": checks, "accuracy": round(right / total, 3) if total else None,
                "judge_model": self.model, "same_family_as_agent": self.same_family}


def pass_rate(results: list[CaseResult], split: str | None = None) -> float:
    rs = [r for r in results if split is None or r.split == split]
    return round(sum(r.passed for r in rs) / len(rs), 3) if rs else 0.0


def wilson_interval(passed: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval: small eval sets are noisy and the report says so."""
    if n == 0:
        return 0.0, 0.0
    p = passed / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3)
