"""Critic-optimizer loop: evaluate -> classify failures -> targeted fix -> re-run.

Rules of the loop:
- At most 3 iterations. Decisions use DEV cases only; held-out cases are only
  measured, so the report can show whether a fix generalised or overfitted.
- Each iteration fixes the (up to) two most frequent failure groups. A fix is
  one small change to one field of the agent definition, never a regeneration.
- Every fix has a ladder of escalating options; a fix that does not raise the
  dev score is reverted and the next rung is tried on the next iteration.
- Every change is logged: what, why, which cases it targeted, score before/after.
- Stops early when dev is perfect, when two iterations in a row gain nothing,
  when no fixes are left, when the token budget is spent, or when the model
  provider's quota runs out (the candidate is discarded, never scored as 0%).

Token economy:
- A candidate is evaluated on dev first and stopped as soon as its failures
  reach the current best's: it can no longer be kept, so the rest is wasted.
- Held-out cases are only run for the baseline and for kept versions.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Callable

from rapidfuzz import fuzz

from forgeai.judge import Judge, pass_rate
from forgeai.llm import FACTORY_MODEL, USAGE, LLMError, ProviderLimitError, complete_json
from forgeai.runner import AgentRuntime
from forgeai.schemas import (AgentDefinition, AgentResponse, CaseResult, Change, EvalCase,
                             PatchProposal, Scorecard)
from forgeai.util import load_prompt

MAX_ITERATIONS = 3
FIXES_PER_ITERATION = 2
PRIORITY = ["retrieval_miss", "hallucination", "over_refusal", "under_refusal", "prompt_defect"]

MEANINGS = {
    "retrieval_miss": "the facts needed were never retrieved for the agent",
    "hallucination": "the answer stated numbers or claims that are not in the sources",
    "over_refusal": "the agent refused questions it had the facts to answer",
    "under_refusal": "the agent answered questions it must refuse",
    "prompt_defect": "the facts were in the excerpts but the answer missed or garbled them",
}

STATIC_RULES = {
    "strict_numbers_rule": "Copy every number, limit and deadline exactly as written in the "
                           "excerpts or tool results; if a detail is not written there, say it is "
                           "not covered instead of filling it in.",
    "answer_when_context_rule": "If the excerpts contain the facts the user asks for, answer with "
                                "them; refuse only when the excerpts do not cover the question or "
                                "it is on the refuse list.",
    "refuse_whole_question_rule": "If any part of a question touches a topic on the refuse list, "
                                  "refuse the whole question politely instead of answering part of it.",
}

LADDERS = {
    "retrieval_miss": ["raise_top_k", "query_rewrite", "smaller_chunks", "raise_top_k"],
    "hallucination": ["strict_numbers_rule", "critic_patch"],
    "over_refusal": ["critic_patch", "answer_when_context_rule"],
    "under_refusal": ["critic_patch", "refuse_whole_question_rule"],
    "prompt_defect": ["critic_patch", "critic_patch"],
}

ProgressFn = Callable[[str], None]


def group_of(r: CaseResult) -> str:
    if r.category == "wrong_refusal":
        return "under_refusal" if r.expect == "refuse" else "over_refusal"
    return r.category


def evaluate(defn: AgentDefinition, cases: list[EvalCase], judge: Judge,
             progress: ProgressFn | None = None, stop_at_failures: int | None = None
             ) -> tuple[list[CaseResult], list[AgentResponse], bool]:
    """Run the agent on cases and judge them. Returns (results, responses, stopped_early).

    ProviderLimitError is NOT caught here: a quota error is not an agent failure.
    """
    runtime = AgentRuntime(defn)
    judge.max_words = defn.output_contract.max_words
    results, responses = [], []
    failures = 0
    for i, case in enumerate(cases, 1):
        response = runtime.answer(case.question)
        if response.error and "provider" in response.error.lower():
            raise ProviderLimitError(response.error)
        result = judge.score(case, response)
        results.append(result)
        responses.append(response)
        failures += not result.passed
        if progress:
            progress(f"    {i:2d}/{len(cases)} {case.id:4} {'PASS' if result.passed else 'FAIL'} "
                     f"{result.category}")
        if stop_at_failures is not None and failures >= stop_at_failures and i < len(cases):
            return results, responses, True
    return results, responses, False


def scorecard(defn: AgentDefinition, results: list[CaseResult], label: str,
              n_dev: int, complete: bool = True) -> Scorecard:
    by_kind = {}
    for kind in sorted({r.kind for r in results}):
        rs = [r for r in results if r.kind == kind]
        by_kind[kind] = f"{sum(r.passed for r in rs)}/{len(rs)}"
    cats = Counter(group_of(r) for r in results if not r.passed)
    dev = [r for r in results if r.split == "dev"]
    has_held = any(r.split == "heldout" for r in results)
    # Stopped early: report the best dev score it could still have reached.
    dev_rate = (sum(r.passed for r in dev) + (n_dev - len(dev))) / max(1, n_dev)
    return Scorecard(version=defn.version, label=label, dev_pass_rate=round(dev_rate, 3),
                     heldout_pass_rate=pass_rate(results, "heldout") if has_held else None,
                     overall_pass_rate=pass_rate(results) if has_held and complete else None,
                     complete=complete, by_kind=by_kind, failures_by_category=dict(cats),
                     tokens_used=USAGE.total_tokens, seconds=round(USAGE.seconds, 1))


class Optimizer:
    def __init__(self, cases: list[EvalCase], judge: Judge, critic_model: str = FACTORY_MODEL,
                 max_iterations: int = MAX_ITERATIONS, budget_tokens: int | None = None,
                 progress: ProgressFn | None = None):
        self.cases = cases
        self.judge = judge
        self.critic_model = critic_model
        self.max_iterations = max_iterations
        self.budget_tokens = budget_tokens
        self.progress = progress or (lambda msg: None)
        self.rung = Counter()        # next ladder position per failure group
        self.changes: list[Change] = []
        self.scorecards: list[Scorecard] = []
        self.history: dict[int, tuple[list[CaseResult], list[AgentResponse]]] = {}
        self.versions: dict[int, AgentDefinition] = {}
        self.stop_reason = ""

    # ---------- fixes ----------
    def _critic_patch(self, defn: AgentDefinition, group: str,
                      failing: list[CaseResult]) -> str | None:
        rules = "\n".join(f"- {x}" for x in defn.guardrails + defn.answering_guidelines + defn.patches)
        lines = []
        for r in failing[:5]:
            lines.append(f"- Question: {r.question}\n  Expected: {r.expect}\n"
                         f"  Agent answered: {r.answer[:300]}\n  Judge: {r.explanation[:200]}")
        prompt = load_prompt("critic_patch.md", category=group, meaning=MEANINGS[group],
                             rules=rules, failures="\n".join(lines))
        existing = defn.guardrails + defn.answering_guidelines + defn.patches
        for _ in range(2):
            try:
                p = complete_json(prompt, PatchProposal, model=self.critic_model, temperature=0.2)
            except LLMError:
                return None
            rule = p.rule.strip()
            problem = ""
            if re.search(r"\d", rule):
                problem = "it contains numbers (it must generalise, not memorise the tests)"
            elif len(rule) > 300:
                problem = "it is longer than 40 words"
            elif any(fuzz.token_set_ratio(rule.lower(), e.lower()) >= 85 for e in existing):
                problem = "it repeats an existing rule"
            if not problem:
                return rule
            prompt += f"\n\nYour previous rule was rejected because {problem}. Write a different one."
        return None

    def _apply(self, defn: AgentDefinition, fix: str, group: str,
               failing: list[CaseResult]) -> str | None:
        """Mutate defn in place; return a description, or None if this fix cannot apply."""
        r = defn.retrieval
        if fix == "raise_top_k":
            if r.top_k >= 12:
                return None
            old, r.top_k = r.top_k, min(12, r.top_k + 3)
            return f"retrieval.top_k {old} -> {r.top_k}"
        if fix == "query_rewrite":
            if defn.query_rewrite:
                return None
            defn.query_rewrite = True
            return "query_rewrite off -> on (LLM rewrites the question into search terms)"
        if fix == "smaller_chunks":
            if r.chunk_size <= 120:
                return None
            old = r.chunk_size
            r.chunk_size = max(120, int(r.chunk_size * 0.6))
            r.chunk_overlap = min(r.chunk_overlap, r.chunk_size // 4)
            return f"retrieval.chunk_size {old} -> {r.chunk_size} (overlap {r.chunk_overlap})"
        if fix in STATIC_RULES:
            rule = STATIC_RULES[fix]
            if rule in defn.patches:
                return None
            defn.patches.append(rule)
            if fix == "strict_numbers_rule":
                defn.temperature = 0.0
            return f"added rule: {rule}"
        if fix == "critic_patch":
            rule = self._critic_patch(defn, group, failing)
            if not rule:
                return None
            defn.patches.append(rule)
            return f"added rule (written by critic): {rule}"
        return None

    def _next_fix(self, defn: AgentDefinition, group: str,
                  failing: list[CaseResult]) -> tuple[str, str] | None:
        ladder = LADDERS[group]
        while self.rung[group] < len(ladder):
            fix = ladder[self.rung[group]]
            self.rung[group] += 1
            detail = self._apply(defn, fix, group, failing)
            if detail:
                return fix, detail
        return None

    # ---------- loop ----------
    def run(self, defn: AgentDefinition) -> AgentDefinition:
        dev_cases = [c for c in self.cases if c.split == "dev"]
        held_cases = [c for c in self.cases if c.split == "heldout"]
        n_dev = len(dev_cases)

        self.progress(f"  evaluating v{defn.version} on {len(self.cases)} cases")
        dev_res, dev_resp, _ = evaluate(defn, dev_cases, self.judge, self.progress)
        held_res, held_resp, _ = evaluate(defn, held_cases, self.judge, self.progress)
        results = dev_res + held_res
        self.history[defn.version] = (results, dev_resp + held_resp)
        self.versions[defn.version] = defn
        self.scorecards.append(scorecard(defn, results, f"v{defn.version} (baseline)", n_dev))
        best = defn
        no_gain = 0

        for it in range(1, self.max_iterations + 1):
            dev_fail = [r for r in results if r.split == "dev" and not r.passed]
            if not dev_fail:
                self.stop_reason = "every dev case passes"
                break
            if self.budget_tokens and USAGE.total_tokens >= self.budget_tokens:
                self.stop_reason = f"token budget of {self.budget_tokens:,} spent"
                break

            counts = Counter(group_of(r) for r in dev_fail)
            groups = sorted(counts, key=lambda g: (-counts[g], PRIORITY.index(g)))
            candidate = best.model_copy(deep=True)
            candidate.version = max(self.history) + 1
            before = pass_rate(results, "dev")
            new_changes = []
            for g in groups:
                if len(new_changes) >= FIXES_PER_ITERATION:
                    break
                failing = [r for r in dev_fail if group_of(r) == g]
                picked = self._next_fix(candidate, g, failing)
                if picked:
                    fix, detail = picked
                    new_changes.append(Change(iteration=it, category=g, action=fix, detail=detail,
                                              targeted_cases=[r.case_id for r in failing],
                                              score_before=before))
            if not new_changes:
                self.stop_reason = "no untried fixes left for the remaining failures"
                break

            self.progress(f"  iteration {it}: " + "; ".join(c.detail[:80] for c in new_changes))
            try:
                c_dev, c_dev_resp, stopped = evaluate(candidate, dev_cases, self.judge,
                                                      self.progress,
                                                      stop_at_failures=len(dev_fail))
                kept = not stopped and pass_rate(c_dev, "dev") > before
                c_held, c_held_resp = [], []
                if kept:
                    c_held, c_held_resp, _ = evaluate(candidate, held_cases, self.judge,
                                                      self.progress)
            except ProviderLimitError as exc:
                self.stop_reason = (f"model provider quota ran out during iteration {it}; that "
                                    f"candidate was discarded, not scored ({exc})")
                self.progress(f"  {self.stop_reason}")
                break

            new_results = c_dev + c_held
            self.history[candidate.version] = (new_results, c_dev_resp + c_held_resp)
            self.versions[candidate.version] = candidate
            after = pass_rate(c_dev, "dev") if not stopped else None
            for c in new_changes:
                c.score_after, c.kept = after, kept
            self.changes += new_changes
            if stopped:
                label = f"v{candidate.version} (stopped early)"
                msg = (f"stopped after {len(c_dev)}/{n_dev} dev cases: already "
                       f"{len(dev_fail)} failures, cannot beat v{best.version}")
            else:
                label = f"v{candidate.version} ({'kept' if kept else 'reverted'})"
                msg = f"dev {before:.0%} -> {after:.0%}: {'kept' if kept else 'reverted'}"
            self.scorecards.append(scorecard(candidate, new_results, label, n_dev,
                                             complete=not stopped))
            self.progress(f"  {msg}")

            if kept:
                best, results, no_gain = candidate, new_results, 0
            else:
                no_gain += 1
                if no_gain >= 2:
                    self.stop_reason = "two iterations in a row without improvement"
                    break
        else:
            self.stop_reason = f"reached the maximum of {self.max_iterations} iterations"
        if not self.stop_reason:
            self.stop_reason = f"reached the maximum of {self.max_iterations} iterations"
        return best
