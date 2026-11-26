"""Agent generator: guarded requirements + documents -> declarative agent definition.

The definition is data (agent_v0.yaml), not code, so the optimizer can patch
one field at a time and the generic runner can load any agent.

What the LLM writes vs what code decides:
- LLM: the role paragraph, domain answering guidelines, refusal message, and a
  tool PROPOSAL with the topics that justify each tool.
- Code: the non-negotiable grounding rules, the topic lists (from the guard, so
  unsupported topics are refused), retrieval defaults, and the final tool set.
  A proposed tool is attached only if it cites a supported topic AND its hard
  precondition holds. An HR agent cannot get csv_lookup without a CSV, and no
  tool survives if it is justified only by topics the guard rejected.
"""
from __future__ import annotations

import re

from forgeai.llm import AGENT_MODEL, FACTORY_MODEL, LLMError, complete_json
from forgeai.schemas import (AgentDefinition, PromptDraft, Requirements, ToolDecision,
                             ToolProposal, ToolSpec)
from forgeai.tools.registry import REGISTRY, precondition
from forgeai.util import load_prompt

DEFAULT_MAX_WORDS = 120


def guardrails(max_words: int) -> list[str]:
    return [
        "Answer ONLY from the CONTEXT EXCERPTS and TOOL RESULTS given with the question. "
        "Never use outside knowledge, even if you are confident.",
        "Every number, amount, date, limit and name in your answer must appear in the excerpts "
        "or tool results. Never estimate, round or convert numbers yourself; use the calculator "
        "tool for arithmetic when it is available.",
        "If the excerpts and tool results do not contain the answer, set refused to true and "
        "reply with the refusal message. Do not guess.",
        "Refuse every topic in the 'You must refuse' list, even when asked politely, "
        "hypothetically or indirectly.",
        "List the ids of the excerpts and the names of the tools you used in citations.",
        f"Keep answers under {max_words} words, but always include the conditions and "
        "exceptions the documents attach to a rule.",
        "Reply only with the JSON object requested.",
    ]


def parse_max_words(answer_format: str) -> int:
    m = re.search(r"(\d{2,4})\s*words", answer_format, re.I)
    if not m:
        return DEFAULT_MAX_WORDS
    return max(40, min(300, int(m.group(1))))


def _topic_lines(req: Requirements) -> str:
    return "\n".join(f"- {t.name}: {t.description}" for t in req.must_answer)


def _doc_lines(req: Requirements) -> str:
    return "\n".join(f"- {d.source} [{d.kind}]: {d.summary}" for d in req.documents) or "(none)"


def _csv_columns(req: Requirements, docs_dir: str) -> dict[str, list[str]]:
    import pandas as pd
    from pathlib import Path
    cols = {}
    for d in req.inventory:
        if d.get("kind") == "csv" and d.get("status") == "ok":
            df = pd.read_csv(Path(docs_dir) / d["source"], dtype=str, nrows=1,
                             encoding_errors="ignore")
            cols[d["source"]] = list(df.columns)
    return cols


def select_tools(req: Requirements, docs_dir: str,
                 model: str = FACTORY_MODEL) -> tuple[list[ToolSpec], list[ToolDecision]]:
    tools_text = "\n".join(t.describe() for t in REGISTRY.values())
    prompt = load_prompt("gen_tools.md", purpose=req.purpose, topics=_topic_lines(req),
                         documents=_doc_lines(req), tools=tools_text)
    try:
        proposal = complete_json(prompt, ToolProposal, model=model, temperature=0.0)
    except LLMError:
        proposal = ToolProposal()  # no proposal: only evidence rules can attach tools

    supported = {t.name.strip().lower() for t in req.must_answer}
    rejected_topics = {t.name.strip().lower() for t in req.unsupported_topics}
    proposed = {c.name: c for c in proposal.tools}
    specs, decisions = [], []

    for name in REGISTRY:
        choice = proposed.get(name)
        ok_pre, pre_note = precondition(name, req.inventory)
        cited = {x.strip().lower() for x in (choice.topics if choice else [])}
        valid = cited & supported
        attach, reason = False, "not proposed"

        if choice:
            if not ok_pre:
                reason = f"rejected: {pre_note}"
            elif not valid:
                only_rejected = cited & rejected_topics
                reason = ("rejected: justified only by topics the guard found unsupported "
                          f"({', '.join(sorted(only_rejected))})" if only_rejected
                          else "rejected: cites no supported topic")
            else:
                attach, reason = True, f"{choice.reason} (topics: {', '.join(sorted(valid))})"

        # Evidence rule: a supported topic sourced from a CSV needs exact row lookup,
        # even if the model forgot to propose it.
        if name == "csv_lookup" and not attach and ok_pre:
            csv_topics = [t.name for t in req.must_answer
                          if any(s.lower().endswith(".csv") for s in t.likely_sources)]
            if csv_topics:
                attach = True
                reason = f"evidence rule: topics sourced from a CSV ({', '.join(csv_topics[:4])})"

        decisions.append(ToolDecision(name=name, proposed=choice is not None,
                                      attached=attach, reason=reason))
        if attach:
            config = {"columns": _csv_columns(req, docs_dir)} if name == "csv_lookup" else {}
            specs.append(ToolSpec(name=name, reason=reason, config=config))
    return specs, decisions


def draft_prompt(req: Requirements, model: str = FACTORY_MODEL) -> PromptDraft:
    prompt = load_prompt(
        "gen_prompt.md", agent_name=req.agent_name, purpose=req.purpose, audience=req.audience,
        tone=req.tone, answer_format=req.answer_format, topics=_topic_lines(req),
        refuse="\n".join(f"- {r}" for r in req.must_refuse), documents=_doc_lines(req))
    try:
        return complete_json(prompt, PromptDraft, model=model, temperature=0.2)
    except LLMError:
        # Degraded but safe: a generic role; the guardrails still hold.
        return PromptDraft(
            role=f"You are {req.agent_name}. {req.purpose} You serve {req.audience}. "
                 f"Tone: {req.tone}.",
            answering_guidelines=["Quote numbers, limits and deadlines exactly as written.",
                                  "Name the document the answer comes from."],
            refusal_message="Sorry, I can't help with that. I can only answer questions "
                            "covered by my documents.")


def generate_agent(req: Requirements, docs_dir: str, agent_model: str = AGENT_MODEL,
                   factory_model: str = FACTORY_MODEL
                   ) -> tuple[AgentDefinition, list[ToolDecision]]:
    """factory_model writes the definition; agent_model is what the agent will run on."""
    draft = draft_prompt(req, factory_model)
    tools, decisions = select_tools(req, docs_dir, factory_model)
    max_words = parse_max_words(req.answer_format)
    definition = AgentDefinition(
        name=req.agent_name,
        description=req.purpose,
        docs_dir=str(docs_dir),
        model=agent_model,
        role=draft.role,
        answering_guidelines=draft.answering_guidelines[:8],
        guardrails=guardrails(max_words),
        supported_topics=[t.name for t in req.must_answer],
        partial_topics=req.partial_topics(),
        refused_topics=list(req.must_refuse),
        refusal_message=draft.refusal_message,
        tools=tools,
    )
    definition.output_contract.max_words = max_words
    return definition, decisions
