"""Generic agent runtime + CLI chat. Loads ANY agent definition the factory produced.

Agent loop per question (plan -> act -> check):
1. Retrieve excerpts (optionally with an LLM-rewritten query).
2. If the agent has tools: up to max_tool_steps rounds of "decide next step"
   (JSON) -> run the tool -> feed the result back.
3. Final answer as JSON (answer, citations, refused, refusal_reason).
4. Check: citations must point at excerpts or tools actually used; invalid
   ones are removed and recorded so the judge can see them.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from forgeai.llm import LLMError, complete_json
from forgeai.retrieval import Index, build_index
from forgeai.schemas import (AgentAnswer, AgentDefinition, AgentResponse, AgentStep,
                             QueryRewrite, ToolCallRecord)
from forgeai.tools.registry import REGISTRY, run_tool
from forgeai.util import ROOT, load_prompt, read_yaml

_INDEX_CACHE: dict[tuple, Index] = {}
_ROW_ID = re.compile(r"\[([^\[\]]+#r\d+)\]")


def resolve_docs(docs_dir: str) -> Path:
    """Relative paths work from the project root, whatever the current folder is."""
    path = Path(docs_dir)
    if not path.is_absolute() and not path.exists() and (ROOT / path).exists():
        return ROOT / path
    return path


def get_index(defn: AgentDefinition) -> Index:
    docs = resolve_docs(defn.docs_dir)
    key = (str(docs.resolve()), defn.retrieval.chunk_size, defn.retrieval.chunk_overlap)
    if key not in _INDEX_CACHE:
        index, _ = build_index(docs, defn.retrieval)
        _INDEX_CACHE[key] = index
    return _INDEX_CACHE[key]


def load_agent(path: str | Path) -> AgentDefinition:
    path = Path(path)
    if path.is_dir():  # a run folder: take the final agent, else the newest version
        final = path / "agent_final.yaml"
        candidates = [final] if final.exists() else sorted(path.glob("agent_v*.yaml"))
        if not candidates:
            raise FileNotFoundError(f"No agent definition in {path}")
        path = candidates[-1]
    return AgentDefinition.model_validate(read_yaml(path))


class AgentRuntime:
    def __init__(self, defn: AgentDefinition):
        self.defn = defn
        self.index = get_index(defn)
        self.system = defn.system_prompt()
        docs = str(resolve_docs(defn.docs_dir))
        self.tool_config = {t.name: {**t.config, "docs_dir": docs} for t in defn.tools}

    # ---- retrieval ----
    def _retrieve(self, question: str):
        cfg = self.defn.retrieval
        hits = self.index.search(question, top_k=cfg.top_k, mode=cfg.mode)
        if self.defn.query_rewrite:
            try:
                rq = complete_json(load_prompt("query_rewrite.md", question=question),
                                   QueryRewrite, model=self.defn.model, temperature=0.0)
                extra = self.index.search(rq.search_query, top_k=cfg.top_k, mode=cfg.mode)
                seen = {h.chunk.id for h in hits}
                hits += [h for h in extra if h.chunk.id not in seen][: max(2, cfg.top_k // 2)]
            except LLMError:
                pass  # rewrite is an optimisation; plain retrieval still works
        return hits

    # ---- tools ----
    def _tools_text(self) -> str:
        return "\n".join(REGISTRY[t.name].describe(t.config) for t in self.defn.tools)

    @staticmethod
    def _results_text(calls: list[ToolCallRecord]) -> str:
        if not calls:
            return "(none)"
        return "\n".join(f"[{c.tool}] args={json.dumps(c.args)}\n{c.result}" for c in calls)

    @staticmethod
    def _short_context(hits, words: int = 70) -> str:
        """The step decision only needs to know what the excerpts are about, not every word."""
        out = []
        for h in hits:
            w = h.chunk.text.split()
            out.append(f"[{h.chunk.id}]\n{' '.join(w[:words])}{' ...' if len(w) > words else ''}")
        return "\n\n".join(out) or "(no excerpts)"

    def _tool_loop(self, question: str, context: str) -> list[ToolCallRecord]:
        calls: list[ToolCallRecord] = []
        attached = {t.name for t in self.defn.tools}
        for _ in range(self.defn.max_tool_steps):
            prompt = load_prompt("agent_step.md", tools=self._tools_text(), context=context,
                                 tool_results=self._results_text(calls), question=question)
            try:
                step = complete_json(prompt, AgentStep, system=self.system,
                                     model=self.defn.model, temperature=0.0)
            except LLMError:
                break
            if step.action != "tool":
                break
            if step.tool not in attached:
                calls.append(ToolCallRecord(tool=step.tool or "?", args=step.args,
                                            result=f"error: tool '{step.tool}' is not available",
                                            ok=False))
                continue
            if any(c.tool == step.tool and c.args == step.args for c in calls):
                break  # repeating the same call will not add information
            result, ok = run_tool(step.tool, step.args, self.tool_config.get(step.tool, {}))
            calls.append(ToolCallRecord(tool=step.tool, args=step.args, result=result, ok=ok))
        return calls

    # ---- answer ----
    def answer(self, question: str) -> AgentResponse:
        hits = self._retrieve(question)
        context = "\n\n".join(f"[{h.chunk.id}]\n{h.chunk.text}" for h in hits) or "(no excerpts)"
        base = dict(question=question, retrieved=[h.chunk.id for h in hits],
                    retrieved_sources=sorted({h.chunk.source for h in hits}), context=context)

        calls = self._tool_loop(question, self._short_context(hits)) if self.defn.tools else []
        prompt = load_prompt("agent_answer.md", context=context,
                             tool_results=self._results_text(calls), question=question,
                             max_words=self.defn.output_contract.max_words)
        try:
            out = complete_json(prompt, AgentAnswer, system=self.system,
                                model=self.defn.model, temperature=self.defn.temperature)
        except LLMError as exc:
            return AgentResponse(**base, answer="", citations=[], refused=False,
                                 tool_calls=calls, error=str(exc))

        valid = set(base["retrieved"]) | {c.tool for c in calls if c.ok}
        for c in calls:  # rows returned by csv_lookup are citable too
            valid |= set(_ROW_ID.findall(c.result))
        cleaned = [c.strip("[] ") for c in out.citations]
        good = [c for c in cleaned if c in valid]
        bad = [c for c in cleaned if c not in valid]
        answer = out.answer.strip()
        if out.refused and not answer:
            answer = self.defn.refusal_message
        return AgentResponse(**base, answer=answer, citations=good, refused=out.refused,
                             refusal_reason=out.refusal_reason, tool_calls=calls,
                             invalid_citations=bad)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Chat with any agent ForgeAI produced")
    parser.add_argument("agent", help="agent_*.yaml file, or a run folder")
    parser.add_argument("-q", "--question", help="ask one question and exit")
    parser.add_argument("--trace", action="store_true", help="show retrieved ids and tool calls")
    args = parser.parse_args(argv)

    defn = load_agent(args.agent)
    runtime = AgentRuntime(defn)
    tools = ", ".join(t.name for t in defn.tools) or "none"
    print(f"{defn.name} (v{defn.version}, model {defn.model}, tools: {tools})")
    print("Type a question, or 'exit'.\n")

    def ask(q: str) -> None:
        r = runtime.answer(q)
        if r.error:
            print(f"[agent error] {r.error}\n")
            return
        print(("[refused] " if r.refused else "") + r.answer)
        if r.citations:
            print(f"  sources: {', '.join(r.citations)}")
        if args.trace:
            print(f"  retrieved: {', '.join(r.retrieved)}")
            for c in r.tool_calls:
                print(f"  tool {c.tool}({json.dumps(c.args)}) -> {c.result[:160]}")
        print()

    if args.question:
        ask(args.question)
        return
    while True:
        try:
            q = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in {"exit", "quit"}:
            break
        if q:
            ask(q)


if __name__ == "__main__":
    main()
