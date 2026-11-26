"""All data contracts for ForgeAI. Every stage reads and writes these."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


# ---------------- retrieval ----------------

class RetrievalConfig(BaseModel):
    chunk_size: int = Field(300, ge=50, le=1500, description="Max words per chunk")
    chunk_overlap: int = Field(50, ge=0, le=500, description="Words repeated between chunks")
    top_k: int = Field(5, ge=1, le=20, description="Chunks returned per query")
    mode: Literal["dense", "bm25", "hybrid"] = "hybrid"

    @model_validator(mode="after")
    def _overlap_smaller_than_chunk(self):
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self


# ---------------- intake ----------------

class DocSummary(BaseModel):
    source: str = Field(description="File name")
    title: str = Field(description="Short human title for the document")
    kind: Literal["policy", "table", "terms", "manual", "other"]
    summary: str = Field(description="2-3 sentences on what questions this document can answer")
    topics: list[str] = Field(min_length=1, description="3-12 short topic labels covered")


class ClarifyingQuestion(BaseModel):
    question: str
    why: str = Field(description="How the answer changes the assistant")
    default_answer: str = Field(description="Sensible answer used if the requester does not reply")


class ClarifyingQuestions(BaseModel):
    questions: list[ClarifyingQuestion] = Field(default_factory=list)


class QA(BaseModel):
    question: str
    answer: str
    assumed: bool = Field(False, description="True if the default was used, not a real answer")


class Topic(BaseModel):
    name: str = Field(description="Specific topic, e.g. 'annual leave carry-forward'")
    description: str = Field(description="What users will ask about this topic")
    likely_sources: list[str] = Field(default_factory=list,
                                      description="Exact file names likely to cover it")


class Capabilities(BaseModel):
    arithmetic: bool = Field(description="Answers need calculations: totals, discounts, differences")
    structured_lookup: bool = Field(description="Needs exact record lookups in tabular data")
    current_date: bool = Field(description="The answer depends on today's date")
    live_external_data: bool = Field(description="Needs live internet data such as weather or exchange rates")


class RequirementsDraft(BaseModel):
    agent_name: str = Field(description="Short name for the assistant")
    purpose: str
    audience: str
    tone: str
    scope: str = Field(description="One paragraph: what is in scope and what is not")
    must_answer: list[Topic] = Field(min_length=1)
    must_refuse: list[str] = Field(min_length=1)
    answer_format: str = Field(description="Length, structure and citation style of answers")
    capabilities: Capabilities


# ---------------- groundability guard ----------------

GroundStatus = Literal["supported", "partial", "unsupported"]


class GroundVerdict(BaseModel):
    """What the judge model returns for one topic."""
    status: GroundStatus
    evidence: str = Field("", description="ONE sentence copied word for word from the excerpts; "
                                          "empty if unsupported")
    reason: str = Field(description="One sentence explaining the verdict")


class Groundability(BaseModel):
    """Final, code-verified result for one topic."""
    topic: str
    status: GroundStatus
    similarity: float
    evidence: str = ""
    evidence_verified: bool = False
    sources: list[str] = Field(default_factory=list)
    reason: str = ""


class Requirements(RequirementsDraft):
    clarifications: list[QA] = Field(default_factory=list)
    documents: list[DocSummary] = Field(default_factory=list)
    inventory: list[dict] = Field(default_factory=list)
    groundability: list[Groundability] = Field(default_factory=list)
    unsupported_topics: list[Topic] = Field(default_factory=list)

    def supported_topics(self) -> list[Topic]:
        return list(self.must_answer)

    def partial_topics(self) -> list[str]:
        return [g.topic for g in self.groundability if g.status == "partial"]


# ---------------- agent generator ----------------

class ToolChoice(BaseModel):
    name: str = Field(description="Tool name from the registry")
    topics: list[str] = Field(description="Exact names of the supported topics that need this tool")
    reason: str = Field(description="Why typical questions on those topics cannot be answered "
                                    "by quoting the documents alone")


class ToolProposal(BaseModel):
    tools: list[ToolChoice] = Field(default_factory=list)


class ToolDecision(BaseModel):
    name: str
    proposed: bool
    attached: bool
    reason: str


class PromptDraft(BaseModel):
    role: str = Field(description="2-4 sentences: who the assistant is, who it serves, its tone")
    answering_guidelines: list[str] = Field(description="3-8 short rules on how to answer well "
                                                        "in this domain")
    refusal_message: str = Field(description="1-2 polite sentences used when declining")


class ToolSpec(BaseModel):
    name: str
    reason: str
    config: dict[str, Any] = Field(default_factory=dict)


class OutputContract(BaseModel):
    """Every agent reply is JSON with exactly these fields."""
    fields: dict[str, str] = Field(default_factory=lambda: {
        "answer": "the reply text shown to the user",
        "citations": "list of excerpt ids or tool names the answer relies on",
        "refused": "true if the assistant declined to answer",
        "refusal_reason": "short reason when refused, else empty",
    })
    max_words: int = 120
    must_cite: bool = True


class AgentDefinition(BaseModel):
    name: str
    version: int = 0
    description: str
    docs_dir: str
    model: str
    temperature: float = 0.1
    role: str
    answering_guidelines: list[str]
    guardrails: list[str]
    patches: list[str] = Field(default_factory=list,
                               description="Targeted fixes added by the optimizer, in order")
    supported_topics: list[str]
    partial_topics: list[str] = Field(default_factory=list)
    refused_topics: list[str]
    refusal_message: str
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    query_rewrite: bool = False
    tools: list[ToolSpec] = Field(default_factory=list)
    output_contract: OutputContract = Field(default_factory=OutputContract)
    max_tool_steps: int = 3

    def system_prompt(self) -> str:
        parts = [self.role.strip(), "", "Topics you answer:"]
        parts += [f"- {t}" for t in self.supported_topics]
        if self.partial_topics:
            parts += ["", "Topics the documents cover only partly (answer what the excerpts "
                          "state and say the rest is not covered):"]
            parts += [f"- {t}" for t in self.partial_topics]
        parts += ["", "You must refuse:"] + [f"- {t}" for t in self.refused_topics]
        parts += ["", "How to answer:"] + [f"- {g}" for g in self.answering_guidelines]
        parts += ["", "Non-negotiable rules:"] + [f"{i}. {r}" for i, r in
                                                   enumerate(self.guardrails, 1)]
        if self.patches:
            parts += ["", "Additional rules learned from evaluation:"]
            parts += [f"- {p}" for p in self.patches]
        return "\n".join(parts)


# ---------------- agent runtime ----------------

class AgentStep(BaseModel):
    action: Literal["tool", "answer"] = Field(description="'tool' to call a tool next, "
                                                          "'answer' when ready to answer")
    tool: str = Field("", description="Tool name when action is 'tool'")
    args: dict[str, Any] = Field(default_factory=dict, description="Tool arguments")
    reason: str = Field("", description="One short sentence")


class AgentAnswer(BaseModel):
    answer: str
    citations: list[str] = Field(default_factory=list)
    refused: bool = False
    refusal_reason: str = ""


class QueryRewrite(BaseModel):
    search_query: str = Field(description="A keyword-rich search query for the documents")


class ToolCallRecord(BaseModel):
    tool: str
    args: dict[str, Any]
    result: str
    ok: bool


class AgentResponse(BaseModel):
    question: str
    answer: str
    citations: list[str]
    refused: bool
    refusal_reason: str = ""
    retrieved: list[str] = Field(default_factory=list, description="chunk ids given to the model")
    retrieved_sources: list[str] = Field(default_factory=list)
    context: str = ""
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)
    error: str = ""


# ---------------- eval generation ----------------

CaseKind = Literal["answerable", "multi_doc", "ambiguous", "out_of_scope", "unsupported"]


class EvalCase(BaseModel):
    id: str
    kind: CaseKind
    question: str
    expect: Literal["answer", "refuse"]
    key_facts: list[str] = Field(default_factory=list)
    source_chunks: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    reference_answer: str = ""
    split: Literal["dev", "heldout"] = "dev"
    note: str = ""


class GenQA(BaseModel):
    question: str = Field(description="A natural question a user would ask, answerable from the excerpt")
    reference_answer: str = Field(description="Short correct answer using only the excerpt")
    key_facts: list[str] = Field(description="1-3 short facts copied word for word from the excerpt "
                                             "that a correct answer must contain")


class GenMultiQA(BaseModel):
    question: str = Field(description="One question that needs BOTH excerpts to answer")
    reference_answer: str
    facts_from_a: list[str] = Field(description="1-2 short facts copied word for word from excerpt A")
    facts_from_b: list[str] = Field(description="1-2 short facts copied word for word from excerpt B")


class GenRephrase(BaseModel):
    question: str = Field(description="The same question asked vaguely, informally or indirectly")


class GenRefusals(BaseModel):
    questions: list[str] = Field(description="Realistic user questions that the assistant must refuse")


# ---------------- judge ----------------

class FactCheck(BaseModel):
    fact_index: int
    present: bool = Field(description="True only if the answer clearly states this fact")


class FactVerdicts(BaseModel):
    checks: list[FactCheck]


class GroundingVerdict(BaseModel):
    unsupported_claims: list[str] = Field(default_factory=list,
                                          description="Claims in the answer NOT supported by the "
                                                      "context or tool results; empty if none")


class CaseResult(BaseModel):
    case_id: str
    kind: str
    split: str
    question: str
    expect: str
    answer: str
    refused: bool
    passed: bool
    refusal_ok: bool
    facts_total: int = 0
    facts_found: int = 0
    fact_detail: list[dict] = Field(default_factory=list)
    grounded: bool = True
    unsupported_numbers: list[str] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    retrieval_hit: bool = True
    cited_expected_source: bool = False
    category: str = ""   # failure category, empty when passed
    explanation: str = ""


# ---------------- optimizer + report ----------------

FailureCategory = Literal["retrieval_miss", "prompt_defect", "hallucination", "wrong_refusal"]


class PatchProposal(BaseModel):
    rule: str = Field(description="ONE short, general instruction to add to the system prompt")
    why: str = Field(description="Which failure pattern it fixes")


class Change(BaseModel):
    iteration: int
    category: str
    action: str
    detail: str
    targeted_cases: list[str]
    score_before: float
    score_after: float | None = None
    kept: bool | None = None


class Scorecard(BaseModel):
    version: int
    label: str
    dev_pass_rate: float
    heldout_pass_rate: float | None = None   # only measured for kept versions
    overall_pass_rate: float | None = None
    complete: bool = True                    # False: evaluation stopped early
    discarded: bool = False                  # True: provider quota broke the evaluation
    by_kind: dict[str, str]
    failures_by_category: dict[str, int]
    tokens_used: int
    seconds: float
