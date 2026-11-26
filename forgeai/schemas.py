"""All data contracts for ForgeAI. Every stage reads and writes these."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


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


class Requirements(RequirementsDraft):
    clarifications: list[QA] = Field(default_factory=list)
    documents: list[DocSummary] = Field(default_factory=list)
    inventory: list[dict] = Field(default_factory=list)