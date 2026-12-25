from dataclasses import dataclass, field
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.config import settings
from app.llm import get_chat_model
from app.rag.retriever import RetrievalResult, RetrievedChunk

Confidence = Literal["none", "low", "medium", "high"]


class Grade(BaseModel):
    """Structured output from the answerability grader."""
    answerable: bool = Field(description="True only if the context fully answers the specific question asked.")
    supporting_ids: list[str] = Field(description="IDs of chunks that contain the answer.")
    reason: str = Field(description="One short sentence explaining the decision.")


@dataclass
class Decision:
    answerable: bool
    confidence: Confidence
    reason: str
    chunks: list[RetrievedChunk] = field(default_factory=list)
    error: bool = False  # the grader failed, so this says nothing about the knowledge base


GRADER_SYSTEM = """You are a strict answerability grader for an IT/HR help desk.
Decide whether the CONTEXT contains the information needed to answer the QUESTION.

Rules:
- answerable=true ONLY if the specific thing asked is explicitly covered.
- A related but different topic is NOT enough. Example: context about Windows/Mac
  laptops does not answer a question about Linux laptops; domestic travel meal
  limits do not answer a question about international travel.
- Do not use outside knowledge.
- List the IDs of the chunks that support the answer."""


class EscalationPolicy:
    """Layered escalation: no-retrieval fallback → score threshold → LLM grader."""

    def __init__(self, grader_enabled: bool | None = None):
        self.grader_enabled = settings.grader_enabled if grader_enabled is None else grader_enabled
        self._grader = None
        if self.grader_enabled:
            # json_schema, not forced tool calling: current Claude models reject a forced tool_choice
            self._grader = get_chat_model().with_structured_output(Grade, method="json_schema")

    def _grade(self, query: str, chunks: list[RetrievedChunk]) -> Grade:
        context = "\n\n".join(
            f'<chunk id="{c.id}" title="{c.title}">\n{c.content}\n</chunk>' for c in chunks
        )
        return self._grader.invoke(
            [
                SystemMessage(GRADER_SYSTEM),
                HumanMessage(f"<context>\n{context}\n</context>\n\nQUESTION: {query}"),
            ]
        )

    def assess(self, query: str, result: RetrievalResult) -> Decision:
        # Layer 1 — no-retrieval fallback
        if not result.chunks:
            return Decision(False, "none", "No knowledge-base chunks were retrieved.")

        # Layer 2 — retrieval-score threshold
        top = result.top_dense_score
        if top < settings.low_threshold:
            return Decision(False, "low", f"Top similarity {top:.2f} is below threshold {settings.low_threshold}.")
        confidence: Confidence = "high" if top >= settings.high_threshold else "medium"

        if not self.grader_enabled:
            return Decision(True, confidence, f"Top similarity {top:.2f} passed threshold.", result.chunks)

        # Layer 3a — LLM answerability grader
        try:
            grade = self._grade(query, result.chunks)
        except Exception as exc:  # grader failure → fail safe (escalate)
            return Decision(False, confidence, f"Grader error, escalating to be safe: {exc}", error=True)

        if not grade.answerable:
            return Decision(False, confidence, f"Grader: {grade.reason}")

        wanted = set(grade.supporting_ids)
        support = [c for c in result.chunks if c.id in wanted] or result.chunks
        return Decision(True, confidence, f"Grader: {grade.reason}", support)
