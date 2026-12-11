"""Strict response and citation models used by the RAG boundary."""
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Citation(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    chunk_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    source_name: str = Field(min_length=1)
    page_number: int = Field(ge=1)
    quote: str = Field(min_length=1, max_length=1200)


class RAGAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    answer: str = Field(min_length=1)
    citations: list[Citation] = Field(default_factory=list)
    grounded: bool
    refusal_reason: str | None = None
    conflicting_sources: bool = False

    @model_validator(mode="after")
    def validate_grounding(self):
        if self.grounded and not self.citations:
            raise ValueError("Grounded answers require at least one citation.")
        if not self.grounded and self.citations:
            raise ValueError("Refusal answers must not contain citations.")
        if self.conflicting_sources and len(self.citations) < 2:
            raise ValueError("Conflicting answers require citations to both passages.")
        return self
