"""Structured response contract for document-grounded answers."""

from typing import List, Optional
from pydantic import BaseModel, Field, ConfigDict


class RAGCitation(BaseModel):
    """A citation must point to one retrieved chunk."""
    model_config = ConfigDict(extra="forbid")
    chunk_id: str = Field(min_length=1)
    page: Optional[int] = Field(default=None, ge=1)
    source: Optional[str] = None


class RAGEvidence(BaseModel):
    """An exact source quotation supporting one answer claim."""
    model_config = ConfigDict(extra="forbid")
    claim: str = Field(min_length=1)
    quote: str = Field(min_length=1)
    chunk_id: str = Field(min_length=1)


class RAGAnswer(BaseModel):
    """Grounded answer with verifiable references and evidence."""
    model_config = ConfigDict(extra="forbid")
    answer: str = Field(min_length=1)
    citations: List[RAGCitation] = Field(default_factory=list)
    evidence: List[RAGEvidence] = Field(default_factory=list)
    grounded: bool
    refusal_reason: Optional[str] = None
