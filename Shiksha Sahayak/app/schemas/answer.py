"""Structured response contract for document-grounded answers."""

from typing import List, Optional
from pydantic import BaseModel, Field, ConfigDict


class RAGCitation(BaseModel):
    """A citation must point to one retrieved chunk."""
    model_config = ConfigDict(extra="forbid")
    chunk_id: str = Field(min_length=1)
    page: Optional[int] = Field(default=None, ge=1)
    source: Optional[str] = None


class RAGAnswer(BaseModel):
    """Grounded answer with verifiable references."""
    model_config = ConfigDict(extra="forbid")
    answer: str = Field(min_length=1)
    citations: List[RAGCitation] = Field(default_factory=list)
    grounded: bool
    refusal_reason: Optional[str] = None
