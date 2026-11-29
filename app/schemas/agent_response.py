from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

from app.schemas.citation_validation import CitationGroundingReport


# API/LLM layer's data structure.
class AgentResponse(BaseModel):
    answer: str
    sources: list[SourceReference] = Field(default_factory=list)
    web_sources: list[WebSource] = Field(default_factory=list)
    citation_validation: CitationGroundingReport | None = None


class SourceReference(BaseModel):
    citation_id: str
    document_id: UUID
    filename: str
    content: str

    source_type: Literal["document", "knowledge_graph"] = "document"

    chunk_id: UUID | None = None
    page_number: int | None = None
    claim_id: str | None = None


class WebSource(BaseModel):
    citation_id: str
    title: str
    url: str