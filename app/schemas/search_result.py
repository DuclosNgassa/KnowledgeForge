from dataclasses import dataclass
from uuid import UUID

from pydantic import BaseModel


@dataclass
class BaseSearchResult:
    content: str

# RAG layer's data structure.
@dataclass(kw_only=True)
class SearchResult(BaseSearchResult):
    chunk_id: UUID
    document_id: UUID
    source: str
    file_name: str
    page_number: int
    score: float


# RAG layer's data structure.
@dataclass(kw_only=True)
class WebSearchResult(BaseSearchResult):
    title: str
    url: str


class CitedWebResult(BaseModel):
    citation_id: str
    result: WebSearchResult
