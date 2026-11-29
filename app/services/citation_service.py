import re
from dataclasses import dataclass
from uuid import UUID

from app.schemas.agent_response import SourceReference, WebSource
from app.schemas.knowledge_graph import CitedGraphRelationship
from app.schemas.retrieved_document import CitedDocument
from app.schemas.search_result import CitedWebResult


@dataclass(frozen=True)
class CitationSource:
    """A source that can be referenced in a generated answer."""
    citation_id: str
    source_type: str
    content: str
    document_id: UUID | None = None
    chunk_id: UUID | None = None
    filename: str | None = None
    page_number: int | None = None
    title: str | None = None
    url: str | None = None
    claim_id: str | None = None


@dataclass
class CitationRegistry:
    sources: dict[str, CitationSource]

    def get(self, citation_id: str) -> CitationSource | None:
        return self.sources.get(citation_id)

    def document_sources(self) -> list[SourceReference]:
        """Return the retrieved document sources for the API response."""
        result = []
        for source in self.sources.values():
            if source.source_type != "document":
                continue

            if source.document_id is None or source.filename is None:
                continue

            result.append(
                SourceReference(
                    citation_id=source.citation_id,
                    chunk_id=source.chunk_id,
                    document_id=source.document_id,
                    filename=source.filename,
                    page_number=source.page_number,
                    content=source.content,
                )
            )

        return result

    def web_sources(self) -> list[WebSource]:
        """Return the retrieved web sources for the API response."""
        result = []
        for source in self.sources.values():
            if source.source_type != "web":
                continue

            if source.title is None or source.url is None:
                continue

            result.append(
                WebSource(
                    citation_id=source.citation_id,
                    url=source.url,
                    title=source.title,
                )
            )

        return result

    def knowledge_graph_sources(self) -> list[SourceReference]:
        """Return the retrieved knowledge graph claims for the API response."""

        result = []

        for source in self.sources.values():
            if source.source_type != "knowledge_graph":
                continue

            if (
                    source.document_id is None
                    or source.filename is None
                    or source.claim_id is None
            ):
                continue

            result.append(
                SourceReference(
                    citation_id=source.citation_id,
                    source_type="knowledge_graph",
                    document_id=source.document_id,
                    filename=source.filename,
                    content=source.content,
                    claim_id=source.claim_id,
                )
            )

        return result


class CitationService:
    """Build and validate citation references for generated answers."""

    CITATION_PATTERN = re.compile(
        r"\[((?:D|W|G)\d+(?:\s*,\s*(?:D|W|G)\d+)*)\]"
    )

    def build_registry(
            self,
            cited_documents: list[CitedDocument],
            cited_web_results: list[CitedWebResult],
            cited_graph_relationships: list[CitedGraphRelationship],
    ) -> CitationRegistry:

        sources: dict[str, CitationSource] = {}

        for item in cited_documents:
            document = item.document

            sources[item.citation_id] = CitationSource(
                citation_id=item.citation_id,
                source_type="document",
                content=document.content,
                document_id=UUID(document.document_id),
                chunk_id=UUID(document.chunk_id),
                filename=document.filename,
                page_number=document.page_number,
            )

        for item in cited_web_results:
            result = item.result

            sources[item.citation_id] = CitationSource(
                citation_id=item.citation_id,
                source_type="web",
                content=result.content,
                title=result.title,
                url=result.url,
            )

        for item in cited_graph_relationships:
            relationship = item.relationship

            sources[item.citation_id] = CitationSource(
                citation_id=item.citation_id,
                source_type="knowledge_graph",
                content=relationship.evidence,
                document_id=UUID(relationship.document.document_id),
                filename=relationship.document.title,
                claim_id=relationship.claim_id,
            )

        return CitationRegistry(sources=sources)

    def extract_citations(self, answer: str) -> list[str]:
        """Return unique citation labels in order of appearance."""
        citations: list[str] = []

        for match in self.CITATION_PATTERN.finditer(answer):
            citations.extend(
                citation.strip()
                for citation in match.group(1).split(",")
            )

        return citations

    def validate_citations(self, answer: str, registry: CitationRegistry) -> list[str]:
        """Return citation labels that do not exist in the registry."""
        return [
            citation_id
            for citation_id in self.extract_citations(answer)
            if registry.get(citation_id) is None
        ]

    def build_contexts(
            self,
            registry: CitationRegistry,
    ) -> tuple[str, str, str]:
        """Build document and web contexts with stable citation labels."""

        document_blocks: list[str] = []
        web_blocks: list[str] = []
        graph_blocks: list[str] = []

        for source in registry.sources.values():
            if source.source_type == "document":
                document_blocks.append(
                    f"[{source.citation_id}]\n"
                    f"Source: {source.filename}\n"
                    f"Document ID: {source.document_id}\n"
                    f"Chunk ID: {source.chunk_id}\n"
                    f"Page: {source.page_number}\n"
                    f"Content:\n{source.content}"
                )

            elif source.source_type == "web":
                web_blocks.append(
                    f"[{source.citation_id}]\n"
                    f"Title: {source.title}\n"
                    f"URL: {source.url}\n"
                    f"Content:\n{source.content}"
                )

            elif source.source_type == "knowledge_graph":
                graph_blocks.append(
                    f"[{source.citation_id}]\n"
                    f"Document: {source.filename}\n"
                    f"Document ID: {source.document_id}\n"
                    f"Claim ID: {source.claim_id}\n"
                    f"Relationship evidence:\n{source.content}"
                )

        document_context = "\n\n---\n\n".join(document_blocks)
        web_context = "\n\n---\n\n".join(web_blocks)
        graph_context = "\n\n---\n\n".join(graph_blocks)

        return document_context, web_context, graph_context
