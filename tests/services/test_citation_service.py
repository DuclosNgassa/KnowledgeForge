from uuid import uuid4

from app.services.citation_service import (
    CitationService,
)
from app.schemas.knowledge_graph import (
    CitedGraphRelationship,
    GraphDocument,
    GraphRelationship,
)


def test_build_registry_preserves_graph_citation_id():
    citation_service = CitationService()

    document_id = uuid4()
    claim_id = str(uuid4())

    relationship = GraphRelationship(
        source_id="entity-1",
        source_name="OpenAI",
        source_type="ORGANIZATION",
        relationship_type="DEVELOPED",
        target_id="entity-2",
        target_name="GPT",
        target_type="PRODUCT",
        evidence="OpenAI developed GPT.",
        confidence=0.95,
        claim_id=claim_id,
        document=GraphDocument(
            document_id=str(document_id),
            title="AI Research",
        ),
    )

    registry = citation_service.build_registry(
        cited_documents=[],
        cited_web_results=[],
        cited_graph_relationships=[
            CitedGraphRelationship(
                citation_id="G1",
                relationship=relationship,
            )
        ],
    )

    source = registry.get("G1")

    assert source is not None
    assert source.citation_id == "G1"
    assert source.source_type == "knowledge_graph"
    assert source.document_id == document_id
    assert source.filename == "AI Research"
    assert source.claim_id == claim_id
    assert source.content == "OpenAI developed GPT."


def test_knowledge_graph_sources_returns_graph_source():
    citation_service = CitationService()

    document_id = uuid4()
    claim_id = str(uuid4())

    relationship = GraphRelationship(
        source_id="entity-1",
        source_name="OpenAI",
        source_type="ORGANIZATION",
        relationship_type="DEVELOPED",
        target_id="entity-2",
        target_name="GPT",
        target_type="PRODUCT",
        evidence="OpenAI developed GPT.",
        confidence=0.95,
        claim_id=claim_id,
        document=GraphDocument(
            document_id=str(document_id),
            title="AI Research",
        ),
    )

    registry = citation_service.build_registry(
        cited_documents=[],
        cited_web_results=[],
        cited_graph_relationships=[
            CitedGraphRelationship(
                citation_id="G1",
                relationship=relationship,
            )
        ],
    )

    sources = registry.knowledge_graph_sources()

    assert len(sources) == 1
    assert sources[0].citation_id == "G1"
    assert sources[0].source_type == "knowledge_graph"
    assert sources[0].document_id == document_id
    assert sources[0].claim_id == claim_id
    assert sources[0].content == "OpenAI developed GPT."


def test_build_contexts_includes_graph_evidence():
    citation_service = CitationService()

    relationship = GraphRelationship(
        source_id="entity-1",
        source_name="OpenAI",
        source_type="ORGANIZATION",
        relationship_type="DEVELOPED",
        target_id="entity-2",
        target_name="GPT",
        target_type="PRODUCT",
        evidence="OpenAI developed GPT.",
        confidence=0.95,
        claim_id="claim-123",
        document=GraphDocument(
            document_id=str(uuid4()),
            title="AI Research",
        ),
    )

    registry = citation_service.build_registry(
        cited_documents=[],
        cited_web_results=[],
        cited_graph_relationships=[
            CitedGraphRelationship(
                citation_id="G1",
                relationship=relationship,
            )
        ],
    )

    document_context, web_context, graph_context = (
        citation_service.build_contexts(registry)
    )

    assert document_context == ""
    assert web_context == ""
    assert "[G1]" in graph_context
    assert "AI Research" in graph_context
    assert "claim-123" in graph_context
    assert "OpenAI developed GPT." in graph_context


def test_extract_citations_supports_document_web_and_graph():
    citation_service = CitationService()

    answer = (
        "OpenAI developed GPT [D1]. "
        "Additional information is available [W1]. "
        "The graph also contains this relationship [G1]."
    )

    citations = citation_service.extract_citations(answer)

    assert citations == ["D1", "W1", "G1"]


def test_extract_citations_supports_multiple_citations():
    citation_service = CitationService()

    answer = "OpenAI developed GPT [D1, G1]."

    citations = citation_service.extract_citations(answer)

    assert citations == ["D1", "G1"]


def test_validate_citations_returns_unknown_citation_ids():
    citation_service = CitationService()

    registry = citation_service.build_registry(
        cited_documents=[],
        cited_web_results=[],
        cited_graph_relationships=[],
    )

    answer = "OpenAI developed GPT [D1, G1]."

    invalid_citations = citation_service.validate_citations(
        answer=answer,
        registry=registry,
    )

    assert invalid_citations == ["D1", "G1"]


def test_validate_citations_accepts_graph_citation():
    citation_service = CitationService()

    relationship = GraphRelationship(
        source_id="entity-1",
        source_name="OpenAI",
        source_type="ORGANIZATION",
        relationship_type="DEVELOPED",
        target_id="entity-2",
        target_name="GPT",
        target_type="PRODUCT",
        evidence="OpenAI developed GPT.",
        confidence=0.95,
        claim_id="claim-123",
        document=GraphDocument(
            document_id=str(uuid4()),
            title="AI Research",
        ),
    )

    registry = citation_service.build_registry(
        cited_documents=[],
        cited_web_results=[],
        cited_graph_relationships=[
            CitedGraphRelationship(
                citation_id="G1",
                relationship=relationship,
            )
        ],
    )

    invalid_citations = citation_service.validate_citations(
        answer="OpenAI developed GPT [G1].",
        registry=registry,
    )

    assert invalid_citations == []
