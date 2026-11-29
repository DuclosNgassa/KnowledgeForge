from uuid import uuid4

from app.agents.collectors.graph_retrieval_collector import (
    GraphRetrievalCollector,
)
from app.schemas.knowledge_graph import (
    GraphDocument,
    GraphRelationship,
)


def create_relationship(claim_id: str) -> GraphRelationship:
    return GraphRelationship(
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
            document_id=str(uuid4()),
            title="AI Research",
        ),
    )


def test_add_relationships_assigns_stable_citation_ids():
    collector = GraphRetrievalCollector()

    relationship_1 = create_relationship("claim-1")
    relationship_2 = create_relationship("claim-2")

    collector.add([relationship_1, relationship_2])

    assert collector.get_citation_id("claim-1") == "G1"
    assert collector.get_citation_id("claim-2") == "G2"


def test_add_relationships_deduplicates_by_claim_id():
    collector = GraphRetrievalCollector()

    relationship = create_relationship("claim-1")

    collector.add([relationship])
    collector.add([relationship])

    assert len(collector.get_relationships()) == 1
    assert collector.get_citation_id("claim-1") == "G1"


def test_get_cited_relationships_preserves_citation_ids():
    collector = GraphRetrievalCollector()

    relationship_1 = create_relationship("claim-1")
    relationship_2 = create_relationship("claim-2")

    collector.add([relationship_1, relationship_2])

    cited_relationships = collector.get_cited_relationships()

    assert len(cited_relationships) == 2
    assert cited_relationships[0].citation_id == "G1"
    assert cited_relationships[0].relationship == relationship_1
    assert cited_relationships[1].citation_id == "G2"
    assert cited_relationships[1].relationship == relationship_2


def test_clear_resets_relationships_and_citation_ids():
    collector = GraphRetrievalCollector()

    collector.add([create_relationship("claim-1")])
    collector.clear()

    assert collector.get_relationships() == []
    assert collector.get_citation_id("claim-1") is None

    collector.add([create_relationship("claim-2")])

    assert collector.get_citation_id("claim-2") == "G1"
