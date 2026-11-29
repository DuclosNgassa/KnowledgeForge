from app.agents.collectors.retrieval_collector import RetrievalCollector
from app.schemas.retrieved_document import RetrievedDocument


def create_document(chunk_id: str) -> RetrievedDocument:
    return RetrievedDocument(
        chunk_id=chunk_id,
        document_id="document-1",
        content=f"Content for {chunk_id}",
        filename="research.pdf",
        page_number=1,
    )


def test_add_documents_assigns_stable_citation_ids():
    collector = RetrievalCollector()

    document_1 = create_document("chunk-1")
    document_2 = create_document("chunk-2")

    collector.add([document_1, document_2])

    assert collector.get_citation_id("chunk-1") == "D1"
    assert collector.get_citation_id("chunk-2") == "D2"


def test_add_documents_deduplicates_by_chunk_id():
    collector = RetrievalCollector()

    document = create_document("chunk-1")

    collector.add([document])
    collector.add([document])

    assert len(collector.get_documents()) == 1
    assert collector.get_citation_id("chunk-1") == "D1"


def test_get_cited_documents_preserves_citation_ids():
    collector = RetrievalCollector()

    document_1 = create_document("chunk-1")
    document_2 = create_document("chunk-2")

    collector.add([document_1, document_2])

    cited_documents = collector.get_cited_documents()

    assert len(cited_documents) == 2
    assert cited_documents[0].citation_id == "D1"
    assert cited_documents[0].document == document_1
    assert cited_documents[1].citation_id == "D2"
    assert cited_documents[1].document == document_2


def test_clear_resets_documents_and_citation_ids():
    collector = RetrievalCollector()

    collector.add([create_document("chunk-1")])
    collector.clear()

    assert collector.get_documents() == []
    assert collector.get_citation_id("chunk-1") is None

    collector.add([create_document("chunk-2")])

    assert collector.get_citation_id("chunk-2") == "D1"
