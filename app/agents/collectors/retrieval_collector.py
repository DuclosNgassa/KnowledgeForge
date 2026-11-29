from dataclasses import dataclass, field

from app.schemas.retrieved_document import RetrievedDocument, CitedDocument


@dataclass
class RetrievalCollector:
    documents: dict[str, RetrievedDocument] = field(default_factory=dict)

    def add(self, documents: list[RetrievedDocument]) -> None:
        for document in documents:
            self.documents[document.chunk_id] = document

    def get_documents(self) -> list[RetrievedDocument]:
        return list(self.documents.values())

    def get_citation_id(self, chunk_id: str) -> str | None:
        for index, document in enumerate(self.documents.values(), start=1):
            if document.chunk_id == chunk_id:
                return f"D{index}"

        return None

    def get_cited_documents(self) -> list[CitedDocument]:
        return [
            CitedDocument(
                citation_id=self.get_citation_id(document.chunk_id) or "",
                document=document,
            )
            for document in self.get_documents()
        ]

    def clear(self):
        self.documents.clear()
