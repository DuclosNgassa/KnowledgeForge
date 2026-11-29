"""
The service will:
1. Retrieve document IDs belonging to the requested knowledge base and user.
2. Find matching entities in Neo4j.
3. Retrieve relationships supported by those documents.
4. Return a combined graph context.
"""

from uuid import UUID

from app.repositories.document_repository import DocumentRepository
from app.repositories.knowledge_graph_repository import KnowledgeGraphRepository
from app.schemas.knowledge_graph import KnowledgeGraphRetrievalResult, GraphEntity, GraphRelationship, GraphDocument


class KnowledgeGraphRetrievalService:

    def __init__(
            self,
            document_repository: DocumentRepository,
            knowledge_graph_repository: KnowledgeGraphRepository,
    ):
        self.document_repository = document_repository
        self.knowledge_graph_repository = knowledge_graph_repository

    async def retrieve(
            self,
            query: str,
            knowledge_base_ids: list[UUID] | None,
            user_id: UUID,
            entity_limit: int = 10,
            relationship_limit: int = 50,
    ) -> KnowledgeGraphRetrievalResult:

        document_ids = (
            await self.document_repository.find_document_ids_by_knowledge_bases(
                knowledge_base_ids=knowledge_base_ids,
                user_id=user_id,
            )
        )

        if not document_ids:
            return KnowledgeGraphRetrievalResult(
                entities=[],
                relationships=[],
                documents=[],
            )

        candidates = await self.knowledge_graph_repository.search_entities(
            query=query,
            limit=entity_limit,
        )

        if not candidates:
            return KnowledgeGraphRetrievalResult(
                entities=[],
                relationships=[],
                documents=[],
            )

        candidate_ids = [entity["id"] for entity in candidates]

        entities = (
            await self.knowledge_graph_repository.find_entities_in_documents(
                entity_ids=candidate_ids,
                document_ids=document_ids,
            )
        )

        if not entities:
            return KnowledgeGraphRetrievalResult(
                entities=[],
                relationships=[],
                documents=[],
            )

        entity_ids = [entity["id"] for entity in entities]

        relationships = (
            await self.knowledge_graph_repository.get_entity_relationships(
                entity_ids=entity_ids,
                document_ids=document_ids,
                limit=relationship_limit,
            )
        )

        document_ids_from_relationships = list({
            UUID(relationship["document_id"])
            for relationship in relationships
            if relationship.get("document_id")
        })

        documents = await self.document_repository.find_documents_by_ids(
            document_ids=document_ids_from_relationships,
            user_id=user_id,
        )

        document_map = {
            str(document.id): {
                "document_id": str(document.id),
                "title": document.title or f"Untitled document ({str(document.id)[:8]})",
            }
            for document in documents
        }

        for relationship in relationships:
            relationship["document"] = document_map.get(
                relationship["document_id"]
            )

        graph_documents = {
            document_id: GraphDocument(**document)
            for document_id, document in document_map.items()
        }

        graph_relationships = [
            GraphRelationship(
                source_id=relationship["source_id"],
                source_name=relationship["source_name"],
                source_type=relationship["source_type"],
                relationship_type=relationship["relationship_type"],
                target_id=relationship["target_id"],
                target_name=relationship["target_name"],
                target_type=relationship["target_type"],
                evidence=relationship["evidence"],
                confidence=relationship["confidence"],
                claim_id=relationship["claim_id"],
                document=graph_documents[relationship["document_id"]],
            )
            for relationship in relationships
        ]

        return KnowledgeGraphRetrievalResult(
            entities=[
                GraphEntity(**entity)
                for entity in entities
            ],
            relationships=graph_relationships,
            documents=list(graph_documents.values()),
        )
