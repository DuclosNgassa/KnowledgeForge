from uuid import NAMESPACE_URL, uuid5

from app.repositories.knowledge_graph_repository import (
    KnowledgeGraphRepository,
)
from app.services.entity_resolution_service import (
    EntityResolutionService,
)


class RelationshipPersistenceService:
    def __init__(
            self,
            repository: KnowledgeGraphRepository,
            entity_resolution_service: EntityResolutionService,
    ):
        self.repository = repository
        self.entity_resolution_service = entity_resolution_service

    async def persist_relationship(
            self,
            relationship: dict,
            entities: list[dict],
            document_id: str,
    ) -> dict:

        source_entity = next(
            (
                entity for entity in entities
                if entity["name"] == relationship["source_entity"]
            ),
            None,
        )

        target_entity = next(
            (
                entity for entity in entities
                if entity["name"] == relationship["target_entity"]
            ),
            None,
        )

        if source_entity is None or target_entity is None:
            raise ValueError(
                "Relationship references an entity not present "
                "in the extracted entity list."
            )

        source_result = await self.entity_resolution_service.resolve_entity(
            entity=source_entity,
            document_id=document_id,
        )

        target_result = await self.entity_resolution_service.resolve_entity(
            entity=target_entity,
            document_id=document_id,
        )

        if (
                source_result["decision"] == "UNCERTAIN"
                or target_result["decision"] == "UNCERTAIN"
        ):
            return {
                "decision": "SKIPPED",
                "reason": "At least one entity could not be resolved.",
            }

        source_id = source_result["entity"]["id"]
        target_id = target_result["entity"]["id"]

        claim_id = str(uuid5(
            NAMESPACE_URL,
            (
                f"{document_id}:"
                f"{source_id}:"
                f"{relationship['relationship_type']}:"
                f"{target_id}:"
                f"{relationship['evidence']}"
            ),
        ))

        persisted = await self.repository.create_relationship(
            source_id=source_id,
            target_id=target_id,
            relationship_type=relationship["relationship_type"],
            claim_id=claim_id,
            document_id=document_id,
            evidence=relationship["evidence"],
            confidence=relationship["confidence"],
        )

        return {
            "decision": "PERSISTED" if persisted else "SKIPPED",
            "relationship": persisted,
        }
