from collections.abc import Awaitable, Callable
from uuid import NAMESPACE_URL, uuid5

from app.agents.relationship_extraction_agent import (
    RelationshipExtractionAgent,
)
from app.core.exceptions.exceptions import StaleKnowledgeGraphGenerationError
from app.repositories.knowledge_graph_repository import (
    KnowledgeGraphRepository,
)
from app.services.entity_resolution_service import (
    EntityResolutionService,
)
from app.utils.entity_normalizer import normalize_entity_name


class KnowledgeGraphService:
    def __init__(
            self,
            repository: KnowledgeGraphRepository,
            entity_resolution_service: EntityResolutionService,
            relationship_extraction_agent: RelationshipExtractionAgent,
    ):
        self.repository = repository
        self.entity_resolution_service = entity_resolution_service
        self.relationship_extraction_agent = relationship_extraction_agent

    async def build_document_graph(
            self,
            document_id: str,
            summary: str,
            extraction_data: dict,
            validate_generation: Callable[[], Awaitable[bool]],
    ) -> dict:
        entities = extraction_data.get("named_entities", [])
        key_findings = extraction_data.get("key_findings", [])

        # Step 1: Extract relationships from the document information.
        extraction_result = (
            await self.relationship_extraction_agent.extract_relationships(
                summary=summary,
                entities=entities,
                key_findings=key_findings,
            )
        )

        # Step 2: Resolve each distinct entity only once.
        resolved_entities = {}
        entity_results = []

        for entity in entities:
            entity_key = (
                entity["entity_type"],
                normalize_entity_name(entity["name"]),
            )

            if entity_key in resolved_entities:
                continue

            result = await self.entity_resolution_service.resolve_entity(
                entity=entity,
                document_id=document_id,
            )

            resolved_entities[entity_key] = result
            entity_results.append(result)

        # Step 3: Persist relationships using canonical entity IDs.
        persisted_relationships = []
        skipped_relationships = []

        for relationship in extraction_result.relationships:
            source_key = (
                relationship.source_entity_type,
                normalize_entity_name(relationship.source_entity),
            )
            target_key = (
                relationship.target_entity_type,
                normalize_entity_name(relationship.target_entity),
            )

            source_result = resolved_entities.get(source_key)
            target_result = resolved_entities.get(target_key)

            if source_result is None or target_result is None:
                skipped_relationships.append({
                    "relationship": relationship.model_dump(),
                    "reason": "Relationship references an unknown entity.",
                })
                continue

            if (
                    source_result["decision"] == "UNCERTAIN"
                    or target_result["decision"] == "UNCERTAIN"
            ):
                skipped_relationships.append({
                    "relationship": relationship.model_dump(),
                    "reason": "At least one entity could not be resolved.",
                })
                continue

            source_id = source_result["entity"]["id"]
            target_id = target_result["entity"]["id"]

            claim_id = str(uuid5(
                NAMESPACE_URL,
                (
                    f"{document_id}:"
                    f"{source_id}:"
                    f"{relationship.relationship_type}:"
                    f"{target_id}:"
                    f"{relationship.evidence}"
                ),
            ))

            persisted = await self.repository.create_relationship(
                source_id=source_id,
                target_id=target_id,
                relationship_type=relationship.relationship_type,
                claim_id=claim_id,
                document_id=document_id,
                evidence=relationship.evidence,
                confidence=relationship.confidence,
            )

            if persisted:
                persisted_relationships.append(persisted)
            else:
                skipped_relationships.append({
                    "relationship": relationship.model_dump(),
                    "reason": "Could not find source or target entity in Neo4j.",
                })

        deleted_relationships = 0

        if not skipped_relationships:
            is_valid = await validate_generation()

            if not is_valid:
                raise StaleKnowledgeGraphGenerationError(
                    "Knowledge graph generation is no longer active."
                )

            current_claim_ids = [
                relationship["claim_id"]
                for relationship in persisted_relationships
            ]

            deleted_relationships = (
                await self.repository.reconcile_document_relationships(
                    document_id=document_id,
                    current_claim_ids=current_claim_ids,
                )
            )

        return {
            "document_id": document_id,
            "entities_processed": len(entity_results),
            "relationships_extracted": len(
                extraction_result.relationships
            ),
            "relationships_persisted": len(persisted_relationships),
            "relationships_skipped": len(skipped_relationships),
            "relationships": persisted_relationships,
            "skipped": skipped_relationships,
            "relationships_deleted": deleted_relationships,
        }
