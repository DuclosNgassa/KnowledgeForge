from app.agents.entity_resolution_agent import EntityResolutionAgent
from app.repositories.knowledge_graph_repository import KnowledgeGraphRepository


class EntityResolutionService:
    def __init__(
            self,
            repository: KnowledgeGraphRepository,
            agent: EntityResolutionAgent,
    ):
        self.repository = repository
        self.agent = agent

    async def resolve_entity(
            self,
            entity: dict,
            document_id: str,
    ) -> dict:
        candidates = await self.repository.find_entity_resolution_candidates(
            name=entity["name"],
            entity_type=entity["entity_type"],
            description=entity.get("description"),
        )

        uncertain_candidate = None
        resolved_entity = None
        decision = None
        reasoning = None

        for candidate in candidates:
            resolution = await self.agent.resolve(
                entity_a=entity,
                entity_b=candidate,
            )

            if resolution.decision == "SAME":
                resolved_entity = candidate
                decision = "SAME"
                reasoning = resolution.reasoning
                break

            if resolution.decision == "UNCERTAIN":
                uncertain_candidate = {
                    "entity": candidate,
                    "reasoning": resolution.reasoning,
                }

        if resolved_entity is None:
            if uncertain_candidate:
                return {
                    "decision": "UNCERTAIN",
                    "entity": uncertain_candidate["entity"],
                    "reasoning": uncertain_candidate["reasoning"],
                    "mention": None,
                }

            resolved_entity = await self.repository.create_entity(
                name=entity["name"],
                entity_type=entity["entity_type"],
                description=entity.get("description"),
            )

            decision = "CREATED"
            reasoning = "No existing candidate matched the entity."

        mention = await self.repository.create_entity_mention(
            entity_id=resolved_entity["id"],
            document_id=document_id,
            name=entity["name"],
            entity_type=entity["entity_type"],
            description=entity.get("description"),
        )

        return {
            "decision": decision,
            "entity": resolved_entity,
            "mention": mention,
            "reasoning": reasoning,
        }
