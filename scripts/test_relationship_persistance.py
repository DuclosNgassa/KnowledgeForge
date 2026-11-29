import asyncio

from app.factories.agent_factory import create_entity_resolution_agent
from app.factories.neo4j_factory import create_neo4j_driver
from app.repositories.knowledge_graph_repository import (
    KnowledgeGraphRepository,
)
from app.services.entity_resolution_service import (
    EntityResolutionService,
)
from app.services.relationship_persistence_service import (
    RelationshipPersistenceService,
)


async def main():
    driver = create_neo4j_driver()

    try:
        await driver.verify_connectivity()

        repository = KnowledgeGraphRepository(driver)

        entity_agent = create_entity_resolution_agent()

        entity_resolution_service = EntityResolutionService(
            repository=repository,
            agent=entity_agent,
        )

        persistence_service = RelationshipPersistenceService(
            repository=repository,
            entity_resolution_service=entity_resolution_service,
        )

        entities = [
            {
                "name": "OpenAI",
                "entity_type": "ORGANIZATION",
                "description": "AI research and deployment company",
            },
            {
                "name": "ChatGPT",
                "entity_type": "PRODUCT",
                "description": "AI assistant",
            },
        ]

        relationship = {
            "source_entity": "OpenAI",
            "target_entity": "ChatGPT",
            "relationship_type": "DEVELOPED",
            "evidence": "OpenAI developed ChatGPT.",
            "confidence": 0.9,
        }

        result = await persistence_service.persist_relationship(
            relationship=relationship,
            entities=entities,
            document_id="d9d79cec-ad3e-4a1c-a5c8-5e969dfca2ae",
        )

        print(result)

    finally:
        await driver.close()


if __name__ == "__main__":
    asyncio.run(main())
