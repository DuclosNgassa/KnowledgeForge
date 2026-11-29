import asyncio

from app.factories.agent_factory import create_entity_resolution_agent
from app.factories.neo4j_factory import create_neo4j_driver
from app.repositories.knowledge_graph_repository import (
    KnowledgeGraphRepository,
)
from app.services.entity_resolution_service import (
    EntityResolutionService,
)


async def main():
    driver = create_neo4j_driver()

    try:
        await driver.verify_connectivity()

        repository = KnowledgeGraphRepository(driver)
        agent = create_entity_resolution_agent()

        service = EntityResolutionService(
            repository=repository,
            agent=agent,
        )

        result = await service.resolve_entity(
            entity={
                "name": "Open AI",
                "entity_type": "ORGANIZATION",
                "description": "Company developing artificial intelligence models",
            },
            document_id="341b8dd9-4da6-4979-a6ff-5ce89d63b19c",
        )

        print(result)

    finally:
        await driver.close()


if __name__ == "__main__":
    asyncio.run(main())
