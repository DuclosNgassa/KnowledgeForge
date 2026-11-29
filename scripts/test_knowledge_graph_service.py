import asyncio

from app.factories.agent_factory import create_entity_resolution_agent, create_relationship_extraction_agent
from app.factories.neo4j_factory import create_neo4j_driver
from app.repositories.knowledge_graph_repository import (
    KnowledgeGraphRepository,
)
from app.services.entity_resolution_service import (
    EntityResolutionService,
)
from app.services.knowledge_graph_service import (
    KnowledgeGraphService,
)


async def main():
    driver = create_neo4j_driver()

    try:
        await driver.verify_connectivity()

        repository = KnowledgeGraphRepository(driver)

        entity_resolution_service = EntityResolutionService(
            repository=repository,
            agent=create_entity_resolution_agent(),
        )

        knowledge_graph_service = KnowledgeGraphService(
            repository=repository,
            entity_resolution_service=entity_resolution_service,
            relationship_extraction_agent=(
                create_relationship_extraction_agent()
            ),
        )

        result = await knowledge_graph_service.build_document_graph(
            document_id="d9d79cec-ad3e-4a1c-a5c8-5e969dfca2ae",
            summary=(
                "OpenAI is an AI research and deployment company. "
                "It developed ChatGPT."
            ),
            extraction_data={
                "named_entities": [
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
                ],
                "key_findings": [
                    "OpenAI developed ChatGPT."
                ],
            },
        )

        print(result)

    finally:
        await driver.close()


if __name__ == "__main__":
    asyncio.run(main())
