# from openai import OpenAI
#
# from app.core.settings import settings
#
# client = OpenAI(api_key=settings.openai_api_key)
#
# response = client.responses.create(
#     model="gpt-4o-mini",
#     input="Write a one-sentence bedtime story about a unicorn.",
# )
#
# print(response.output_text)

from app.factories.agent_factory import create_entity_resolution_agent

# import asyncio
#
# from openai import AsyncOpenAI
#
# async def main():
#     async with AsyncOpenAI() as client:
#         response = await client.embeddings.create(
#             model="text-embedding-3-small",
#             input=["KnowledgeForge async embedding test"],
#         )
#         print("Embedding dimensions:", len(response.data[0].embedding))
#
# if __name__ == "__main__":
#     asyncio.run(main())


# import asyncio
#
# from app.dependencies import get_openai_embedding_provider
#
#
# async def main():
#     provider = get_openai_embedding_provider()
#     embedding = await provider.embed_query(
#         "KnowledgeForge async embedding test"
#     )
#     print("Embedding dimensions:", len(embedding))
#
#
# if __name__ == "__main__":
#     asyncio.run(main())

agent = create_entity_resolution_agent()

# async def main():
#     result1 = await agent.resolve(
#         entity_a={
#             "name": "OpenAI",
#             "entity_type": "ORGANIZATION",
#             "description": "AI research and deployment company",
#         },
#         entity_b={
#             "name": "Open AI",
#             "entity_type": "ORGANIZATION",
#             "description": "Company developing artificial intelligence models",
#         },
#     )
#
#     print(f"result-1: {result1}")
#
#     result2 = await agent.resolve(
#         entity_a={
#             "name": "Apple",
#             "entity_type": "ORGANIZATION",
#             "description": "Technology company",
#         },
#         entity_b={
#             "name": "Apple",
#             "entity_type": "CONCEPT",
#             "description": "A fruit commonly used in food",
#         },
#     )
#     print(f"result-2: {result2}")
import asyncio

from app.factories.neo4j_factory import create_neo4j_driver
from app.repositories.knowledge_graph_repository import (
    KnowledgeGraphRepository,
)


async def main():
    driver = create_neo4j_driver()

    try:
        await driver.verify_connectivity()

        repository = KnowledgeGraphRepository(driver)

        candidates = await repository.find_entity_resolution_candidates(
            name="Open AI",
            entity_type="ORGANIZATION",
            description="Company developing artificial intelligence models",
        )

        print(f"Found {len(candidates)} candidates:")

        for candidate in candidates:
            print(candidate)

    finally:
        await driver.close()


if __name__ == "__main__":
    asyncio.run(main())
