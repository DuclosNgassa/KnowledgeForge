import asyncio

from app.factories.agent_factory import create_relationship_extraction_agent


async def main():
    agent = create_relationship_extraction_agent()

    result = await agent.extract_relationships(
        summary=(
            "OpenAI is an artificial intelligence research and "
            "deployment company. It developed ChatGPT, an AI assistant."
        ),
        entities=[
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
        key_findings=[
            "OpenAI developed ChatGPT.",
            "ChatGPT is an AI assistant.",
        ],
    )

    for relationship in result.relationships:
        print(relationship.model_dump())


if __name__ == "__main__":
    asyncio.run(main())
