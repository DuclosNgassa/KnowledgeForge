from uuid import UUID

from langchain_core.tools import tool

from app.agents.collectors.graph_retrieval_collector import GraphRetrievalCollector
from app.schemas.knowledge_graph import CitedGraphRelationship
from app.services.knowledge_graph_retrieval_service import KnowledgeGraphRetrievalService


def create_knowledge_graph_tool(
        service: KnowledgeGraphRetrievalService,
        knowledge_base_ids: list[UUID] | None,
        user_id: UUID,
        collector: GraphRetrievalCollector | None = None,
):
    @tool
    async def search_knowledge_graph(query: str) -> list[CitedGraphRelationship]:
        """
        Search the user's knowledge graph for entities and their relationships.

        Use this tool when questions involve connections between entities,
        such as who developed a product, which technologies an organization
        uses, or how two entities are related.

        Search is restricted to the user's selected knowledge bases.
        """

        result = await service.retrieve(
            query=query,
            knowledge_base_ids=knowledge_base_ids,
            user_id=user_id,
        )

        if collector is not None:
            collector.add(result.relationships)

        return [
            CitedGraphRelationship(
                citation_id=(
                    collector.get_citation_id(relationship.claim_id)
                    if collector is not None
                    else ""
                ),
                relationship=relationship,
            )
            for relationship in result.relationships
        ]

    return search_knowledge_graph
