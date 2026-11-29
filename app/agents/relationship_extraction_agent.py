from langchain.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate

from app.schemas.knowledge_graph import RelationshipExtractionResult


class RelationshipExtractionAgent:
    def __init__(self, model: BaseChatModel):
        self.model = model

        self.prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                """
                You are a knowledge graph relationship extraction specialist.

                Your task is to identify meaningful relationships between
                entities based exclusively on the supplied document information.

                Rules:
                - Extract only relationships supported by the supplied information.
                - Do not use external knowledge or assumptions.
                - Only use entities from the provided entity list.
                - Do not invent entities or relationships.
                - The source_entity is the entity performing or originating
                  the relationship.
                - The target_entity is the entity receiving or being affected
                  by the relationship.
                - Preserve the direction of relationships.
                - Evidence must be a supporting statement from the supplied
                  information. Do not fabricate quotations.
                - If no relationship can be established, return an empty list.
                - Do not infer a relationship merely because two entities
                  appear in the same document.
                """
            ),
            (
                "human",
                """
                Document summary:
                {summary}

                Extracted entities:
                {entities}

                Key findings:
                {key_findings}

                Extract all relationships supported by this information.
                """
            ),
        ])

        self.chain = (
                self.prompt
                | self.model.with_structured_output(RelationshipExtractionResult)
        )

    async def extract_relationships(
            self,
            summary: str,
            entities: list[dict],
            key_findings: list[str],
    ) -> RelationshipExtractionResult:
        return await self.chain.ainvoke({
            "summary": summary,
            "entities": entities,
            "key_findings": key_findings,
        })
