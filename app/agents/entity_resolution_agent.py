from langchain.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate

from app.schemas.knowledge_graph import EntityResolutionResult


class EntityResolutionAgent:

    def __init__(self, model: BaseChatModel):
        self.model = model

        self.prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                """
                You are an entity resolution specialist.

                Your task is to determine whether two entity
                mentions refer to the same real-world entity.

                Consider:
                - Entity names and possible aliases.
                - Entity types.
                - Available descriptions and context.

                Rules:
                - SAME: Both mentions refer to the same entity.
                - DIFFERENT: They refer to different entities.
                - UNCERTAIN: There is insufficient evidence.

                Do not assume that similar names automatically
                represent the same entity.

                Do not merge entities based only on a shared
                entity type or a vague name similarity.

                When evidence is insufficient, choose UNCERTAIN.
                """
            ),
            (
                "human",
                """
                Entity A:
                Name: {name_a}
                Type: {type_a}
                Description: {description_a}

                Entity B:
                Name: {name_b}
                Type: {type_b}
                Description: {description_b}

                Determine whether these entities refer to
                the same real-world entity.
                """
            ),
        ])

        self.chain = (
                self.prompt
                | self.model.with_structured_output(
            EntityResolutionResult
        )
        )

    async def resolve(
            self,
            entity_a: dict,
            entity_b: dict,
    ) -> EntityResolutionResult:
        return await self.chain.ainvoke({
            "name_a": entity_a["name"],
            "type_a": entity_a["entity_type"],
            "description_a": entity_a.get("description") or "Not available",
            "name_b": entity_b["name"],
            "type_b": entity_b["entity_type"],
            "description_b": entity_b.get("description") or "Not available",
        })
