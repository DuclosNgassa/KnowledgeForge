from app.schemas.knowledge_graph import GraphRelationship, CitedGraphRelationship


class GraphRetrievalCollector:
    def __init__(self) -> None:
        self._relationships: dict[str, GraphRelationship] = {}

    def add(self, relationships: list[GraphRelationship]) -> None:
        for relationship in relationships:
            self._relationships[relationship.claim_id] = relationship

    def get_relationships(self) -> list[GraphRelationship]:
        return list(self._relationships.values())

    def get_citation_id(self, claim_id: str) -> str | None:
        for index, relationship in enumerate(
                self._relationships.values(),
                start=1,
        ):
            if relationship.claim_id == claim_id:
                return f"G{index}"

        return None

    def get_cited_relationships(self) -> list[CitedGraphRelationship]:
        return [
            CitedGraphRelationship(
                citation_id=self.get_citation_id(relationship.claim_id) or "",
                relationship=relationship,
            )
            for relationship in self.get_relationships()
        ]

    def clear(self) -> None:
        self._relationships.clear()
