from dataclasses import dataclass
from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

from app.models.enums import KnowledgeGraphStatus


class EntityResolutionResult(BaseModel):
    decision: Literal["SAME", "DIFFERENT", "UNCERTAIN"] = Field(
        description=(
            "Whether the two entity mentions refer to the same "
            "real-world entity."
        )
    )

    reasoning: str = Field(
        description=(
            "Explanation based on the names, entity types, "
            "and available contextual information."
        )
    )


RelationshipType = Literal[
    "DEVELOPED",
    "FOUNDED",
    "WORKS_FOR",
    "USES",
    "PART_OF",
    "COLLABORATES_WITH",
    "ACQUIRED",
    "COMPETES_WITH",
]


class ExtractedRelationship(BaseModel):
    source_entity: str = Field(
        description="Name of the entity from which the relationship originates."
    )
    target_entity: str = Field(
        description="Name of the entity toward which the relationship points."
    )
    relationship_type: RelationshipType = Field(
        description="The semantic type of the relationship."
    )
    evidence: str = Field(
        description=(
            "Supporting statement from the supplied document information. "
            "Do not invent evidence."
        )
    )
    confidence: float = Field(
        ge=0,
        le=1,
        description="Model-estimated confidence in the extracted relationship."
    )

    source_entity_type: str = Field(
        description="Entity type of the source entity."
    )

    target_entity_type: str = Field(
        description="Entity type of the target entity."
    )


class RelationshipExtractionResult(BaseModel):
    relationships: list[ExtractedRelationship] = Field(
        description="Relationships explicitly supported by the supplied information."
    )


class CreateDocumentKnowledgeGraphResponse(BaseModel):
    id: UUID
    document_id: UUID
    generation_id: UUID | None
    status: KnowledgeGraphStatus
    created_at: datetime
    error_message: str | None
    started_at: datetime | None
    completed_at: datetime | None


class DocumentKnowledgeGraphResponse(BaseModel):
    id: UUID
    document_id: UUID
    generation_id: UUID | None
    status: KnowledgeGraphStatus
    created_at: datetime
    error_message: str | None
    started_at: datetime | None
    completed_at: datetime | None


class GraphEntity(BaseModel):
    id: str
    name: str
    entity_type: str
    description: str | None = None


class GraphDocument(BaseModel):
    document_id: str
    title: str


class GraphRelationship(BaseModel):
    source_id: str
    source_name: str
    source_type: str

    relationship_type: str

    target_id: str
    target_name: str
    target_type: str

    evidence: str
    confidence: float = Field(ge=0, le=1)

    claim_id: str
    document: GraphDocument


class KnowledgeGraphRetrievalResult(BaseModel):
    entities: list[GraphEntity]
    relationships: list[GraphRelationship]
    documents: list[GraphDocument]


class CitedGraphRelationship(BaseModel):
    citation_id: str
    relationship: GraphRelationship


@dataclass
class KnowledgeGraphPrerequisiteDispatch:
    document_id: UUID
    summary_generation_id: UUID | None = None
    extraction_generation_id: UUID | None = None
