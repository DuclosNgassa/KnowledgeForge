from app.agents.document_comparison_agent import DocumentComparisonAgent
from app.agents.document_summarization_agent import (
    DocumentSummarizationAgent,
)
from app.agents.entity_resolution_agent import EntityResolutionAgent
from app.agents.relationship_extraction_agent import RelationshipExtractionAgent
from app.core.settings import settings
from langchain.chat_models import init_chat_model
from app.agents.document_extraction_agent import DocumentExtractionAgent


def create_document_extraction_agent() -> DocumentExtractionAgent:
    model = init_chat_model(
        settings.openai_chat_model,
        temperature=0,
        max_retries=5,
    )

    return DocumentExtractionAgent(
        model=model,
        max_concurrent_requests=1,
    )


def create_document_summarization_agent() -> DocumentSummarizationAgent:
    model = init_chat_model(
        settings.openai_chat_model,
        temperature=0,
        max_retries=5,
    )

    return DocumentSummarizationAgent(model=model)


def create_document_comparison_agent() -> DocumentComparisonAgent:
    model = init_chat_model(
        settings.openai_chat_model,
        temperature=0,
    )

    return DocumentComparisonAgent(model=model)


def create_entity_resolution_agent() -> EntityResolutionAgent:
    model = init_chat_model(
        settings.openai_chat_model,
        temperature=0,
        max_retries=5,
    )

    return EntityResolutionAgent(model=model)


def create_relationship_extraction_agent() -> RelationshipExtractionAgent:
    model = init_chat_model(
        settings.openai_chat_model,
        temperature=0,
        max_retries=5,
    )

    return RelationshipExtractionAgent(model=model)
