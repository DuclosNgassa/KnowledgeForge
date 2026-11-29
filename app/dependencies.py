import uuid
from typing import Annotated

from fastapi import Depends, Request
from neo4j import AsyncDriver
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.settings import settings
from app.ingestion.chunker.document_chunker import DocumentChunkService
from app.auth.dependencies import AccessTokenBearer
from app.core.db.database import get_db
from app.ingestion.embeddings.embedding_provider import EmbeddingProvider
from app.ingestion.embeddings.embedding_provider_type import EmbeddingProviderType
from app.ingestion.embeddings.google_provider import GoogleEmbeddingProvider
from app.ingestion.embeddings.openai_provider import OpenAIEmbeddingProvider
from app.ingestion.ingestion_service import IngestionService
from app.ingestion.loaders.loader import DocumentLoader
from app.repositories.chat_message_repository import ChatMessageRepository
from app.repositories.chat_session_repository import ChatSessionRepository
from app.repositories.document_chunk_repository import DocumentChunkRepository
from app.repositories.document_extraction_repository import DocumentExtractionRepository
from app.repositories.document_knowledge_graph_repository import DocumentKnowledgeGraphRepository
from app.repositories.document_repository import DocumentRepository
from app.repositories.document_summary_repository import DocumentSummaryRepository
from app.repositories.knowledge_base_repository import KnowledgeBaseRepository
from app.repositories.knowledge_graph_repository import KnowledgeGraphRepository
from app.repositories.user_repository import UserRepository
from app.services.agent_service import AgentService
from app.services.chat_message_service import ChatMessageService
from app.services.chat_session_service import ChatSessionService
from app.services.document_comparison_orchestration_service import DocumentComparisonOrchestrationService
from app.services.document_extraction_service import DocumentExtractionService
from app.services.document_knowledge_graph_orchestration_service import DocumentKnowledgeGraphOrchestrationService
from app.services.document_service import DocumentService
from app.services.document_summary_service import DocumentSummaryService
from app.services.document_uploader import DocumentUploader
from app.ingestion.embeddings.embedding_service import EmbeddingService
from app.services.knowledge_base_service import KnowledgeBaseService
from app.services.knowledge_graph_retrieval_service import KnowledgeGraphRetrievalService
from app.services.search_service import SearchService
from app.services.user_service import UserService

from app.services.citation_service import CitationService
from app.services.citation_grounding_service import CitationGroundingService
from app.llm.model_factory import create_chat_model


def get_user_service(
        db: Annotated[AsyncSession, Depends(get_db)]
) -> UserService:
    repository = UserRepository(db)
    return UserService(repository)


def get_knowledge_base_service(
        db: Annotated[AsyncSession, Depends(get_db)],
) -> KnowledgeBaseService:
    repository = KnowledgeBaseRepository(db)

    return KnowledgeBaseService(repository)


def get_document_uploader(
) -> DocumentUploader:
    document_loader = DocumentLoader()
    return DocumentUploader(
        document_loader=document_loader,
    )


def get_neo4j_driver(request: Request) -> AsyncDriver:
    return request.app.state.neo4j_driver


def get_document_service(
        db: Annotated[AsyncSession, Depends(get_db)],
) -> DocumentService:
    document_repository = DocumentRepository(db)
    knowledge_base_repository = KnowledgeBaseRepository(db)
    return DocumentService(document_repository, knowledge_base_repository)


def get_document_summary_service(
        db: Annotated[AsyncSession, Depends(get_db)],
) -> DocumentSummaryService:
    document_repo = DocumentRepository(db)
    document_summary_repo = DocumentSummaryRepository(db)

    return DocumentSummaryService(
        document_repository=document_repo,
        document_summary_repository=document_summary_repo,
    )


def get_ingestion_service(
        db: Annotated[AsyncSession, Depends(get_db)],
) -> IngestionService:
    document_repository = DocumentRepository(db)
    knowledge_base_repository = KnowledgeBaseRepository(db)
    document_service = DocumentService(document_repository, knowledge_base_repository)
    document_chunk_repository = DocumentChunkRepository(db)
    document_chunk_service = DocumentChunkService(document_chunk_repository)
    document_loader = DocumentLoader()
    return IngestionService(
        loader=document_loader,
        chunker=document_chunk_service,
        document_service=document_service,
        session=db
    )


def get_current_user_info(
        user_details: dict = Depends(AccessTokenBearer()),
) -> dict:
    return {
        "email": user_details["user"]["email"],
        "user_id": uuid.UUID(user_details["user"]["user_id"]),
    }


def get_openai_embedding_provider(model: str = settings.openai_embedding_model) -> EmbeddingProvider:
    return OpenAIEmbeddingProvider(
        model=model,
    )


def get_google_embedding_provider(model: str = settings.google_embedding_model) -> EmbeddingProvider:
    return GoogleEmbeddingProvider(
        model=model,
    )


def get_embedding_provider(provider: EmbeddingProviderType) -> EmbeddingProvider:
    if provider == EmbeddingProviderType.GEMINI:
        return get_google_embedding_provider()
    elif provider == EmbeddingProviderType.OPENAI:
        return get_openai_embedding_provider()
    raise ValueError(f"Unknown embedding provider {provider}")


def get_embedding_service(
        session: Annotated[AsyncSession, Depends(get_db)],
) -> EmbeddingService:
    repository = DocumentChunkRepository(session)
    embedding_provider = get_google_embedding_provider()
    return EmbeddingService(
        session=session,
        repository=repository,
        embedding_provider=embedding_provider,
    )


def get_agent_service(
        request: Request,
        session: Annotated[AsyncSession, Depends(get_db)],
        neo4j_driver: AsyncDriver = Depends(get_neo4j_driver),
        current_user_info: dict = Depends(get_current_user_info),

) -> AgentService:
    request_id = request.state.request_id

    streaming_model = create_chat_model(streaming=True)

    # embedding_provider = get_google_embedding_provider()
    embedding_provider = get_openai_embedding_provider()

    search_service = SearchService(
        document_chunk_repository=DocumentChunkRepository(session),
        embedding_provider=embedding_provider,
    )

    document_repository = DocumentRepository(session)
    knowledge_base_repository = KnowledgeBaseRepository(session)
    document_service = DocumentService(
        document_repository=document_repository,
        knowledge_base_repository=knowledge_base_repository,
    )

    chat_message_service = get_chat_message_service(session)

    citation_service = CitationService()
    citation_grounding_service = CitationGroundingService(citation_service)

    knowledge_graph_service = KnowledgeGraphRetrievalService(
        document_repository=document_repository,
        knowledge_graph_repository=KnowledgeGraphRepository(neo4j_driver),
    )

    return AgentService(
        search_service=search_service,
        document_service=document_service,
        knowledge_graph_service=knowledge_graph_service,
        user_id=current_user_info["user_id"],
        request_id=request_id,
        chat_message_service=chat_message_service,
        streaming_model=streaming_model,
        citation_service=citation_service,
        citation_grounding_service=citation_grounding_service,
    )


def get_chat_session_service(
        db: AsyncSession = Depends(get_db),
) -> ChatSessionService:
    chat_session_repository = ChatSessionRepository(db)
    knowledge_base_repository = KnowledgeBaseRepository(db)
    return ChatSessionService(chat_session_repository, knowledge_base_repository)


def get_chat_message_service(
        session: AsyncSession = Depends(get_db),
) -> ChatMessageService:
    repository = ChatMessageRepository(session)
    return ChatMessageService(repository)


def get_document_extraction_service(
        session: AsyncSession = Depends(get_db),
) -> DocumentExtractionService:
    return DocumentExtractionService(
        document_repository=DocumentRepository(session),
        document_extraction_repository=DocumentExtractionRepository(session),
    )


def get_document_comparison_orchestration_service(
        db: AsyncSession = Depends(get_db),
        summary_service: DocumentSummaryService = Depends(
            get_document_summary_service
        ),
        extraction_service: DocumentExtractionService = Depends(
            get_document_extraction_service
        ),
) -> DocumentComparisonOrchestrationService:
    return DocumentComparisonOrchestrationService(
        db=db,
        summary_service=summary_service,
        extraction_service=extraction_service,
    )


def get_document_knowledge_graph_orchestration_service(
        db: AsyncSession = Depends(get_db),
) -> DocumentKnowledgeGraphOrchestrationService:
    document_repo = DocumentRepository(db)

    document_extraction_repo = DocumentExtractionRepository(db)
    extraction_service = DocumentExtractionService(
        document_repository=document_repo,
        document_extraction_repository=document_extraction_repo,
    )

    document_summary_repo = DocumentSummaryRepository(db)
    summary_service = DocumentSummaryService(
        document_repository=document_repo,
        document_summary_repository=document_summary_repo,
    )

    return DocumentKnowledgeGraphOrchestrationService(
        summary_repository=DocumentSummaryRepository(db),
        summary_service=summary_service,
        extraction_repository=document_extraction_repo,
        extraction_service=extraction_service,
        document_knowledge_graph_repository=DocumentKnowledgeGraphRepository(db),
        document_repository=DocumentRepository(db),
    )


def get_knowledge_graph_retrieval_service(
        db: AsyncSession = Depends(get_db),
        driver: AsyncDriver = Depends(get_neo4j_driver),
) -> KnowledgeGraphRetrievalService:
    document_repository = DocumentRepository(db)
    knowledge_graph_repository = KnowledgeGraphRepository(driver)

    return KnowledgeGraphRetrievalService(
        document_repository=document_repository,
        knowledge_graph_repository=knowledge_graph_repository,
    )
