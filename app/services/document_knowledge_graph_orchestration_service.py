from datetime import datetime
from uuid import UUID

from app.core.exceptions.exceptions import NotFoundException
from app.models import DocumentKnowledgeGraph
from app.models.enums import SummaryStatus, ExtractionStatus, DocumentStatus
from app.observability.logging import logger
from app.repositories.document_repository import DocumentRepository
from app.repositories.document_summary_repository import (
    DocumentSummaryRepository,
)
from app.repositories.document_extraction_repository import (
    DocumentExtractionRepository,
)
from app.repositories.document_knowledge_graph_repository import (
    DocumentKnowledgeGraphRepository,
)
from app.schemas.knowledge_graph import KnowledgeGraphPrerequisiteDispatch
from app.services.document_extraction_service import DocumentExtractionService
from app.services.document_summary_service import DocumentSummaryService


class DocumentKnowledgeGraphOrchestrationService:
    def __init__(
            self,
            summary_service: DocumentSummaryService,
            extraction_service: DocumentExtractionService,
            summary_repository: DocumentSummaryRepository,
            extraction_repository: DocumentExtractionRepository,
            document_knowledge_graph_repository: DocumentKnowledgeGraphRepository,
            document_repository: DocumentRepository,
    ):
        self.document_repository = document_repository
        self.summary_service = summary_service
        self.extraction_service = extraction_service
        self.summary_repository = summary_repository
        self.extraction_repository = extraction_repository
        self.document_knowledge_graph_repository = document_knowledge_graph_repository

    async def prepare_generation(
            self,
            document_id: UUID,
            user_id: UUID,
    ) -> tuple[DocumentKnowledgeGraph, KnowledgeGraphPrerequisiteDispatch]:
        summary, should_dispatch_summary = (
            await self.summary_service.request_summary(
                document_id=document_id,
                user_id=user_id,
            )
        )

        extraction, should_dispatch_extraction = (
            await self.extraction_service.request_extraction(
                document_id=document_id,
                user_id=user_id,
            )
        )

        graph = await self.document_knowledge_graph_repository.ensure_generation(
            document_id=document_id)

        dispatch = KnowledgeGraphPrerequisiteDispatch(
            document_id=document_id,
            summary_generation_id=(
                summary.generation_id if should_dispatch_summary else None
            ),
            extraction_generation_id=(
                extraction.generation_id if should_dispatch_extraction else None
            ),
        )

        return graph, dispatch

    async def set_dispatch_failed(
            self,
            document_id: UUID,
            generation_id: UUID,
            error_message: str,
    ) -> DocumentKnowledgeGraph | None:
        return await self.document_knowledge_graph_repository.set_dispatch_failed(
            document_id=document_id,
            generation_id=generation_id,
            error_message=error_message,
        )

    async def find_by_document_id(
            self,
            document_id: UUID,
            user_id: UUID,
    ) -> DocumentKnowledgeGraph | None:
        document = await self.document_repository.find_document_by_id(
            document_id=document_id,
            user_id=user_id,
        )

        if document is None:
            return None

        return await self.document_knowledge_graph_repository.find_by_document_id(
            document_id=document_id,
        )

    async def are_prerequisites_completed(
            self,
            document_id: UUID,
    ) -> bool:
        summary = await self.summary_repository.find_by_document_id(
            document_id=document_id,
        )
        extraction = await self.extraction_repository.find_by_document_id(
            document_id=document_id,
        )

        return (
                summary is not None
                and summary.status == SummaryStatus.COMPLETED
                and bool(summary.content)
                and extraction is not None
                and extraction.status == ExtractionStatus.COMPLETED
                and bool(extraction.extraction_data)
        )

    async def check_prerequisites_and_activate(
            self,
            document_id: UUID,
            generation_id: UUID,
    ) -> bool:
        if not await self.are_prerequisites_completed(document_id):
            return False

        graph = await self.document_knowledge_graph_repository.activate_waiting_generation(
            document_id=document_id,
            generation_id=generation_id,
        )

        if graph is not None:
            logger.info(
                "Knowledge graph generation activated. "
                "[document_id=%s, generation_id=%s]",
                document_id,
                generation_id,
            )
        return graph is not None

    async def fail_waiting_generation(
            self,
            document_id: UUID,
            error_message: str,
    ) -> DocumentKnowledgeGraph | None:
        return await self.document_knowledge_graph_repository.set_failed_if_waiting(
            document_id=document_id,
            error_message=error_message,
        )

    async def retry_generation(
            self,
            document_id: UUID,
            user_id: UUID,
            stale_before: datetime,
    ) -> tuple[DocumentKnowledgeGraph, KnowledgeGraphPrerequisiteDispatch]:
        document = await self.document_repository.find_document_by_id(
            document_id=document_id,
            user_id=user_id,
        )

        if document is None:
            raise NotFoundException("Document not found.")

        if document.status != DocumentStatus.READY:
            raise ValueError(
                "Document is not ready for knowledge graph generation."
            )

        graph = await self.document_knowledge_graph_repository.retry_generation(
            document_id=document_id,
            stale_before=stale_before,
        )

        if graph is None:
            raise ValueError(
                "Knowledge graph generation is not eligible for retry."
            )

        summary, should_dispatch_summary = (
            await self.summary_service.request_summary(
                document_id=document_id,
                user_id=user_id,
            )
        )

        extraction, should_dispatch_extraction = (
            await self.extraction_service.request_extraction(
                document_id=document_id,
                user_id=user_id,
            )
        )

        dispatch = KnowledgeGraphPrerequisiteDispatch(
            document_id=document_id,
            summary_generation_id=(
                summary.generation_id if should_dispatch_summary else None
            ),
            extraction_generation_id=(
                extraction.generation_id if should_dispatch_extraction else None
            ),
        )

        return graph, dispatch
