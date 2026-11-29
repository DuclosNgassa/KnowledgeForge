import asyncio
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, UploadFile, File, Request, status, Query, HTTPException
from fastapi.params import Depends
from sqlalchemy.ext.asyncio import AsyncSession
from datetime import datetime, timedelta, timezone

from app.core.db.database import get_db
from app.core.exceptions.exceptions import NotFoundException
from app.dependencies import get_current_user_info, get_document_uploader, get_ingestion_service, get_document_service, \
    get_document_summary_service, get_document_extraction_service, get_document_comparison_orchestration_service, \
    get_document_knowledge_graph_orchestration_service
from app.ingestion.ingestion_service import IngestionService
from app.models.enums import DocumentStatus
from app.observability.logging import logger
from app.schemas.document import DocumentUrlRequest, UpdateDocumentKnowledgeBaseRequest, UpdateDocumentMetadataRequest
from app.schemas.document_comparison import CreateDocumentComparisonRequest, CreateDocumentComparisonResponse, \
    PrerequisiteDispatch, DocumentComparisonDetailResponse
from app.schemas.document_extraction import DocumentExtractionResponse
from app.schemas.document_response import DocumentResponse, DocumentListResponse, DocumentSummaryResponse
from app.schemas.knowledge_graph import CreateDocumentKnowledgeGraphResponse, DocumentKnowledgeGraphResponse
from app.services.document_comparison_orchestration_service import DocumentComparisonOrchestrationService
from app.services.document_extraction_service import DocumentExtractionService
from app.services.document_knowledge_graph_orchestration_service import DocumentKnowledgeGraphOrchestrationService
from app.services.document_service import DocumentService
from app.services.document_summary_service import DocumentSummaryService
from app.services.document_uploader import DocumentUploader, upload_and_save_document
from app.workers.document_summary_task import generate_document_summary
from app.workers.document_extraction_task import extract_document
from app.workers.document_comparison_task import coordinate_document_comparisons
from app.workers.knowledge_graph_task import coordinate_document_knowledge_graph

router = APIRouter(
    prefix="/documents",
    tags=["Documents"],
)

"""
POST /documents
Content-Type: multipart/form-data

file: my-document.pdf
knowledge_base_id: optional UUID
"""


@router.post("", response_model=DocumentResponse, status_code=201)
async def upload_document(
        ingestion_service: Annotated[IngestionService, Depends(get_ingestion_service)],
        request: Request,
        file: UploadFile = File(...),
        knowledge_base_id: UUID | None = None,
        current_user_info: dict = Depends(get_current_user_info),
):
    user_id = current_user_info["user_id"]

    request_id = request.state.request_id

    document_id, extension, file_path, filename = await upload_and_save_document(
        file,
        request_id,
    )

    document = await ingestion_service.ingest(
        document_id=document_id,
        extension=extension,
        file_path=file_path,
        filename=filename,
        user_id=user_id,
        knowledge_base_id=knowledge_base_id,
    )

    return DocumentResponse.model_validate(document)


@router.get("", response_model=DocumentListResponse, status_code=200)
async def get_documents(
        page: int = Query(1, ge=1),
        page_size: int = Query(20, ge=1, le=100),
        status: DocumentStatus | None = None,
        document_type: str | None = None,
        sort_order: Literal["asc", "desc"] = "desc",
        current_user_info: dict = Depends(get_current_user_info),
        document_service: DocumentService = Depends(get_document_service),
):
    user_id = current_user_info["user_id"]
    return await document_service.find_all(
        user_id=user_id,
        page=page,
        page_size=page_size,
        status=status,
        document_type=document_type,
        sort_order=sort_order,
    )


@router.get(
    "/knowledge-bases/{knowledge_base_id}",
    response_model=DocumentListResponse,
    status_code=status.HTTP_200_OK,
)
async def find_all_by_knowledge_base_id(
        knowledge_base_id: UUID,
        page: int = Query(1, ge=1),
        page_size: int = Query(20, ge=1, le=100),
        status: DocumentStatus | None = None,
        document_type: str | None = None,
        sort_order: Literal["asc", "desc"] = "desc",
        current_user_info: dict = Depends(get_current_user_info),
        document_service: DocumentService = Depends(get_document_service),
) -> DocumentListResponse:
    user_id = current_user_info["user_id"]
    return await document_service.get_documents_by_knowledge_base(
        knowledge_base_id=knowledge_base_id,
        user_id=user_id,
        page=page,
        page_size=page_size,
        status=status,
        document_type=document_type,
        sort_order=sort_order,
    )


@router.patch(
    "/{document_id}/knowledge-base",
    response_model=DocumentResponse,
    status_code=201
)
async def update_document_knowledge_base(
        document_id: UUID,
        request: UpdateDocumentKnowledgeBaseRequest,
        current_user_info: dict = Depends(get_current_user_info),
        document_service: DocumentService = Depends(get_document_service),
):
    return await document_service.update_knowledge_base(
        document_id=document_id,
        user_id=current_user_info["user_id"],
        knowledge_base_id=request.knowledge_base_id
    )


@router.patch(
    "/{document_id}/metadata",
    response_model=DocumentResponse,
    status_code=201
)
async def update_document_metadata(
        document_id: UUID,
        request: UpdateDocumentMetadataRequest,
        current_user_info: dict = Depends(get_current_user_info),
        document_service: DocumentService = Depends(get_document_service),
):
    return await document_service.update_metadata(
        document_id=document_id,
        user_id=current_user_info["user_id"],
        request=request,
    )


"""
POST /documents/url
Content-Type: application/json

{
    "url": "https://example.com/article",
    "knowledge_base_id": "..."
}
"""


@router.post("/url")
async def upload_from_url(
        request: DocumentUrlRequest,
        document_uploader: Annotated[DocumentUploader, Depends(get_document_uploader)],
        current_user_info: dict = Depends(get_current_user_info),
):
    user_id = current_user_info["user_id"]
    return await document_uploader.upload_from_url(
        url=str(request.url),
        user_id=user_id,
        knowledge_base_id=request.knowledge_base_id
    )


@router.post("/{document_id}/summary")
async def request_document_summary(
        document_id: UUID,
        regenerate: bool = False,
        db: AsyncSession = Depends(get_db),
        current_user_info: dict = Depends(get_current_user_info),
        document_summary_service: DocumentSummaryService = Depends(
            get_document_summary_service
        ),
):
    summary, should_schedule = await document_summary_service.request_summary(
        document_id=document_id,
        user_id=current_user_info["user_id"],
        regenerate=regenerate,
    )

    if should_schedule:
        await db.commit()

        try:
            await generate_document_summary.kiq(
                document_id_str=str(document_id),
                generation_id_str=str(summary.generation_id),
            )

        except Exception as exc:
            logger.exception(
                "Failed to dispatch document summary task. "
                "[document_id=%s, generation_id=%s]",
                document_id,
                summary.generation_id,
            )

            await document_summary_service.set_dispatch_failed(
                document_id=document_id,
                generation_id=summary.generation_id,
                error_message=f"Task dispatch failed: {str(exc)[:3900]}",
            )

            await db.commit()

            raise

    return summary


@router.get("/{document_id}/summary",
            response_model=DocumentSummaryResponse,
            status_code=status.HTTP_200_OK)
async def get_document_summary(
        document_id: UUID,
        current_user_info: dict = Depends(get_current_user_info),
        document_summary_service: DocumentSummaryService = Depends(get_document_summary_service),
) -> DocumentSummaryResponse:
    document_summary = await document_summary_service.get_summary(
        document_id=document_id,
        user_id=current_user_info["user_id"],
    )

    return DocumentSummaryResponse.model_validate(document_summary)


@router.post(
    "/{document_id}/extraction",
    response_model=DocumentExtractionResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def request_document_extraction(
        document_id: UUID,
        regenerate: bool = Query(default=False),
        db: AsyncSession = Depends(get_db),
        current_user: dict = Depends(get_current_user_info),
        document_extraction_service: DocumentExtractionService = Depends(get_document_extraction_service),
):
    extraction, should_dispatch = await document_extraction_service.request_extraction(
        document_id=document_id,
        user_id=current_user["user_id"],
        regenerate=regenerate,
    )

    if should_dispatch:
        # Commit before dispatching so the worker can see the record.
        await db.commit()

        try:
            await extract_document.kiq(
                str(document_id),
                str(extraction.generation_id),
            )

        except Exception as exc:
            logger.exception(
                "Failed to enqueue document extraction | "
                "document_id=%s | generation_id=%s",
                document_id,
                extraction.generation_id,
            )

            await document_extraction_service.set_dispatch_failed(
                document_id=document_id,
                generation_id=extraction.generation_id,
                error_message=f"Failed to enqueue extraction task generation_id={extraction.generation_id}."
            )
            await db.commit()

            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Extraction could not be scheduled. Please try again.",
            ) from exc

        logger.info(
            "Document extraction enqueued | document_id=%s | generation_id=%s",
            document_id,
            extraction.generation_id,
        )

    return extraction


@router.get(
    "/{document_id}/extraction",
    response_model=DocumentExtractionResponse,
)
async def get_document_extraction(
        document_id: UUID,
        service: DocumentExtractionService = Depends(get_document_extraction_service),
        current_user: dict = Depends(get_current_user_info),
):
    extraction = await service.get_extraction(
        document_id=document_id,
        user_id=current_user["user_id"],
    )

    return extraction


@router.post(
    "/document-comparisons",
    response_model=CreateDocumentComparisonResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def create_document_comparison(
        request: CreateDocumentComparisonRequest,
        db: AsyncSession = Depends(get_db),
        current_user: dict = Depends(get_current_user_info),
        service: DocumentComparisonOrchestrationService = Depends(
            get_document_comparison_orchestration_service
        ),
):
    comparison, prerequisite_dispatches = await service.create_comparison(
        request=request,
        user_id=current_user["user_id"],
    )

    # Persist comparison and prerequisite generation records first.
    await db.commit()

    prerequisites_dispatched = await dispatch_comparison_prerequisites(
        dispatches=prerequisite_dispatches,
        comparison_id=comparison.id,
        generation_id=comparison.generation_id,
        service=service,
        db=db,
    )

    if prerequisites_dispatched:
        try:
            # Also handles the case where no prerequisites needed dispatching.
            await coordinate_document_comparisons.kiq(
                document_id_str=str(request.document_ids[0]),
            )

        except Exception as exc:
            error_message = (
                "Failed to enqueue comparison coordinator | "
                f"comparison_id={comparison.id}."
            )

            logger.exception(error_message)

            await service.set_dispatch_failed(
                comparison_id=comparison.id,
                generation_id=comparison.generation_id,
                error_message=str(exc)[:4000],
            )
            await db.commit()

            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Could not schedule document comparison.",
            ) from exc

    actual_comparison = await service.comparison_repository.find_by_id(
        comparison_id=comparison.id,
        user_id=current_user["user_id"],
    )

    response = CreateDocumentComparisonResponse(
        id=actual_comparison.id,
        title=actual_comparison.title,
        status=actual_comparison.status,
        document_ids=[
            item.document_id
            for item in actual_comparison.items
        ],
        criteria=actual_comparison.criteria,
        created_at=actual_comparison.created_at,
    )

    return response


@router.get(
    "/document-comparisons/{comparison_id}",
    response_model=DocumentComparisonDetailResponse,
    status_code=status.HTTP_200_OK,
)
async def get_document_comparison(
        comparison_id: UUID,
        current_user: dict = Depends(get_current_user_info),
        service: DocumentComparisonOrchestrationService = Depends(
            get_document_comparison_orchestration_service
        ),
) -> DocumentComparisonDetailResponse:
    comparison = await service.get_comparison(
        comparison_id=comparison_id,
        user_id=current_user["user_id"],
    )

    if comparison is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document comparison not found.",
        )

    return DocumentComparisonDetailResponse(
        id=comparison.id,
        title=comparison.title,
        status=comparison.status,
        document_ids=[
            item.document_id for item in comparison.items
        ],
        criteria=comparison.criteria,
        overview=comparison.overview,
        criterion_results=(
            comparison.result.get("criterion_results", [])
            if comparison.result
            else None
        ),
        conclusion=comparison.conclusion,
        error_message=comparison.error_message,
        created_at=comparison.created_at,
        updated_at=comparison.updated_at,
    )


async def dispatch_comparison_prerequisites(
        dispatches: list[PrerequisiteDispatch],
        comparison_id: UUID,
        generation_id: UUID,
        service: DocumentComparisonOrchestrationService,
        db: AsyncSession,
) -> bool:
    dispatch_errors = []

    for dispatch in dispatches:
        if dispatch.summary_generation_id:
            try:
                await generate_document_summary.kiq(
                    str(dispatch.document_id),
                    str(dispatch.summary_generation_id),
                )
            except Exception as exc:
                error_message = (
                    f"Failed to enqueue document summary | "
                    f"document_id={dispatch.document_id}: {str(exc)}"
                )
                dispatch_errors.append(error_message)
                logger.exception(error_message)

                await service.summary_service.set_dispatch_failed(
                    document_id=dispatch.document_id,
                    generation_id=dispatch.summary_generation_id,
                    error_message=str(exc)[:4000],
                )

        if dispatch.extraction_generation_id:
            try:
                await extract_document.kiq(
                    str(dispatch.document_id),
                    str(dispatch.extraction_generation_id),
                )
            except Exception as exc:
                error_message = (
                    f"Failed to enqueue document extraction | "
                    f"document_id={dispatch.document_id}: {str(exc)}"
                )
                dispatch_errors.append(error_message)
                logger.exception(error_message)

                await service.extraction_service.set_dispatch_failed(
                    document_id=dispatch.document_id,
                    generation_id=dispatch.extraction_generation_id,
                    error_message=str(exc)[:4000],
                )

    if dispatch_errors:
        await service.set_dispatch_failed(
            comparison_id=comparison_id,
            generation_id=generation_id,
            error_message="\n".join(dispatch_errors)[:4000],
        )

        await db.commit()
        return False

    return True


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(
        document_id: UUID,
        current_user_info: dict = Depends(get_current_user_info),
        document_service: DocumentService = Depends(get_document_service),
):
    await document_service.delete_document(
        document_id=document_id,
        user_id=current_user_info["user_id"],
    )


##### Graph
@router.post(
    "/{document_id}/knowledge-graph",
    response_model=CreateDocumentKnowledgeGraphResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def create_document_knowledge_graph(
        document_id: UUID,
        db: AsyncSession = Depends(get_db),
        current_user: dict = Depends(get_current_user_info),
        service: DocumentKnowledgeGraphOrchestrationService = Depends(
            get_document_knowledge_graph_orchestration_service
        ),
):
    try:
        graph, dispatch = await service.prepare_generation(
            document_id=document_id,
            user_id=current_user["user_id"],
        )
    except (ValueError, NotFoundException) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    await db.commit()

    try:
        if dispatch.summary_generation_id is not None:
            await generate_document_summary.kiq(
                str(document_id),
                str(dispatch.summary_generation_id),
            )

        if dispatch.extraction_generation_id is not None:
            await extract_document.kiq(
                str(document_id),
                str(dispatch.extraction_generation_id),
            )

        await coordinate_document_knowledge_graph.kiq(
            document_id_str=str(document_id),
        )

    except Exception as exc:
        logger.error(
            "Knowledge graph generation dispatch failed",
            extra={
                "event": "knowledgeforge.knowledge_graph.dispatch_failed",
                "document_id": str(document_id),
                "generation_id": str(graph.generation_id),
                "coordinator": "knowledge_graph_creation",
                "exception_type": type(exc).__name__,
                "error": str(exc),
            },
            exc_info=True,
        )

        await service.set_dispatch_failed(
            document_id=document_id,
            generation_id=graph.generation_id,
            error_message=str(exc),
        )
        await db.commit()

        raise HTTPException(
            status_code=503,
            detail="Failed to dispatch knowledge graph generation.",
        ) from exc

    return CreateDocumentKnowledgeGraphResponse(
        id=graph.id,
        document_id=graph.document_id,
        generation_id=graph.generation_id,
        status=graph.status,
        created_at=graph.created_at,
        error_message=graph.error_message,
        started_at=graph.started_at,
        completed_at=graph.completed_at,
    )


KNOWLEDGE_GRAPH_STALE_AFTER = timedelta(minutes=15)


@router.post(
    "/{document_id}/knowledge-graph/retry",
    response_model=CreateDocumentKnowledgeGraphResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def retry_document_knowledge_graph(
        document_id: UUID,
        db: AsyncSession = Depends(get_db),
        current_user: dict = Depends(get_current_user_info),
        service: DocumentKnowledgeGraphOrchestrationService = Depends(
            get_document_knowledge_graph_orchestration_service
        ),
):
    stale_before = datetime.now(timezone.utc) - KNOWLEDGE_GRAPH_STALE_AFTER

    try:
        graph, dispatch = await service.retry_generation(
            document_id=document_id,
            user_id=current_user["user_id"],
            stale_before=stale_before,
        )
    except (ValueError, NotFoundException) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    await db.commit()

    dispatch_calls = []

    if dispatch.summary_generation_id is not None:
        dispatch_calls.append(
            (
                "document_summary",
                generate_document_summary.kiq(
                    str(document_id),
                    str(dispatch.summary_generation_id),
                ),
            )
        )

    if dispatch.extraction_generation_id is not None:
        dispatch_calls.append(
            (
                "document_extraction",
                extract_document.kiq(
                    str(document_id),
                    str(dispatch.extraction_generation_id),
                ),
            )
        )

    results = await asyncio.gather(
        *(call for _, call in dispatch_calls),
        return_exceptions=True,
    )

    dispatch_errors = []

    for (coordinator_name, _), result in zip(dispatch_calls, results):
        if isinstance(result, Exception):
            dispatch_errors.append(result)

            logger.error(
                "Knowledge graph prerequisite dispatch failed",
                extra={
                    "event": "knowledgeforge.knowledge_graph.retry_dispatch_failed",
                    "document_id": str(document_id),
                    "generation_id": str(graph.generation_id),
                    "coordinator": coordinator_name,
                    "exception_type": type(result).__name__,
                    "error": str(result),
                },
                exc_info=(
                    type(result),
                    result,
                    result.__traceback__,
                ),
            )

    if not dispatch_errors:
        try:
            await coordinate_document_knowledge_graph.kiq(
                document_id_str=str(document_id),
            )
        except Exception as exc:
            dispatch_errors.append(exc)

            logger.error(
                "Knowledge graph coordinator dispatch failed",
                extra={
                    "event": "knowledgeforge.knowledge_graph.retry_dispatch_failed",
                    "document_id": str(document_id),
                    "generation_id": str(graph.generation_id),
                    "coordinator": "knowledge_graph",
                    "exception_type": type(exc).__name__,
                    "error": str(exc),
                },
                exc_info=True,
            )

    if dispatch_errors:
        await service.set_dispatch_failed(
            document_id=document_id,
            generation_id=graph.generation_id,
            error_message="; ".join(str(error) for error in dispatch_errors),
        )
        await db.commit()

        raise HTTPException(
            status_code=503,
            detail="Failed to dispatch knowledge graph retry.",
        )

    return CreateDocumentKnowledgeGraphResponse(
        id=graph.id,
        document_id=graph.document_id,
        generation_id=graph.generation_id,
        status=graph.status,
        created_at=graph.created_at,
        error_message=graph.error_message,
        started_at=graph.started_at,
        completed_at=graph.completed_at,
    )


@router.get(
    "/{document_id}/knowledge-graph",
    response_model=DocumentKnowledgeGraphResponse,
)
async def get_document_knowledge_graph(
        document_id: UUID,
        current_user: dict = Depends(get_current_user_info),
        service: DocumentKnowledgeGraphOrchestrationService = Depends(
            get_document_knowledge_graph_orchestration_service
        ),
):
    graph = (
        await service.find_by_document_id(
            document_id=document_id,
            user_id=current_user["user_id"]
        )
    )

    if graph is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Knowledge graph has not been generated for this document.",
        )

    return DocumentKnowledgeGraphResponse(
        id=graph.id,
        document_id=graph.document_id,
        generation_id=graph.generation_id,
        status=graph.status,
        created_at=graph.created_at,
        error_message=graph.error_message,
        started_at=graph.started_at,
        completed_at=graph.completed_at,
    )
