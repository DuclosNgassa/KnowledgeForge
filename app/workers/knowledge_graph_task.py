from uuid import UUID

from taskiq import Context, TaskiqDepends

from app.core.db.database import AsyncSessionLocal
from app.core.exceptions.exceptions import StaleKnowledgeGraphGenerationError
from app.factories.agent_factory import create_entity_resolution_agent, create_relationship_extraction_agent
from app.factories.neo4j_factory import create_neo4j_driver
from app.models.enums import SummaryStatus, ExtractionStatus, KnowledgeGraphStatus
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
from app.repositories.knowledge_graph_repository import (
    KnowledgeGraphRepository,
)
from app.services.document_extraction_service import DocumentExtractionService
from app.services.document_knowledge_graph_orchestration_service import DocumentKnowledgeGraphOrchestrationService
from app.services.document_summary_service import DocumentSummaryService
from app.services.entity_resolution_service import (
    EntityResolutionService,
)
from app.services.knowledge_graph_service import KnowledgeGraphService
from app.workers.broker import broker
from app.workers.retry import should_fail_prerequisite


@broker.task
async def coordinate_document_knowledge_graph(document_id_str: str):
    document_id = UUID(document_id_str)
    ready_generation_id = None

    async with AsyncSessionLocal() as db:
        summary_repository = DocumentSummaryRepository(db)
        extraction_repository = DocumentExtractionRepository(db)
        graph_repository = DocumentKnowledgeGraphRepository(db)
        document_repository = DocumentRepository(db)
        service = DocumentKnowledgeGraphOrchestrationService(
            summary_service=DocumentSummaryService(
                document_repository=document_repository,
                document_summary_repository=summary_repository,
            ),
            extraction_service=DocumentExtractionService(
                document_repository=document_repository,
                document_extraction_repository=extraction_repository,
            ),
            summary_repository=summary_repository,
            extraction_repository=extraction_repository,
            document_knowledge_graph_repository=graph_repository,
            document_repository=document_repository,
        )

        graph = await graph_repository.find_by_document_id(document_id)

        if (
                graph is None
                or graph.status != KnowledgeGraphStatus.WAITING_FOR_PREREQUISITES
        ):
            return

        activated = await service.check_prerequisites_and_activate(
            document_id=document_id,
            generation_id=graph.generation_id,
        )

        if activated:
            ready_generation_id = graph.generation_id

        await db.commit()

    if ready_generation_id is not None:
        try:
            await build_document_knowledge_graph.kiq(
                document_id_str=str(document_id),
                generation_id_str=str(ready_generation_id),
            )
        except Exception as exc:
            async with AsyncSessionLocal() as session:
                repository = DocumentKnowledgeGraphRepository(session)

                await repository.set_dispatch_failed(
                    document_id=document_id,
                    generation_id=ready_generation_id,
                    error_message=(
                        "Failed to dispatch knowledge graph worker: "
                        f"{str(exc)[:3500]}"
                    ),
                )

                await session.commit()

            raise


@broker.task
async def build_document_knowledge_graph(
        document_id_str: str,
        generation_id_str: str,
        context: Context = TaskiqDepends(),
):
    logger.info(f"Knowledge graph generation started: {document_id_str}")

    document_id = UUID(document_id_str)
    generation_id = UUID(generation_id_str)

    async with AsyncSessionLocal() as db:
        graph_repository = DocumentKnowledgeGraphRepository(db)

        graph = await graph_repository.claim_for_processing(
            document_id=document_id,
            generation_id=generation_id,
        )

        if graph is None:
            logger.info(
                "Knowledge graph generation already claimed or outdated: %s",
                document_id,
            )
            return

        await db.commit()

        try:
            summary_repository = DocumentSummaryRepository(db)
            extraction_repository = DocumentExtractionRepository(db)

            summary = await summary_repository.find_by_document_id(
                document_id
            )
            extraction = await extraction_repository.find_by_document_id(
                document_id
            )

            if (
                    summary is None
                    or summary.status != SummaryStatus.COMPLETED
                    or not summary.content
                    or extraction is None
                    or extraction.status != ExtractionStatus.COMPLETED
                    or extraction.extraction_data is None
            ):
                raise ValueError(
                    "Completed summary and extraction are required "
                    "to build the knowledge graph."
                )

            driver = create_neo4j_driver()

            try:
                await driver.verify_connectivity()

                knowledge_graph_repository = KnowledgeGraphRepository(
                    driver
                )

                entity_resolution_service = EntityResolutionService(
                    repository=knowledge_graph_repository,
                    agent=create_entity_resolution_agent(),
                )

                knowledge_graph_service = KnowledgeGraphService(
                    repository=knowledge_graph_repository,
                    entity_resolution_service=entity_resolution_service,
                    relationship_extraction_agent=(
                        create_relationship_extraction_agent()
                    ),
                )

                await knowledge_graph_service.build_document_graph(
                    document_id=str(document_id),
                    summary=summary.content,
                    extraction_data=extraction.extraction_data,
                    validate_generation=lambda: (
                        graph_repository.is_processing_generation(
                            document_id=document_id,
                            generation_id=generation_id,
                        )
                    ),
                )

            except StaleKnowledgeGraphGenerationError:
                await db.rollback()

                logger.info(
                    "Skipping outdated knowledge graph generation: %s",
                    document_id,
                )
                return

            finally:
                await driver.close()

            completed_graph = await graph_repository.set_completed(
                document_id=document_id,
                generation_id=generation_id,
            )

            await db.commit()

            if completed_graph is None:
                logger.warning(
                    "Knowledge graph generation became outdated: %s",
                    document_id,
                )
                return

            logger.info(f"Knowledge graph generation completed for document {document_id}")

        except Exception as exc:
            await db.rollback()

            if should_fail_prerequisite(exc, context):
                await graph_repository.set_failed(
                    document_id=document_id,
                    generation_id=generation_id,
                    error_message=str(exc)[:4000],
                )
            else:
                await graph_repository.set_pending(
                    document_id=document_id,
                    generation_id=generation_id,
                )

            await db.commit()

            logger.exception(
                "Knowledge graph generation failed for document %s",
                document_id,
            )
            raise
