from datetime import datetime
from uuid import UUID, uuid4

from sqlalchemy import func, update, select, exists, and_, or_
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.document_knowledge_graph import DocumentKnowledgeGraph
from app.models.enums import KnowledgeGraphStatus


class DocumentKnowledgeGraphRepository:
    def __init__(self, db: AsyncSession):
        self.db = db

    async def create_or_reset(
            self,
            document_id: UUID,
    ) -> DocumentKnowledgeGraph:
        generation_id = uuid4()

        stmt = (
            pg_insert(DocumentKnowledgeGraph)
            .values(
                document_id=document_id,
                status=KnowledgeGraphStatus.PENDING,
                generation_id=generation_id,
            )
            .on_conflict_do_update(
                index_elements=["document_id"],
                set_={
                    "status": KnowledgeGraphStatus.PENDING,
                    "generation_id": generation_id,
                    "error_message": None,
                    "started_at": None,
                    "completed_at": None,
                    "updated_at": func.now(),
                },
            )
            .returning(DocumentKnowledgeGraph)
        )

        result = await self.db.execute(stmt)
        return result.scalar_one()

    async def ensure_generation(
            self,
            document_id: UUID,
    ) -> DocumentKnowledgeGraph:
        initial_status = KnowledgeGraphStatus.WAITING_FOR_PREREQUISITES

        insert_stmt = (
            pg_insert(DocumentKnowledgeGraph)
            .values(
                document_id=document_id,
                status=initial_status,
                generation_id=uuid4(),
            )
            .on_conflict_do_nothing(
                index_elements=["document_id"],
            )
        )

        await self.db.execute(insert_stmt)

        select_stmt = (
            select(DocumentKnowledgeGraph)
            .where(DocumentKnowledgeGraph.document_id == document_id)
            .with_for_update()
        )

        graph = (await self.db.execute(select_stmt)).scalar_one()

        if graph.status in {
            KnowledgeGraphStatus.PENDING,
            KnowledgeGraphStatus.PROCESSING,
            KnowledgeGraphStatus.COMPLETED,
        }:
            return graph

        if graph.status == KnowledgeGraphStatus.WAITING_FOR_PREREQUISITES:
            return graph

        # FAILED: start a new generation.
        graph.status = initial_status
        graph.generation_id = uuid4()
        graph.error_message = None
        graph.started_at = None
        graph.completed_at = None

        await self.db.flush()

        return graph

    async def set_processing(
            self,
            document_id: UUID,
            generation_id: UUID,
    ) -> DocumentKnowledgeGraph | None:
        stmt = (
            update(DocumentKnowledgeGraph)
            .where(
                DocumentKnowledgeGraph.document_id == document_id,
                DocumentKnowledgeGraph.generation_id == generation_id,
            )
            .values(
                status=KnowledgeGraphStatus.PROCESSING,
                started_at=func.now(),
                completed_at=None,
                error_message=None,
                updated_at=func.now(),
            )
            .returning(DocumentKnowledgeGraph)
        )

        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def set_completed(
            self,
            document_id: UUID,
            generation_id: UUID,
    ) -> DocumentKnowledgeGraph | None:
        stmt = (
            update(DocumentKnowledgeGraph)
            .where(
                DocumentKnowledgeGraph.document_id == document_id,
                DocumentKnowledgeGraph.generation_id == generation_id,
                DocumentKnowledgeGraph.status == KnowledgeGraphStatus.PROCESSING,
            )
            .values(
                status=KnowledgeGraphStatus.COMPLETED,
                completed_at=func.now(),
                error_message=None,
                updated_at=func.now(),
            )
            .returning(DocumentKnowledgeGraph)
        )

        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def set_failed(
            self,
            document_id: UUID,
            generation_id: UUID,
            error_message: str,
    ) -> DocumentKnowledgeGraph | None:
        stmt = (
            update(DocumentKnowledgeGraph)
            .where(
                DocumentKnowledgeGraph.document_id == document_id,
                DocumentKnowledgeGraph.generation_id == generation_id,
            )
            .values(
                status=KnowledgeGraphStatus.FAILED,
                error_message=error_message,
                completed_at=None,
                updated_at=func.now(),
            )
            .returning(DocumentKnowledgeGraph)
        )

        result = await self.db.execute(stmt)

        return result.scalar_one_or_none()

    async def claim_for_processing(
            self,
            document_id: UUID,
            generation_id: UUID,
    ) -> DocumentKnowledgeGraph | None:
        stmt = (
            update(DocumentKnowledgeGraph)
            .where(
                DocumentKnowledgeGraph.document_id == document_id,
                DocumentKnowledgeGraph.generation_id == generation_id,
                DocumentKnowledgeGraph.status == KnowledgeGraphStatus.PENDING,
            )
            .values(
                status=KnowledgeGraphStatus.PROCESSING,
                started_at=func.now(),
                completed_at=None,
                error_message=None,
                updated_at=func.now(),
            )
            .returning(DocumentKnowledgeGraph)
        )

        result = await self.db.execute(stmt)

        return result.scalar_one_or_none()

    async def set_dispatch_failed(
            self,
            document_id: UUID,
            generation_id: UUID,
            error_message: str,
    ) -> DocumentKnowledgeGraph | None:
        stmt = (
            update(DocumentKnowledgeGraph)
            .where(
                DocumentKnowledgeGraph.document_id == document_id,
                DocumentKnowledgeGraph.generation_id == generation_id,
                DocumentKnowledgeGraph.status.in_([
                    KnowledgeGraphStatus.WAITING_FOR_PREREQUISITES,
                    KnowledgeGraphStatus.PENDING,
                ])
            )
            .values(
                status=KnowledgeGraphStatus.FAILED,
                error_message=error_message,
                updated_at=func.now(),
                completed_at=func.now(),
            )
            .returning(DocumentKnowledgeGraph)
        )

        result = await self.db.execute(stmt)

        return result.scalar_one_or_none()

    async def find_by_document_id(
            self,
            document_id: UUID,
    ) -> DocumentKnowledgeGraph | None:
        stmt = select(DocumentKnowledgeGraph).where(
            DocumentKnowledgeGraph.document_id == document_id
        )

        result = await self.db.execute(stmt)

        return result.scalar_one_or_none()

    async def set_pending(
            self,
            document_id: UUID,
            generation_id: UUID,
    ) -> DocumentKnowledgeGraph | None:
        stmt = (
            update(DocumentKnowledgeGraph)
            .where(
                DocumentKnowledgeGraph.document_id == document_id,
                DocumentKnowledgeGraph.generation_id == generation_id,
                DocumentKnowledgeGraph.status == KnowledgeGraphStatus.PROCESSING,
            )
            .values(
                status=KnowledgeGraphStatus.PENDING,
                started_at=None,
                completed_at=None,
                error_message=None,
                updated_at=func.now(),
            )
            .returning(DocumentKnowledgeGraph)
        )

        result = await self.db.execute(stmt)

        return result.scalar_one_or_none()

    async def is_processing_generation(
            self,
            document_id: UUID,
            generation_id: UUID,
    ) -> bool:
        stmt = select(
            exists().where(
                DocumentKnowledgeGraph.document_id == document_id,
                DocumentKnowledgeGraph.generation_id == generation_id,
                DocumentKnowledgeGraph.status == KnowledgeGraphStatus.PROCESSING,
            )
        )

        result = await self.db.execute(stmt)

        return result.scalar_one()

    async def activate_waiting_generation(
            self,
            document_id: UUID,
            generation_id: UUID,
    ) -> DocumentKnowledgeGraph | None:
        stmt = (
            update(DocumentKnowledgeGraph)
            .where(
                DocumentKnowledgeGraph.document_id == document_id,
                DocumentKnowledgeGraph.generation_id == generation_id,
                DocumentKnowledgeGraph.status
                == KnowledgeGraphStatus.WAITING_FOR_PREREQUISITES,
            )
            .values(
                status=KnowledgeGraphStatus.PENDING,
                error_message=None,
                updated_at=func.now(),
            )
            .returning(DocumentKnowledgeGraph)
        )

        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def set_failed_if_waiting(
            self,
            document_id: UUID,
            error_message: str,
    ) -> DocumentKnowledgeGraph | None:
        stmt = (
            update(DocumentKnowledgeGraph)
            .where(
                DocumentKnowledgeGraph.document_id == document_id,
                DocumentKnowledgeGraph.status
                == KnowledgeGraphStatus.WAITING_FOR_PREREQUISITES,
            )
            .values(
                status=KnowledgeGraphStatus.FAILED,
                error_message=error_message,
                completed_at=func.now(),
                updated_at=func.now(),
            )
            .returning(DocumentKnowledgeGraph)
        )

        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def retry_generation(
            self,
            document_id: UUID,
            stale_before: datetime,
    ) -> DocumentKnowledgeGraph | None:
        new_generation_id = uuid4()

        stmt = (
            update(DocumentKnowledgeGraph)
            .where(
                DocumentKnowledgeGraph.document_id == document_id,
                or_(
                    DocumentKnowledgeGraph.status == KnowledgeGraphStatus.FAILED,
                    and_(
                        DocumentKnowledgeGraph.status == KnowledgeGraphStatus.PENDING,
                        DocumentKnowledgeGraph.updated_at < stale_before,
                    ),
                ),
            )
            .values(
                status=KnowledgeGraphStatus.WAITING_FOR_PREREQUISITES,
                generation_id=new_generation_id,
                error_message=None,
                started_at=None,
                completed_at=None,
                updated_at=func.now(),
            )
            .returning(DocumentKnowledgeGraph)
        )

        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()
