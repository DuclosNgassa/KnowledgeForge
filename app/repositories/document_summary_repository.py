from datetime import timezone, datetime
from uuid import UUID

from sqlalchemy import select, update, func
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.dialects.postgresql import insert as pg_insert

from app.models import DocumentSummary
from app.models.enums import SummaryStatus


class DocumentSummaryRepository:

    def __init__(self, db: AsyncSession):
        self.db = db

    async def find_by_document_id(self, document_id: UUID) -> DocumentSummary | None:
        stmt = select(DocumentSummary).where(
            DocumentSummary.document_id == document_id
        )

        result = await self.db.execute(stmt)

        return result.scalar_one_or_none()


    async def create(
            self,
            document_id: UUID,
            generation_id: UUID,
    ) -> DocumentSummary:
        stmt = (
            pg_insert(DocumentSummary)
            .values(
                document_id=document_id,
                generation_id=generation_id,
                status=SummaryStatus.PENDING,
            )
            .on_conflict_do_nothing(
                index_elements=["document_id"],
            )
            .returning(DocumentSummary)
        )

        result = await self.db.execute(stmt)
        summary = result.scalar_one_or_none()

        if summary is None:
            summary = await self.find_by_document_id(document_id)

        if summary is None:
            raise RuntimeError(
                f"Failed to retrieve summary for document {document_id} after insert conflict."
            )

        return summary

    async def set_processing(self, document_summary: DocumentSummary) -> DocumentSummary:
        document_summary.status = SummaryStatus.PROCESSING
        document_summary.error_message = None
        await self.db.flush()
        await self.db.refresh(document_summary)

        return document_summary

    async def set_pending(
            self,
            document_summary: DocumentSummary,
            generation_id: UUID,
    ) -> DocumentSummary:
        stmt = (
            update(DocumentSummary)
            .where(
                DocumentSummary.document_id == document_summary.document_id,
                DocumentSummary.status.in_([
                    SummaryStatus.FAILED,
                    SummaryStatus.COMPLETED,
                ]),
            )
            .values(
                generation_id=generation_id,
                status=SummaryStatus.PENDING,
                error_message=None,
                started_at=None,
                completed_at=None,
                updated_at=func.now(),
            )
            .returning(DocumentSummary)
        )

        result = await self.db.execute(stmt)
        summary = result.scalar_one_or_none()

        if summary is None:
            summary = await self.find_by_document_id(
                document_summary.document_id
            )

        if summary is None:
            raise RuntimeError(
                f"Summary for document {document_summary.document_id} was not found."
            )

        return summary

    async def set_completed(
            self,
            document_id: UUID,
            generation_id: UUID,
            content: str,
    ) -> bool:
        stmt = (
            update(DocumentSummary)
            .where(
                DocumentSummary.document_id == document_id,
                DocumentSummary.generation_id == generation_id,
                DocumentSummary.status == SummaryStatus.PROCESSING,
            ).values(
                content=content,
                status=SummaryStatus.COMPLETED,
                error_message=None,
                updated_at=datetime.now(timezone.utc),
            ).returning(DocumentSummary.id)
        )

        result = await self.db.execute(stmt)
        updated = result.scalar_one_or_none() is not None

        return updated

    async def set_failed(
            self,
            document_id: UUID,
            generation_id: UUID,
            error_message: str,
    ) -> bool:
        stmt = (
            update(DocumentSummary)
            .where(
                DocumentSummary.document_id == document_id,
                DocumentSummary.generation_id == generation_id,
                DocumentSummary.status == SummaryStatus.PROCESSING,
            )
            .values(
                status=SummaryStatus.FAILED,
                error_message=error_message,
                updated_at=datetime.now(timezone.utc),
            )
            .returning(DocumentSummary.id)
        )

        result = await self.db.execute(stmt)

        return result.scalar_one_or_none() is not None


    async def claim_for_processing(
            self,
            document_id: UUID,
            generation_id: UUID,
    ) -> DocumentSummary | None:
        stmt = (
            update(DocumentSummary)
            .where(
                DocumentSummary.document_id == document_id,
                DocumentSummary.generation_id == generation_id,
                DocumentSummary.status.in_([
                    SummaryStatus.PENDING,
                    SummaryStatus.FAILED,
                ]),
            )
            .values(
                status=SummaryStatus.PROCESSING,
                error_message=None,
                updated_at=datetime.now(timezone.utc),
            )
            .returning(DocumentSummary)
        )

        result = await self.db.execute(stmt)

        return result.scalar_one_or_none()

    async def set_dispatch_failed(
            self,
            document_id: UUID,
            generation_id: UUID,
            error_message: str,
    ) -> bool:
        stmt = (
            update(DocumentSummary)
            .where(
                DocumentSummary.document_id == document_id,
                DocumentSummary.generation_id == generation_id,
                DocumentSummary.status == SummaryStatus.PENDING,
            )
            .values(
                status=SummaryStatus.FAILED,
                error_message=error_message,
                updated_at=datetime.now(timezone.utc),
            )
            .returning(DocumentSummary.id)
        )

        result = await self.db.execute(stmt)

        return result.scalar_one_or_none() is not None

    async def find_completed_document_ids(
            self,
            document_ids: list[UUID],
    ) -> set[UUID]:
        result = await self.db.execute(
            select(DocumentSummary.document_id)
            .where(
                DocumentSummary.document_id.in_(document_ids),
                DocumentSummary.status == SummaryStatus.COMPLETED,
            )
        )

        return set(result.scalars().all())
