from datetime import datetime, timezone
from uuid import UUID

from sqlalchemy import select, update, func
from sqlalchemy.dialects.postgresql import insert as pg_insert

from app.models import DocumentExtraction
from app.models.enums import ExtractionStatus


class DocumentExtractionRepository:
    def __init__(self, db):
        self.db = db

    async def find_by_document_id(
            self,
            document_id: UUID,
    ) -> DocumentExtraction | None:
        stmt = (
            select(DocumentExtraction)
            .where(
                DocumentExtraction.document_id == document_id
            )
        )

        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def create(
            self,
            document_id: UUID,
            generation_id: UUID,
    ) -> DocumentExtraction:
        stmt = (
            pg_insert(DocumentExtraction)
            .values(
                document_id=document_id,
                generation_id=generation_id,
                status=ExtractionStatus.PENDING,
            )
            .on_conflict_do_nothing(
                index_elements=["document_id"],
            )
            .returning(DocumentExtraction)
        )

        result = await self.db.execute(stmt)
        extraction = result.scalar_one_or_none()

        if extraction is None:
            extraction = await self.find_by_document_id(document_id)

        if extraction is None:
            raise RuntimeError(
                f"Failed to retrieve structured extraction for document {document_id} after insert conflict."
            )

        return extraction

    async def set_pending(
            self,
            document_extraction: DocumentExtraction,
            generation_id: UUID,
    ) -> DocumentExtraction:
        stmt = (
            update(DocumentExtraction)
            .where(
                DocumentExtraction.document_id
                == document_extraction.document_id,
                DocumentExtraction.status.in_([
                    ExtractionStatus.FAILED,
                    ExtractionStatus.COMPLETED,
                ]),
            )
            .values(
                generation_id=generation_id,
                status=ExtractionStatus.PENDING,
                error_message=None,
                started_at=None,
                completed_at=None,
                updated_at=func.now(),
            )
            .returning(DocumentExtraction)
        )

        result = await self.db.execute(stmt)
        extraction = result.scalar_one_or_none()

        if extraction is None:
            extraction = await self.find_by_document_id(
                document_extraction.document_id
            )

        if extraction is None:
            raise RuntimeError(
                f"Extraction for document "
                f"{document_extraction.document_id} was not found."
            )

        return extraction

    async def claim_for_processing(
            self,
            document_id: UUID,
            generation_id: UUID,
    ) -> DocumentExtraction | None:
        stmt = (
            update(DocumentExtraction)
            .where(
                DocumentExtraction.document_id == document_id,
                DocumentExtraction.generation_id == generation_id,
                DocumentExtraction.status.in_([
                    ExtractionStatus.PENDING,
                    ExtractionStatus.FAILED,
                ]),
            )
            .values(
                status=ExtractionStatus.PROCESSING,
                error_message=None,
                updated_at=datetime.now(timezone.utc),
            )
            .returning(DocumentExtraction)
        )

        result = await self.db.execute(stmt)

        return result.scalar_one_or_none()

    async def set_completed(
            self,
            document_id: UUID,
            generation_id: UUID,
            extraction_data: dict,
    ) -> bool:
        stmt = (
            update(DocumentExtraction)
            .where(
                DocumentExtraction.document_id == document_id,
                DocumentExtraction.generation_id == generation_id,
                DocumentExtraction.status == ExtractionStatus.PROCESSING,
            )
            .values(
                extraction_data=extraction_data,
                status=ExtractionStatus.COMPLETED,
                error_message=None,
                updated_at=datetime.now(timezone.utc),
            )
            .returning(DocumentExtraction.id)
        )

        result = await self.db.execute(stmt)

        return result.scalar_one_or_none() is not None

    async def set_failed(
            self,
            document_id: UUID,
            generation_id: UUID,
            error_message: str,
    ) -> bool:
        stmt = (
            update(DocumentExtraction)
            .where(
                DocumentExtraction.document_id == document_id,
                DocumentExtraction.generation_id == generation_id,
                DocumentExtraction.status == ExtractionStatus.PROCESSING,
            )
            .values(
                status=ExtractionStatus.FAILED,
                error_message=error_message,
                updated_at=datetime.now(timezone.utc),
            )
            .returning(DocumentExtraction.id)
        )

        result = await self.db.execute(stmt)

        return result.scalar_one_or_none() is not None

    async def set_dispatch_failed(
            self,
            document_id: UUID,
            generation_id: UUID,
            error_message: str,
    ) -> bool:
        stmt = (
            update(DocumentExtraction)
            .where(
                DocumentExtraction.document_id == document_id,
                DocumentExtraction.generation_id == generation_id,
                DocumentExtraction.status == ExtractionStatus.PENDING,
            )
            .values(
                status=ExtractionStatus.FAILED,
                error_message=error_message,
                updated_at=datetime.now(timezone.utc),
            )
            .returning(DocumentExtraction.id)
        )

        result = await self.db.execute(stmt)
        return result.scalar_one_or_none() is not None

    async def find_completed_document_ids(
            self,
            document_ids: list[UUID],
    ) -> set[UUID]:
        result = await self.db.execute(
            select(DocumentExtraction.document_id).where(
                DocumentExtraction.document_id.in_(document_ids),
                DocumentExtraction.status == ExtractionStatus.COMPLETED,
            )
        )

        return set(result.scalars().all())
