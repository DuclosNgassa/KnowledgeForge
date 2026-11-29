from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from app.models.enums import DocumentStatus
from app.services.document_summary_service import DocumentSummaryService
from app.models.document_summary import SummaryStatus


@pytest.fixture
def summary_service():
    document_repository = AsyncMock()
    document_summary_repository = AsyncMock()

    service = DocumentSummaryService(
        document_repository=document_repository,
        document_summary_repository=document_summary_repository,
    )

    return service, document_repository, document_summary_repository


@pytest.mark.asyncio
async def test_request_summary_does_not_schedule_when_another_request_wins(
        summary_service,
):
    service, document_repository, summary_repository = summary_service

    document_id = uuid4()
    user_id = uuid4()
    winning_generation_id = uuid4()

    document = AsyncMock()
    document.status = DocumentStatus.READY

    failed_summary = AsyncMock()
    failed_summary.status = SummaryStatus.FAILED

    winning_summary = AsyncMock()
    winning_summary.generation_id = winning_generation_id
    winning_summary.status = SummaryStatus.PENDING

    document_repository.find_document_by_id.return_value = document
    summary_repository.find_by_document_id.return_value = failed_summary
    summary_repository.set_pending.return_value = winning_summary

    summary, should_schedule = await service.request_summary(
        document_id=document_id,
        user_id=user_id,
    )

    assert summary.generation_id == winning_generation_id
    assert should_schedule is False

    summary_repository.set_pending.assert_awaited_once()


@pytest.mark.asyncio
async def test_request_summary_creates_and_schedules_new_summary(
        summary_service,
):
    service, document_repository, summary_repository = summary_service

    document_id = uuid4()
    user_id = uuid4()

    document = AsyncMock()
    document.status = DocumentStatus.READY

    document_repository.find_document_by_id.return_value = document
    summary_repository.find_by_document_id.return_value = None
    summary_repository.create.side_effect = (
        lambda document_id, generation_id: SimpleNamespace(
            generation_id=generation_id,
            status=SummaryStatus.PENDING,
        )
    )

    result, should_schedule = await service.request_summary(
        document_id=document_id,
        user_id=user_id,
    )

    assert result.generation_id is not None
    assert result.status == SummaryStatus.PENDING
    assert should_schedule is True

    summary_repository.create.assert_awaited_once()


@pytest.mark.asyncio
async def test_request_summary_resets_failed_summary_and_schedules(
        summary_service,
):
    service, document_repository, summary_repository = summary_service

    document_id = uuid4()
    user_id = uuid4()

    document = AsyncMock()
    document.status = DocumentStatus.READY

    failed_summary = AsyncMock()
    failed_summary.status = SummaryStatus.FAILED

    summary_repository.set_pending.side_effect = (
        lambda document_summary, generation_id: SimpleNamespace(
            generation_id=generation_id,
            status=SummaryStatus.PENDING,
        )
    )
    document_repository.find_document_by_id.return_value = document
    summary_repository.find_by_document_id.return_value = failed_summary

    result, should_schedule = await service.request_summary(
        document_id=document_id,
        user_id=user_id,
    )

    assert result.generation_id is not None
    assert result.status == SummaryStatus.PENDING
    assert should_schedule is True

    summary_repository.set_pending.assert_awaited_once()
