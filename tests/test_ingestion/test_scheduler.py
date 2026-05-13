"""Unit tests for scheduler jobs."""

from __future__ import annotations

from datetime import date, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.scheduler.jobs import (
    _get_last_run_date,
    _set_last_run_date,
    incremental_ingestion_job,
    create_scheduler,
)


class TestLastRunDate:
    def test_get_last_run_date_exists(self) -> None:
        r = MagicMock()
        r.get.return_value = "2025-03-15"
        result = _get_last_run_date(r)
        assert result == date(2025, 3, 15)

    def test_get_last_run_date_none(self) -> None:
        r = MagicMock()
        r.get.return_value = None
        result = _get_last_run_date(r)
        assert result is None

    def test_get_last_run_date_invalid(self) -> None:
        r = MagicMock()
        r.get.return_value = "not-a-date"
        result = _get_last_run_date(r)
        assert result is None

    def test_set_last_run_date(self) -> None:
        r = MagicMock()
        _set_last_run_date(r, date(2025, 3, 15))
        r.set.assert_called_once_with("scheduler:last_successful_run", "2025-03-15")


class TestIncrementalIngestionJob:
    @pytest.mark.asyncio
    async def test_runs_with_last_date(self) -> None:
        with (
            patch("src.scheduler.jobs._get_redis") as mock_redis_fn,
            patch("src.scheduler.jobs.IngestionPipeline") as mock_pipeline_cls,
        ):
            mock_redis = MagicMock()
            mock_redis.get.return_value = "2025-03-10"
            mock_redis_fn.return_value = mock_redis

            mock_pipeline = MagicMock()
            mock_stats = MagicMock()
            mock_pipeline.run_incremental_update = AsyncMock(return_value=mock_stats)
            mock_pipeline_cls.from_settings.return_value = mock_pipeline

            await incremental_ingestion_job()

            mock_pipeline.run_incremental_update.assert_called_once()
            call_kwargs = mock_pipeline.run_incremental_update.call_args[1]
            assert call_kwargs["since"] == date(2025, 3, 10)
            mock_redis.set.assert_called_once()

    @pytest.mark.asyncio
    async def test_runs_with_default_7_days(self) -> None:
        with (
            patch("src.scheduler.jobs._get_redis") as mock_redis_fn,
            patch("src.scheduler.jobs.IngestionPipeline") as mock_pipeline_cls,
        ):
            mock_redis = MagicMock()
            mock_redis.get.return_value = None  # no previous run
            mock_redis_fn.return_value = mock_redis

            mock_pipeline = MagicMock()
            mock_pipeline.run_incremental_update = AsyncMock(return_value=MagicMock())
            mock_pipeline_cls.from_settings.return_value = mock_pipeline

            await incremental_ingestion_job()

            call_kwargs = mock_pipeline.run_incremental_update.call_args[1]
            expected_since = date.today() - timedelta(days=7)
            assert call_kwargs["since"] == expected_since

    @pytest.mark.asyncio
    async def test_does_not_save_date_on_failure(self) -> None:
        with (
            patch("src.scheduler.jobs._get_redis") as mock_redis_fn,
            patch("src.scheduler.jobs.IngestionPipeline") as mock_pipeline_cls,
        ):
            mock_redis = MagicMock()
            mock_redis.get.return_value = None
            mock_redis_fn.return_value = mock_redis

            mock_pipeline = MagicMock()
            mock_pipeline.run_incremental_update = AsyncMock(
                side_effect=RuntimeError("API down")
            )
            mock_pipeline_cls.from_settings.return_value = mock_pipeline

            await incremental_ingestion_job()

            mock_redis.set.assert_not_called()


class TestCreateScheduler:
    def test_creates_scheduler_with_job(self) -> None:
        scheduler = create_scheduler()
        jobs = scheduler.get_jobs()
        assert len(jobs) == 1
        assert jobs[0].id == "incremental_ingestion"
