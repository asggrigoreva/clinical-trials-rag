"""APScheduler jobs for periodic data ingestion.

Runs incremental updates at a configurable interval, fetching only
studies updated since the last successful run.

The last successful run timestamp is stored in Redis for persistence
across restarts.
"""

from __future__ import annotations

import asyncio
import json
from datetime import date, datetime, timedelta
from typing import Any

import redis
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from loguru import logger

from src.config import Settings, get_settings
from src.ingestion.pipeline import IngestionPipeline

_LAST_RUN_KEY = "scheduler:last_successful_run"


def _get_redis(settings: Settings) -> redis.Redis:
    return redis.from_url(settings.redis_url, decode_responses=True)


def _get_last_run_date(r: redis.Redis) -> date | None:
    """Get the date of the last successful ingestion run from Redis."""
    value = r.get(_LAST_RUN_KEY)
    if value:
        try:
            return date.fromisoformat(value)
        except ValueError:
            return None
    return None


def _set_last_run_date(r: redis.Redis, d: date) -> None:
    """Save the date of a successful run to Redis."""
    r.set(_LAST_RUN_KEY, d.isoformat())


async def incremental_ingestion_job(settings: Settings | None = None) -> None:
    """Run one incremental ingestion cycle.

    Fetches studies updated since the last successful run (or last 7 days
    if no previous run is recorded). Saves the run date on success.
    """
    s = settings or get_settings()

    try:
        r = _get_redis(s)
        last_run = _get_last_run_date(r)
        since = last_run or (date.today() - timedelta(days=7))

        logger.info(
            "Scheduler: starting incremental ingestion since {since}",
            since=since,
        )

        pipeline = IngestionPipeline.from_settings(s)
        stats = await pipeline.run_incremental_update(since=since)

        logger.info("Scheduler: ingestion complete — {stats}", stats=stats)

        _set_last_run_date(r, date.today())
        logger.info("Scheduler: saved last run date = {d}", d=date.today())

    except Exception as e:
        logger.error("Scheduler: ingestion failed — {err}", err=str(e))


def create_scheduler(settings: Settings | None = None) -> AsyncIOScheduler:
    """Create and configure the APScheduler instance.

    Args:
        settings: Application settings (uses defaults if None).

    Returns:
        Configured AsyncIOScheduler (not yet started).
    """
    s = settings or get_settings()
    scheduler = AsyncIOScheduler()

    scheduler.add_job(
        incremental_ingestion_job,
        trigger="interval",
        hours=s.scheduler_interval_hours,
        kwargs={"settings": s},
        id="incremental_ingestion",
        name="Incremental clinical trials ingestion",
        replace_existing=True,
        next_run_time=datetime.now() + timedelta(seconds=10),
    )

    logger.info(
        "Scheduler configured: interval={h}h",
        h=s.scheduler_interval_hours,
    )
    return scheduler
