"""Start the APScheduler for periodic ingestion.

Run:  python -m scripts.run_scheduler
      (or: make scheduler)

The scheduler will:
  1. Run an initial ingestion 10 seconds after startup
  2. Then repeat every SCHEDULER_INTERVAL_HOURS (default: 24h)
  3. Track last successful run in Redis to avoid re-processing
"""

import asyncio
import signal

from loguru import logger

from src.config import get_settings
from src.scheduler.jobs import create_scheduler


async def main() -> None:
    settings = get_settings()
    scheduler = create_scheduler(settings)

    loop = asyncio.get_event_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, lambda: asyncio.create_task(shutdown(scheduler)))

    scheduler.start()
    logger.info(
        "Scheduler started. Interval: {h}h. Press Ctrl+C to stop.",
        h=settings.scheduler_interval_hours,
    )

    try:
        while True:
            await asyncio.sleep(3600)
    except asyncio.CancelledError:
        pass


async def shutdown(scheduler: object) -> None:
    """Graceful shutdown."""
    logger.info("Shutting down scheduler...")
    scheduler.shutdown(wait=False)
    for task in asyncio.all_tasks():
        if task is not asyncio.current_task():
            task.cancel()


if __name__ == "__main__":
    asyncio.run(main())
