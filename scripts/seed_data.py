"""Initial bulk data load from ClinicalTrials.gov.

Usage:
    python -m scripts.seed_data
    python -m scripts.seed_data --condition "lung cancer" --max-pages 10
    python -m scripts.seed_data --since 6m
    python -m scripts.seed_data --since 6m --condition "lung cancer" --max-pages 999
    python -m scripts.seed_data --since 2025-01-01
    python -m scripts.seed_data --help
"""

import argparse
import asyncio
import re
from datetime import date, timedelta

from src.config import get_settings
from src.ingestion.pipeline import IngestionPipeline


def _parse_since(value: str) -> date:
    """Parse --since into a date.

    Supports:
      "6m"         → 6 months ago
      "1y"         → 1 year ago
      "30d"        → 30 days ago
      "2025-01-01" → exact date
    """
    value = value.strip()

    match = re.match(r"^(\d+)([dmy])$", value, re.IGNORECASE)
    if match:
        n, unit = int(match.group(1)), match.group(2).lower()
        if unit == "d":
            return date.today() - timedelta(days=n)
        elif unit == "m":
            return date.today() - timedelta(days=n * 30)
        elif unit == "y":
            return date.today() - timedelta(days=n * 365)

    try:
        return date.fromisoformat(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"Invalid --since value: '{value}'. "
            f"Use '6m', '1y', '30d', or 'YYYY-MM-DD'."
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Seed clinical trials data.")
    parser.add_argument(
        "--condition",
        type=str,
        default=None,
        help="Filter by disease/condition (e.g. 'diabetes', 'cancer').",
    )
    parser.add_argument(
        "--term",
        type=str,
        default=None,
        help="Free-text search term.",
    )
    parser.add_argument(
        "--status",
        type=str,
        nargs="*",
        default=None,
        help="Filter by status (e.g. RECRUITING COMPLETED).",
    )
    parser.add_argument(
        "--phase",
        type=str,
        nargs="*",
        default=None,
        help="Filter by phase (e.g. PHASE2 PHASE3).",
    )
    parser.add_argument(
        "--since",
        type=str,
        default=None,
        help="Load studies updated since date. Examples: '6m', '1y', '30d', '2025-01-01'.",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=5,
        help="Max API pages to fetch (default: 5 = up to 5000 studies).",
    )
    parser.add_argument(
        "--page-size",
        type=int,
        default=1000,
        help="Studies per API page (default: 1000).",
    )
    return parser.parse_args()


async def main() -> None:
    args = parse_args()
    settings = get_settings()
    pipeline = IngestionPipeline.from_settings(settings)

    advanced_filter = None
    if args.since:
        since_date = _parse_since(args.since)
        advanced_filter = f"AREA[LastUpdatePostDate]RANGE[{since_date.isoformat()}, MAX]"
        print(f"Filtering: studies updated since {since_date}")

    stats = await pipeline.run_full_ingestion(
        condition=args.condition,
        term=args.term,
        overall_status=args.status,
        phase=args.phase,
        advanced_filter=advanced_filter,
        max_pages=args.max_pages,
        page_size=args.page_size,
    )

    print(f"\n{'=' * 60}")
    print(f"Seed complete: {stats}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    asyncio.run(main())
