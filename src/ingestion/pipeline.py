"""Orchestrate the full ingestion pipeline.

Ties together: API client → S3 storage → parser → chunker → embedder → Qdrant.

Two main entry points:
  - run_full_ingestion():    Bulk load studies (initial seed or re-index).
  - run_incremental_update(): Fetch only recently updated studies.

Usage::

    import asyncio
    from src.ingestion.pipeline import IngestionPipeline

    pipeline = IngestionPipeline.from_settings(get_settings())
    asyncio.run(pipeline.run_full_ingestion(condition="cancer", max_pages=5))
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

from loguru import logger

from src.config import Settings, get_settings
from src.ingestion.ct_api_client import ClinicalTrialsClient, _extract_nct_id
from src.ingestion.s3_storage import S3Storage
from src.ingestion.parser import parse_study
from src.ingestion.chunker import chunk_trial, TrialChunk
from src.ingestion.embedder import Embedder
from src.ingestion.vector_store import VectorStore


@dataclass
class IngestionStats:
    """Stats returned after an ingestion run."""

    studies_fetched: int = 0
    studies_uploaded_s3: int = 0
    studies_parsed: int = 0
    chunks_created: int = 0
    vectors_upserted: int = 0

    def __str__(self) -> str:
        return (
            f"Fetched: {self.studies_fetched} | "
            f"S3: {self.studies_uploaded_s3} | "
            f"Parsed: {self.studies_parsed} | "
            f"Chunks: {self.chunks_created} | "
            f"Vectors: {self.vectors_upserted}"
        )


@dataclass
class IngestionPipeline:
    """Full ingestion pipeline: API → S3 → parse → chunk → embed → Qdrant."""

    settings: Settings
    storage: S3Storage = field(init=False)
    embedder: Embedder = field(init=False)
    vector_store: VectorStore = field(init=False)

    def __post_init__(self) -> None:
        self.storage = S3Storage.from_settings(self.settings)
        self.storage.ensure_bucket()

        self.embedder = Embedder(model_name=self.settings.embedding_model)

        self.vector_store = VectorStore.from_settings(self.settings)
        self.vector_store.ensure_collection(dimension=self.embedder.dimension)

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> IngestionPipeline:
        """Create pipeline from settings (or use defaults)."""
        return cls(settings=settings or get_settings())


    async def run_full_ingestion(
        self,
        *,
        condition: str | None = None,
        term: str | None = None,
        overall_status: list[str] | None = None,
        phase: list[str] | None = None,
        advanced_filter: str | None = None,
        max_pages: int | None = None,
        page_size: int = 1000,
        delay: float = 0.25,
    ) -> IngestionStats:
        """Bulk-load studies from ClinicalTrials.gov.

        Fetches studies matching the given filters, uploads to S3,
        parses, chunks, embeds, and loads into Qdrant.

        Args:
            condition:      Filter by disease/condition.
            term:           Free-text search.
            overall_status: Filter by status.
            phase:          Filter by phase.
            max_pages:      Limit number of API pages (None = all).
            page_size:      Studies per API page.
            delay:          Seconds between API pages.

        Returns:
            IngestionStats with counts.
        """
        stats = IngestionStats()

        logger.info("Starting full ingestion...")
        async with ClinicalTrialsClient() as client:
            studies = await client.fetch_all_studies(
                condition=condition,
                term=term,
                overall_status=overall_status,
                phase=phase,
                advanced_filter=advanced_filter,
                page_size=page_size,
                max_pages=max_pages,
                delay=delay,
            )
        stats.studies_fetched = len(studies)
        logger.info("Fetched {n} studies from API.", n=stats.studies_fetched)

        self._process_studies(studies, stats)

        logger.info("Full ingestion complete: {stats}", stats=stats)
        return stats

    async def run_incremental_update(
        self,
        *,
        since: date | None = None,
        max_pages: int | None = 50,
        page_size: int = 1000,
        delay: float = 0.25,
    ) -> IngestionStats:
        """Fetch only studies updated since a given date.

        Args:
            since:     Cutoff date (default: 7 days ago).
            max_pages: Safety cap on API pages.
            page_size: Studies per page.
            delay:     Seconds between pages.

        Returns:
            IngestionStats with counts.
        """
        if since is None:
            since = date.today() - timedelta(days=7)

        stats = IngestionStats()

        logger.info("Starting incremental update since {since}...", since=since)
        async with ClinicalTrialsClient() as client:
            studies = await client.fetch_recent_updates(
                since=since,
                page_size=page_size,
                max_pages=max_pages,
                delay=delay,
            )
        stats.studies_fetched = len(studies)
        logger.info("Fetched {n} updated studies.", n=stats.studies_fetched)

        if studies:
            self._process_studies(studies, stats)

        logger.info("Incremental update complete: {stats}", stats=stats)
        return stats


    def _process_studies(
        self,
        studies: list[dict[str, Any]],
        stats: IngestionStats,
    ) -> None:
        """Upload → parse → chunk → embed → upsert."""

        stats.studies_uploaded_s3 = self.storage.upload_trials(studies)

        parsed_trials = []
        for study in studies:
            parsed = parse_study(study)
            if parsed:
                parsed_trials.append(parsed)
        stats.studies_parsed = len(parsed_trials)
        logger.info("Parsed {n} studies.", n=stats.studies_parsed)

        all_chunks: list[TrialChunk] = []
        for trial in parsed_trials:
            chunks = chunk_trial(
                trial,
                chunk_size=self.settings.chunk_size,
                chunk_overlap=self.settings.chunk_overlap,
            )
            all_chunks.extend(chunks)
        stats.chunks_created = len(all_chunks)
        logger.info("Created {n} chunks.", n=stats.chunks_created)

        if not all_chunks:
            return

        texts = [c.text for c in all_chunks]
        vectors = self.embedder.embed_texts(texts)
        logger.info("Generated {n} embeddings.", n=len(vectors))

        stats.vectors_upserted = self.vector_store.upsert_chunks(all_chunks, vectors)
