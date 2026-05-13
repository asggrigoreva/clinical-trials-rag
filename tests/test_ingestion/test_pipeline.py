"""Unit tests for IngestionPipeline."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.ingestion.pipeline import IngestionPipeline, IngestionStats


SAMPLE_STUDY = {
    "protocolSection": {
        "identificationModule": {
            "nctId": "NCT00000001",
            "briefTitle": "Test Study",
        },
        "statusModule": {"overallStatus": "RECRUITING"},
        "descriptionModule": {"briefSummary": "A test study about diabetes."},
        "conditionsModule": {"conditions": ["Diabetes"]},
    },
}


class TestIngestionStats:
    def test_str(self) -> None:
        stats = IngestionStats(
            studies_fetched=10,
            studies_uploaded_s3=10,
            studies_parsed=9,
            chunks_created=45,
            vectors_upserted=45,
        )
        s = str(stats)
        assert "10" in s
        assert "45" in s


class TestIngestionPipeline:
    @pytest.fixture
    def pipeline(self) -> IngestionPipeline:
        """Create pipeline with all dependencies mocked."""
        with (
            patch("src.ingestion.pipeline.S3Storage") as mock_s3_cls,
            patch("src.ingestion.pipeline.Embedder") as mock_emb_cls,
            patch("src.ingestion.pipeline.VectorStore") as mock_vs_cls,
        ):
            mock_s3 = MagicMock()
            mock_s3.upload_trials.return_value = 1
            mock_s3_cls.from_settings.return_value = mock_s3

            mock_emb = MagicMock()
            mock_emb.dimension = 384
            mock_emb.embed_texts.return_value = [[0.1] * 384]
            mock_emb_cls.return_value = mock_emb

            mock_vs = MagicMock()
            mock_vs.upsert_chunks.return_value = 1
            mock_vs_cls.from_settings.return_value = mock_vs

            from src.config import get_settings
            p = IngestionPipeline(settings=get_settings())
            p.storage = mock_s3
            p.embedder = mock_emb
            p.vector_store = mock_vs
            return p

    @pytest.mark.asyncio
    async def test_run_full_ingestion(self, pipeline: IngestionPipeline) -> None:
        with patch("src.ingestion.pipeline.ClinicalTrialsClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.fetch_all_studies.return_value = [SAMPLE_STUDY]
            mock_client_cls.return_value.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client_cls.return_value.__aexit__ = AsyncMock(return_value=False)

            stats = await pipeline.run_full_ingestion(condition="diabetes", max_pages=1)

        assert stats.studies_fetched == 1
        assert stats.studies_uploaded_s3 == 1
        assert stats.studies_parsed == 1
        assert stats.chunks_created >= 1
        pipeline.storage.upload_trials.assert_called_once()
        pipeline.embedder.embed_texts.assert_called_once()
        pipeline.vector_store.upsert_chunks.assert_called_once()

    @pytest.mark.asyncio
    async def test_run_incremental_update(self, pipeline: IngestionPipeline) -> None:
        with patch("src.ingestion.pipeline.ClinicalTrialsClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.fetch_recent_updates.return_value = [SAMPLE_STUDY]
            mock_client_cls.return_value.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client_cls.return_value.__aexit__ = AsyncMock(return_value=False)

            stats = await pipeline.run_incremental_update()

        assert stats.studies_fetched == 1
        pipeline.storage.upload_trials.assert_called_once()

    @pytest.mark.asyncio
    async def test_empty_fetch(self, pipeline: IngestionPipeline) -> None:
        with patch("src.ingestion.pipeline.ClinicalTrialsClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.fetch_recent_updates.return_value = []
            mock_client_cls.return_value.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client_cls.return_value.__aexit__ = AsyncMock(return_value=False)

            stats = await pipeline.run_incremental_update()

        assert stats.studies_fetched == 0
        assert stats.vectors_upserted == 0
        pipeline.storage.upload_trials.assert_not_called()
