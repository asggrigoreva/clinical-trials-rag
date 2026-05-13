"""Unit tests for Reranker."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
import numpy as np

from src.retrieval.retriever import RetrievalResult
from src.retrieval.reranker import Reranker


class TestReranker:
    @pytest.fixture
    def reranker(self) -> Reranker:
        with patch("src.retrieval.reranker.CrossEncoder") as mock_ce_cls:
            mock_model = MagicMock()
            mock_ce_cls.return_value = mock_model
            r = Reranker()
            r._model = mock_model
            return r

    @pytest.fixture
    def sample_results(self) -> list[RetrievalResult]:
        return [
            RetrievalResult(text="EGFR trial Phase 3", score=0.8, nct_id="NCT001", metadata={"status": "RECRUITING"}),
            RetrievalResult(text="Diabetes study", score=0.7, nct_id="NCT002", metadata={"status": "COMPLETED"}),
            RetrievalResult(text="EGFR mutation analysis", score=0.6, nct_id="NCT003", metadata={"status": "RECRUITING"}),
            RetrievalResult(text="Lung cancer screening", score=0.5, nct_id="NCT004", metadata={"status": "UNKNOWN"}),
        ]

    def test_rerank_reorders(self, reranker: Reranker, sample_results: list[RetrievalResult]) -> None:
        reranker._model.predict.return_value = np.array([0.7, 0.1, 0.95, 0.3])

        reranked = reranker.rerank("EGFR trials", sample_results, top_n=3)

        assert len(reranked) == 3
        assert reranked[0].nct_id == "NCT003"  # highest cross-encoder score
        assert reranked[1].nct_id == "NCT001"
        assert reranked[2].nct_id == "NCT004"
        assert reranked[0].score == pytest.approx(0.95)

    def test_rerank_top_n(self, reranker: Reranker, sample_results: list[RetrievalResult]) -> None:
        reranker._model.predict.return_value = np.array([0.9, 0.8, 0.7, 0.6])

        reranked = reranker.rerank("query", sample_results, top_n=2)
        assert len(reranked) == 2

    def test_rerank_empty(self, reranker: Reranker) -> None:
        reranked = reranker.rerank("query", [], top_n=5)
        assert reranked == []

    def test_rerank_single(self, reranker: Reranker) -> None:
        result = RetrievalResult(text="Single", score=0.5, nct_id="NCT001")
        reranked = reranker.rerank("query", [result], top_n=5)
        assert len(reranked) == 1
        assert reranked[0].nct_id == "NCT001"

    def test_rerank_preserves_metadata(self, reranker: Reranker, sample_results: list[RetrievalResult]) -> None:
        reranker._model.predict.return_value = np.array([0.1, 0.9, 0.5, 0.3])

        reranked = reranker.rerank("query", sample_results, top_n=1)

        assert reranked[0].nct_id == "NCT002"
        assert reranked[0].metadata["status"] == "COMPLETED"
        assert reranked[0].text == "Diabetes study"


class TestRetrieverWithReranker:
    def test_retriever_uses_reranker(self) -> None:
        mock_embedder = MagicMock()
        mock_embedder.embed_query.return_value = [0.1] * 384

        mock_vs = MagicMock()
        mock_vs.search.return_value = [
            {"text": f"Doc {i}", "score": 0.9 - i * 0.1, "nct_id": f"NCT{i:03d}", "status": "RECRUITING"}
            for i in range(20)
        ]

        mock_reranker = MagicMock()
        mock_reranker.rerank.return_value = [
            RetrievalResult(text="Best doc", score=0.99, nct_id="NCT015", metadata={}),
        ]

        from src.retrieval.retriever import Retriever
        retriever = Retriever(
            embedder=mock_embedder,
            vector_store=mock_vs,
            reranker=mock_reranker,
        )

        results = retriever.retrieve("test query", top_k=5)

        call_kwargs = mock_vs.search.call_args[1]
        assert call_kwargs["top_k"] == 20  # 5 * 4 multiplier

        mock_reranker.rerank.assert_called_once()

    def test_retriever_without_reranker(self) -> None:
        mock_embedder = MagicMock()
        mock_embedder.embed_query.return_value = [0.1] * 384

        mock_vs = MagicMock()
        mock_vs.search.return_value = [
            {"text": "Doc 1", "score": 0.9, "nct_id": "NCT001", "status": "RECRUITING"},
        ]

        from src.retrieval.retriever import Retriever
        retriever = Retriever(
            embedder=mock_embedder,
            vector_store=mock_vs,
            reranker=None,  # no reranker
        )

        results = retriever.retrieve("test query", top_k=5)

        call_kwargs = mock_vs.search.call_args[1]
        assert call_kwargs["top_k"] == 5
