"""Unit tests for Retriever and RAGChain."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.retrieval.retriever import Retriever, RetrievalResult


class TestRetriever:
    @pytest.fixture
    def retriever(self) -> Retriever:
        mock_embedder = MagicMock()
        mock_embedder.embed_query.return_value = [0.1] * 384

        mock_vs = MagicMock()
        mock_vs.search.return_value = [
            {
                "text": "Trial about lung cancer treatment.",
                "score": 0.92,
                "nct_id": "NCT001",
                "status": "RECRUITING",
                "phases": ["PHASE3"],
            },
            {
                "text": "Another trial about immunotherapy.",
                "score": 0.85,
                "nct_id": "NCT002",
                "status": "COMPLETED",
                "phases": ["PHASE2"],
            },
        ]

        return Retriever(
            embedder=mock_embedder,
            vector_store=mock_vs,
        )

    def test_retrieve_returns_results(self, retriever: Retriever) -> None:
        results = retriever.retrieve("lung cancer trials", top_k=5)

        assert len(results) == 2
        assert all(isinstance(r, RetrievalResult) for r in results)

    def test_retrieve_result_fields(self, retriever: Retriever) -> None:
        results = retriever.retrieve("test query")

        r = results[0]
        assert r.text == "Trial about lung cancer treatment."
        assert r.score == 0.92
        assert r.nct_id == "NCT001"
        assert r.metadata["status"] == "RECRUITING"

    def test_retrieve_with_context_formatting(self, retriever: Retriever) -> None:
        context = retriever.retrieve_with_context("test query", top_k=5)

        assert "NCT001" in context
        assert "NCT002" in context
        assert "[Source 1]" in context
        assert "[Source 2]" in context
        assert "RECRUITING" in context

    def test_retrieve_empty(self, retriever: Retriever) -> None:
        retriever.vector_store.search.return_value = []
        context = retriever.retrieve_with_context("obscure query")

        assert "No relevant" in context

    def test_retrieve_passes_filters(self, retriever: Retriever) -> None:
        retriever.retrieve("query", filters={"status": "RECRUITING"})

        call_kwargs = retriever.vector_store.search.call_args[1]
        assert call_kwargs["filters"] == {"status": "RECRUITING"}

    def test_retrieve_embeds_query(self, retriever: Retriever) -> None:
        retriever.retrieve("my question")

        retriever.embedder.embed_query.assert_called_once_with("my question")
