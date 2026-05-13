"""Unit tests for Embedder and VectorStore."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.ingestion.chunker import TrialChunk
from src.ingestion.vector_store import VectorStore, _chunk_id, _build_filter




class TestChunkId:
    def test_deterministic(self) -> None:
        chunk = TrialChunk(text="hello", metadata={"nct_id": "NCT001", "chunk_index": 0})
        id1 = _chunk_id(chunk)
        id2 = _chunk_id(chunk)
        assert id1 == id2

    def test_different_for_different_chunks(self) -> None:
        c1 = TrialChunk(text="hello", metadata={"nct_id": "NCT001", "chunk_index": 0})
        c2 = TrialChunk(text="hello", metadata={"nct_id": "NCT001", "chunk_index": 1})
        assert _chunk_id(c1) != _chunk_id(c2)

    def test_different_for_different_trials(self) -> None:
        c1 = TrialChunk(text="hello", metadata={"nct_id": "NCT001", "chunk_index": 0})
        c2 = TrialChunk(text="hello", metadata={"nct_id": "NCT002", "chunk_index": 0})
        assert _chunk_id(c1) != _chunk_id(c2)




class TestBuildFilter:
    def test_string_filter(self) -> None:
        f = _build_filter({"status": "RECRUITING"})
        assert len(f.must) == 1
        assert f.must[0].key == "status"

    def test_list_filter(self) -> None:
        f = _build_filter({"phases": ["PHASE2", "PHASE3"]})
        assert len(f.must) == 1
        assert f.must[0].key == "phases"

    def test_combined_filters(self) -> None:
        f = _build_filter({"status": "RECRUITING", "phases": ["PHASE3"]})
        assert len(f.must) == 2




class TestVectorStore:
    @pytest.fixture
    def store(self) -> VectorStore:
        with patch("src.ingestion.vector_store.QdrantClient") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            s = VectorStore(collection_name="test_collection")
            s._client = mock_client
            return s

    def test_ensure_collection_creates(self, store: VectorStore) -> None:
        mock_collections = MagicMock()
        mock_collections.collections = []
        store._client.get_collections.return_value = mock_collections

        store.ensure_collection(dimension=384)

        store._client.create_collection.assert_called_once()
        call_kwargs = store._client.create_collection.call_args[1]
        assert call_kwargs["collection_name"] == "test_collection"

    def test_ensure_collection_exists(self, store: VectorStore) -> None:
        mock_col = MagicMock()
        mock_col.name = "test_collection"
        mock_collections = MagicMock()
        mock_collections.collections = [mock_col]
        store._client.get_collections.return_value = mock_collections

        store.ensure_collection(dimension=384)

        store._client.create_collection.assert_not_called()

    def test_upsert_chunks(self, store: VectorStore) -> None:
        chunks = [
            TrialChunk(text="chunk 0", metadata={"nct_id": "NCT001", "chunk_index": 0}),
            TrialChunk(text="chunk 1", metadata={"nct_id": "NCT001", "chunk_index": 1}),
        ]
        vectors = [[0.1] * 384, [0.2] * 384]

        count = store.upsert_chunks(chunks, vectors)

        assert count == 2
        store._client.upsert.assert_called_once()

    def test_upsert_chunks_mismatch_raises(self, store: VectorStore) -> None:
        chunks = [TrialChunk(text="a", metadata={"nct_id": "X", "chunk_index": 0})]
        vectors = [[0.1] * 384, [0.2] * 384]

        with pytest.raises(ValueError, match="Mismatch"):
            store.upsert_chunks(chunks, vectors)

    def test_upsert_batching(self, store: VectorStore) -> None:
        chunks = [
            TrialChunk(text=f"chunk {i}", metadata={"nct_id": "NCT001", "chunk_index": i})
            for i in range(250)
        ]
        vectors = [[0.1] * 384] * 250

        count = store.upsert_chunks(chunks, vectors, batch_size=100)

        assert count == 250
        assert store._client.upsert.call_count == 3  # 100 + 100 + 50

    def test_search(self, store: VectorStore) -> None:
        mock_hit = MagicMock()
        mock_hit.payload = {"text": "some text", "nct_id": "NCT001", "status": "RECRUITING"}
        mock_hit.score = 0.95
        mock_result = MagicMock()
        mock_result.points = [mock_hit]
        store._client.query_points.return_value = mock_result

        results = store.search(query_vector=[0.1] * 384, top_k=5)

        assert len(results) == 1
        assert results[0]["text"] == "some text"
        assert results[0]["score"] == 0.95
        assert results[0]["nct_id"] == "NCT001"

    def test_search_with_filters(self, store: VectorStore) -> None:
        mock_result = MagicMock()
        mock_result.points = []
        store._client.query_points.return_value = mock_result

        store.search(
            query_vector=[0.1] * 384,
            filters={"status": "RECRUITING"},
        )

        call_kwargs = store._client.query_points.call_args[1]
        assert call_kwargs["query_filter"] is not None
