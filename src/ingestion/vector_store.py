"""Load embeddings and metadata into Qdrant.

Manages collection creation, upserting points (embedding + payload),
and basic search.  The payload stores metadata and an S3 key — NOT
the full trial text (which stays in S3 to save RAM).

Usage::

    from src.ingestion.vector_store import VectorStore

    store = VectorStore()
    store.ensure_collection(dimension=384)
    store.upsert_chunks(chunks, vectors)
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any

from loguru import logger
from qdrant_client import QdrantClient
from qdrant_client.http.models import (
    Distance,
    PointStruct,
    VectorParams,
    Filter,
    FieldCondition,
    MatchValue,
    MatchAny,
)

from src.ingestion.chunker import TrialChunk


def _chunk_id(chunk: TrialChunk) -> str:
    """Deterministic ID for a chunk: nct_id + chunk_index.

    This ensures re-indexing the same trial overwrites old points
    instead of creating duplicates.
    """
    nct_id = chunk.metadata.get("nct_id", "unknown")
    idx = chunk.metadata.get("chunk_index", 0)
    namespace = uuid.UUID("12345678-1234-5678-1234-567812345678")
    return str(uuid.uuid5(namespace, f"{nct_id}:{idx}"))


@dataclass
class VectorStore:
    """Manage a Qdrant collection for clinical trial chunks."""

    host: str = "localhost"
    port: int = 6333
    collection_name: str = "clinical_trials"
    _client: QdrantClient = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._client = QdrantClient(host=self.host, port=self.port, check_compatibility=False)

    @classmethod
    def from_settings(cls, settings: Any) -> VectorStore:
        """Create from application Settings object."""
        return cls(
            host=settings.qdrant_host,
            port=settings.qdrant_port,
            collection_name=settings.qdrant_collection,
        )


    def ensure_collection(self, dimension: int) -> None:
        """Create collection if it doesn't exist.

        Args:
            dimension: Vector size (e.g. 384 for MiniLM).
        """
        collections = [c.name for c in self._client.get_collections().collections]

        if self.collection_name in collections:
            logger.info(
                "Collection '{name}' already exists.",
                name=self.collection_name,
            )
            return

        self._client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(
                size=dimension,
                distance=Distance.COSINE,
            ),
        )
        logger.info(
            "Created collection '{name}' (dim={dim}).",
            name=self.collection_name,
            dim=dimension,
        )

    def delete_collection(self) -> None:
        """Delete the collection (use with care)."""
        self._client.delete_collection(collection_name=self.collection_name)
        logger.info("Deleted collection '{name}'.", name=self.collection_name)

    def collection_info(self) -> dict[str, Any]:
        """Return basic collection stats."""
        info = self._client.get_collection(collection_name=self.collection_name)
        return {
            "name": self.collection_name,
            "points_count": info.points_count,
            "status": info.status.value,
        }


    def upsert_chunks(
        self,
        chunks: list[TrialChunk],
        vectors: list[list[float]],
        batch_size: int = 100,
    ) -> int:
        """Upsert chunk embeddings + metadata into Qdrant.

        Args:
            chunks:     List of TrialChunk objects.
            vectors:    Corresponding embedding vectors.
            batch_size: Points per upsert batch.

        Returns:
            Number of points upserted.
        """
        if len(chunks) != len(vectors):
            raise ValueError(
                f"Mismatch: {len(chunks)} chunks vs {len(vectors)} vectors."
            )

        points = []
        for chunk, vector in zip(chunks, vectors):
            point = PointStruct(
                id=_chunk_id(chunk),
                vector=vector,
                payload={
                    "text": chunk.text,
                    **chunk.metadata,
                },
            )
            points.append(point)

        total = 0
        for i in range(0, len(points), batch_size):
            batch = points[i : i + batch_size]
            self._client.upsert(
                collection_name=self.collection_name,
                points=batch,
            )
            total += len(batch)

        logger.info("Upserted {n} points to Qdrant.", n=total)
        return total


    def search(
        self,
        query_vector: list[float],
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Search for similar chunks.

        Args:
            query_vector: Embedding of the search query.
            top_k:        Number of results.
            filters:      Optional metadata filters, e.g.
                          {"status": "RECRUITING"} or
                          {"phases": ["PHASE3"]}.

        Returns:
            List of dicts with 'text', 'score', and metadata fields.
        """
        qdrant_filter = _build_filter(filters) if filters else None

        results = self._client.query_points(
        collection_name=self.collection_name,
        query=query_vector,
        limit=top_k,
        query_filter=qdrant_filter,
        with_payload=True,
    )

        return [
            {
                "text": hit.payload.get("text", ""),
                "score": hit.score,
                **{k: v for k, v in hit.payload.items() if k != "text"},
            }
            for hit in results.points
        ]


    def delete_trial(self, nct_id: str) -> None:
        """Delete all chunks belonging to a specific trial."""
        self._client.delete(
            collection_name=self.collection_name,
            points_selector=Filter(
                must=[FieldCondition(key="nct_id", match=MatchValue(value=nct_id))]
            ),
        )
        logger.info("Deleted chunks for {nct_id} from Qdrant.", nct_id=nct_id)

    def search_by_nct_id(
        self,
        nct_id: str,
        top_k: int = 10,
    ) -> list[dict[str, Any]]:
        """Retrieve all chunks for a specific NCT ID via payload filter.

        This is keyword-based retrieval — no embedding needed.
        Used for hybrid search when the query contains a specific NCT ID.

        Args:
            nct_id: The NCT identifier (e.g. "NCT01854034").
            top_k:  Max number of chunks to return.

        Returns:
            List of dicts with 'text', 'score', and metadata fields.
        """
        results, _ = self._client.scroll(
            collection_name=self.collection_name,
            scroll_filter=Filter(
                must=[FieldCondition(key="nct_id", match=MatchValue(value=nct_id))]
            ),
            limit=top_k,
            with_payload=True,
            with_vectors=False,
        )

        return [
            {
                "text": point.payload.get("text", ""),
                "score": 1.0,  # exact match gets max score
                **{k: v for k, v in point.payload.items() if k != "text"},
            }
            for point in results
        ]




def _build_filter(filters: dict[str, Any]) -> Filter:
    """Build a Qdrant Filter from a simple dict.

    Supports:
      - str values → exact match
      - list values → match any
    """
    conditions = []
    for key, value in filters.items():
        if isinstance(value, list):
            conditions.append(
                FieldCondition(key=key, match=MatchAny(any=value))
            )
        else:
            conditions.append(
                FieldCondition(key=key, match=MatchValue(value=value))
            )
    return Filter(must=conditions)
