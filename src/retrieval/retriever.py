"""Retriever: hybrid search (dense + keyword) + optional re-ranking.

Sits between the user query and the RAG chain.  Embeds the query,
searches Qdrant, optionally re-ranks with a cross-encoder, and
formats context for the LLM.

Hybrid search strategy:
  - If query contains NCT IDs → fetch those via payload filter (keyword)
  - Always run dense (vector) search
  - Merge results, deduplicate, re-rank if available

Two-stage retrieval (when reranker is enabled):
  1. Bi-encoder retrieves top_k * 4 candidates (fast, approximate)
  2. Cross-encoder re-ranks and returns top_k results (slow, precise)

Usage::

    retriever = Retriever.from_settings(get_settings())
    results = retriever.retrieve("What Phase 3 trials target EGFR?", top_k=5)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from loguru import logger

from src.config import Settings, get_settings
from src.ingestion.embedder import Embedder
from src.ingestion.s3_storage import S3Storage
from src.ingestion.vector_store import VectorStore

_NCT_ID_RE = re.compile(r"NCT\d{7,8}", re.IGNORECASE)


@dataclass
class RetrievalResult:
    """A single retrieval result with text, score, and metadata."""

    text: str
    score: float
    nct_id: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Retriever:
    """Retrieve relevant trial chunks for a query."""

    embedder: Embedder
    vector_store: VectorStore
    storage: S3Storage | None = None
    reranker: Any | None = None  # Optional Reranker instance
    rerank_candidates_multiplier: int = 4  # fetch top_k * N for reranking

    @classmethod
    def from_settings(
        cls,
        settings: Settings | None = None,
        *,
        use_reranker: bool | None = None,
    ) -> Retriever:
        s = settings or get_settings()
        should_rerank = use_reranker if use_reranker is not None else s.use_reranker

        reranker = None
        if should_rerank:
            try:
                from src.retrieval.reranker import Reranker

                reranker = Reranker(model_name=s.reranker_model)
                logger.info("Re-ranker enabled: {m}", m=s.reranker_model)
            except Exception as e:
                logger.warning("Re-ranker not available: {err}", err=str(e))

        return cls(
            embedder=Embedder(model_name=s.embedding_model),
            vector_store=VectorStore.from_settings(s),
            storage=S3Storage.from_settings(s),
            reranker=reranker,
        )

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievalResult]:
        """Retrieve the most relevant chunks for a query.

        Uses hybrid search:
          1. Extract NCT IDs from query → fetch via payload filter (keyword)
          2. Run dense (vector) search for semantic matches
          3. Merge and deduplicate
          4. Re-rank if cross-encoder is available

        Args:
            query:   User's question.
            top_k:   Number of final results.
            filters: Optional metadata filters (e.g. {"status": "RECRUITING"}).

        Returns:
            List of RetrievalResult, sorted by relevance.
        """
        fetch_k = top_k * self.rerank_candidates_multiplier if self.reranker else top_k

        results: list[RetrievalResult] = []
        seen_keys: set[str] = set()  # (nct_id, text[:50]) for dedup

        nct_ids = _NCT_ID_RE.findall(query)
        if nct_ids:
            for nct_id in nct_ids:
                nct_id_upper = nct_id.upper()
                keyword_results = self.vector_store.search_by_nct_id(
                    nct_id=nct_id_upper, top_k=fetch_k,
                )
                for r in keyword_results:
                    key = (r.get("nct_id", ""), r.get("text", "")[:50])
                    if key not in seen_keys:
                        seen_keys.add(key)
                        results.append(
                            RetrievalResult(
                                text=r.get("text", ""),
                                score=r.get("score", 1.0),
                                nct_id=r.get("nct_id", ""),
                                metadata={k: v for k, v in r.items() if k not in ("text", "score")},
                            )
                        )

            logger.debug(
                "Keyword search found {n} chunks for NCT IDs: {ids}",
                n=len(results),
                ids=nct_ids,
            )

        query_vector = self.embedder.embed_query(query)

        raw_results = self.vector_store.search(
            query_vector=query_vector,
            top_k=fetch_k,
            filters=filters,
        )

        for r in raw_results:
            key = (r.get("nct_id", ""), r.get("text", "")[:50])
            if key not in seen_keys:
                seen_keys.add(key)
                results.append(
                    RetrievalResult(
                        text=r.get("text", ""),
                        score=r.get("score", 0.0),
                        nct_id=r.get("nct_id", ""),
                        metadata={k: v for k, v in r.items() if k not in ("text", "score")},
                    )
                )

        logger.debug(
            "Hybrid search: {n} total candidates for query: '{q}'",
            n=len(results),
            q=query[:80],
        )

        if self.reranker and results:
            results = self.reranker.rerank(query, results, top_n=top_k)
            logger.debug(
                "Re-ranked to {n} results. Top score: {s:.4f}",
                n=len(results),
                s=results[0].score if results else 0,
            )

        return results[:top_k]

    def retrieve_with_context(
        self,
        query: str,
        *,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> str:
        """Retrieve and format context string for the LLM.

        Returns a single string with numbered sources, ready to be
        injected into a prompt.
        """
        results = self.retrieve(query, top_k=top_k, filters=filters)

        if not results:
            return "No relevant clinical trials found."

        parts = []
        for i, r in enumerate(results, 1):
            status = r.metadata.get("status", "")
            phases = r.metadata.get("phases", [])
            phase_str = ", ".join(phases) if phases else "N/A"

            parts.append(
                f"[Source {i}] NCT ID: {r.nct_id} | Status: {status} | Phase: {phase_str}\n"
                f"{r.text}"
            )

        return "\n\n---\n\n".join(parts)
