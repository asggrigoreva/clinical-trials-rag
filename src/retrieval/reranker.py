"""Cross-encoder re-ranking of retrieval results.

After the bi-encoder (sentence-transformers) retrieves top-K candidates
from Qdrant, the cross-encoder scores each (query, document) pair more
accurately. This is slower but significantly improves precision.

The bi-encoder embeds query and documents independently — it's fast but
approximate. The cross-encoder processes query + document together as a
single input, capturing token-level interactions. The trade-off: we run
the cross-encoder only on top-K candidates (e.g. 20), not the full database.

Usage::

    reranker = Reranker()
    reranked = reranker.rerank(query="EGFR trials", results=results, top_n=5)
"""

from __future__ import annotations

from dataclasses import dataclass, field

from loguru import logger
from sentence_transformers import CrossEncoder

from src.retrieval.retriever import RetrievalResult


DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@dataclass
class Reranker:
    """Re-rank retrieval results using a cross-encoder model.

    Typical flow:
      1. Retriever returns top_k=20 candidates (fast, approximate)
      2. Reranker re-scores and returns top_n=5 (slow, precise)
    """

    model_name: str = DEFAULT_RERANKER_MODEL
    device: str | None = None  # None = auto
    _model: CrossEncoder = field(init=False, repr=False)

    def __post_init__(self) -> None:
        logger.info("Loading reranker model: {model}", model=self.model_name)
        self._model = CrossEncoder(self.model_name, device=self.device)
        logger.info("Reranker model loaded.")

    def rerank(
        self,
        query: str,
        results: list[RetrievalResult],
        *,
        top_n: int = 5,
    ) -> list[RetrievalResult]:
        """Re-rank retrieval results by cross-encoder relevance.

        Args:
            query:   The user's search query.
            results: Candidate results from the bi-encoder retriever.
            top_n:   Number of top results to return after re-ranking.

        Returns:
            Re-ranked list of RetrievalResult, sorted by cross-encoder score.
        """
        if not results:
            return []

        if len(results) <= 1:
            return results

        pairs = [(query, r.text) for r in results]

        scores = self._model.predict(pairs)

        scored = list(zip(results, scores))
        scored.sort(key=lambda x: x[1], reverse=True)

        reranked = []
        for result, score in scored[:top_n]:
            reranked.append(
                RetrievalResult(
                    text=result.text,
                    score=float(score),  # replace bi-encoder score with cross-encoder score
                    nct_id=result.nct_id,
                    metadata=result.metadata,
                )
            )

        logger.debug(
            "Reranked {n} → {top_n} results. Top score: {top:.4f}",
            n=len(results),
            top_n=len(reranked),
            top=reranked[0].score if reranked else 0,
        )

        return reranked
