"""Generate embeddings for text chunks.

Wraps sentence-transformers with batching and token-aware chunk
size validation.

Usage::

    from src.ingestion.embedder import Embedder

    embedder = Embedder()                           # default model
    embedder = Embedder(model_name="all-MiniLM-L6-v2")

    vectors = embedder.embed_texts(["hello", "world"])

    print(embedder.max_tokens)         # e.g. 256
    print(embedder.recommended_chunk_chars)  # e.g. 500
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from loguru import logger
from sentence_transformers import SentenceTransformer


_KNOWN_MAX_TOKENS: dict[str, int] = {
    "all-MiniLM-L6-v2": 256,
    "all-MiniLM-L12-v2": 256,
    "all-mpnet-base-v2": 384,
    "paraphrase-MiniLM-L6-v2": 128,
}

_CHARS_PER_TOKEN = 4


@dataclass
class Embedder:
    """Generate dense vector embeddings using sentence-transformers.

    Attributes:
        model_name:  HuggingFace model id.
        dimension:   Embedding vector size (set automatically after load).
        max_tokens:  Maximum input tokens the model supports.
    """

    model_name: str = "all-MiniLM-L6-v2"
    batch_size: int = 64
    device: str | None = None  # None = auto (CUDA if available, else CPU)

    dimension: int = field(init=False, default=0)
    max_tokens: int = field(init=False, default=256)
    _model: SentenceTransformer = field(init=False, repr=False)

    def __post_init__(self) -> None:
        logger.info("Loading embedding model: {model}", model=self.model_name)
        self._model = SentenceTransformer(self.model_name, device=self.device)
        self.dimension = self._model.get_sentence_embedding_dimension()
        self.max_tokens = _KNOWN_MAX_TOKENS.get(
            self.model_name, getattr(self._model, "max_seq_length", 256)
        )
        logger.info(
            "Embedding model loaded: dim={dim}, max_tokens={mt}",
            dim=self.dimension,
            mt=self.max_tokens,
        )

    @property
    def recommended_chunk_chars(self) -> int:
        """Conservative character limit that fits within max_tokens.

        Uses ~0.8 * max_tokens * chars_per_token to leave headroom.
        """
        return int(self.max_tokens * _CHARS_PER_TOKEN * 0.8)


    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of texts into dense vectors.

        Args:
            texts: List of strings to embed.

        Returns:
            List of embedding vectors (each is a list of floats).
        """
        if not texts:
            return []

        embeddings = self._model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=len(texts) > self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,  # L2-normalize for cosine similarity
        )

        return embeddings.tolist()

    def embed_query(self, query: str) -> list[float]:
        """Embed a single query string.

        Convenience method for search-time embedding.
        """
        result = self.embed_texts([query])
        return result[0]
