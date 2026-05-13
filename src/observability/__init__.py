"""Application metrics exported via Prometheus.

Exposes an HTTP endpoint on port 8000 for Prometheus to scrape.
Tracks: request counts, latencies, retrieval scores, errors.

Usage::

    from src.observability.metrics import start_metrics_server, track_request

    start_metrics_server()  # call once at startup
    with track_request("ask"):
        answer = chain.ask(question)
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Generator

from prometheus_client import (
    Counter,
    Histogram,
    Gauge,
    start_http_server,
)
from loguru import logger


REQUESTS_TOTAL = Counter(
    "rag_requests_total",
    "Total number of RAG requests",
    ["type"],  # "ask", "retrieve", "rerank"
)

ERRORS_TOTAL = Counter(
    "rag_errors_total",
    "Total number of errors",
    ["type"],  # "retrieval", "llm", "rerank"
)


REQUEST_DURATION = Histogram(
    "rag_request_duration_seconds",
    "Request duration in seconds",
    ["type"],  # "ask", "retrieve", "rerank", "embed_query", "llm_generate"
    buckets=[0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0],
)

RETRIEVAL_SCORE = Histogram(
    "rag_retrieval_top_score",
    "Top retrieval score per query",
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)

CHUNKS_RETRIEVED = Histogram(
    "rag_chunks_retrieved",
    "Number of chunks retrieved per query",
    buckets=[1, 2, 3, 5, 10, 20, 50],
)

ANSWER_LENGTH = Histogram(
    "rag_answer_length_chars",
    "Generated answer length in characters",
    buckets=[100, 250, 500, 1000, 2000, 4000],
)


ACTIVE_USERS = Gauge(
    "rag_active_users",
    "Number of users with active conversations",
)

QDRANT_POINTS = Gauge(
    "rag_qdrant_points_total",
    "Total points in Qdrant collection",
)




def start_metrics_server(port: int = 8000) -> None:
    """Start the Prometheus metrics HTTP server."""
    start_http_server(port)
    logger.info("Prometheus metrics server started on port {port}", port=port)


@contextmanager
def track_duration(metric_type: str) -> Generator[None, None, None]:
    """Context manager to track request duration."""
    start = time.time()
    try:
        yield
    finally:
        elapsed = time.time() - start
        REQUEST_DURATION.labels(type=metric_type).observe(elapsed)


def record_request(request_type: str) -> None:
    """Increment request counter."""
    REQUESTS_TOTAL.labels(type=request_type).inc()


def record_error(error_type: str) -> None:
    """Increment error counter."""
    ERRORS_TOTAL.labels(type=error_type).inc()


def record_retrieval(top_score: float, num_chunks: int) -> None:
    """Record retrieval metrics."""
    RETRIEVAL_SCORE.observe(top_score)
    CHUNKS_RETRIEVED.observe(num_chunks)


def record_answer(length: int) -> None:
    """Record answer generation metrics."""
    ANSWER_LENGTH.observe(length)


def setup_observability(settings: object | None = None) -> None:
    """Initialize all observability: metrics server + structured logging.

    Call once at application startup.
    """
    from src.observability.logging import setup_logging

    log_level = getattr(settings, "log_level", "INFO") if settings else "INFO"
    setup_logging(level=log_level)

    try:
        start_metrics_server(port=8000)
    except Exception as e:
        logger.warning("Could not start metrics server: {err}", err=str(e))
