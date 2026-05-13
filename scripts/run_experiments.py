"""Run model comparison experiments for the diploma thesis.

Runs eval across 9 configurations:
  - Experiment 1: 3 embedding models (requires re-indexing)
  - Experiment 2: 3 reranker configs (off / L6 / L12)
  - Experiment 3: 3 LLM models

Usage:
    python -m scripts.run_experiments

    python -m scripts.run_experiments --experiment embeddings
    python -m scripts.run_experiments --experiment rerankers
    python -m scripts.run_experiments --experiment llms
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

from loguru import logger

from src.config import Settings
from src.evaluation.dataset import get_eval_dataset
from src.evaluation.metrics import RAGEvaluator, EvalReport



EMBEDDING_MODELS = [
    {
        "name": "all-MiniLM-L6-v2",
        "model": "all-MiniLM-L6-v2",
        "dimension": 384,
    },
    {
        "name": "bge-base-en-v1.5",
        "model": "BAAI/bge-base-en-v1.5",
        "dimension": 768,
    },
    {
        "name": "e5-base-v2",
        "model": "intfloat/e5-base-v2",
        "dimension": 768,
    },
]

RERANKER_CONFIGS = [
    {
        "name": "no-reranker",
        "use_reranker": False,
        "reranker_model": "",
    },
    {
        "name": "MiniLM-L6-v2",
        "use_reranker": True,
        "reranker_model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    },
    {
        "name": "MiniLM-L12-v2",
        "use_reranker": True,
        "reranker_model": "cross-encoder/ms-marco-MiniLM-L-12-v2",
    },
]

LLM_MODELS = [
    {
        "name": "llama-3.3-70b",
        "model": "llama-3.3-70b-versatile",
    },
    {
        "name": "gemma2-9b",
        "model": "gemma2-9b-it",
    },
    {
        "name": "llama-3.1-8b",
        "model": "llama-3.1-8b-instant",
    },
]


def _report_to_dict(report: EvalReport, config_name: str) -> dict:
    """Convert an EvalReport to a summary dict."""
    from collections import defaultdict
    cats = defaultdict(list)
    for r in report.sample_results:
        cats[r.category or "other"].append(r)

    cat_summary = {}
    for cat, rs in sorted(cats.items()):
        n = len(rs)
        cat_summary[cat] = {
            "n": n,
            "context_recall": sum(r.context_recall for r in rs) / n,
            "context_precision": sum(r.context_precision for r in rs) / n,
            "answer_relevancy": sum(r.answer_relevancy for r in rs) / n,
            "faithfulness": sum(r.faithfulness for r in rs) / n,
            "response_time_s": sum(r.response_time_s for r in rs) / n,
        }

    return {
        "config": config_name,
        "total_samples": report.total_samples,
        "avg_context_recall": report.avg_context_recall,
        "avg_context_precision": report.avg_context_precision,
        "avg_answer_relevancy": report.avg_answer_relevancy,
        "avg_faithfulness": report.avg_faithfulness,
        "avg_response_time_s": report.avg_response_time_s,
        "per_category": cat_summary,
    }


def _reindex(settings: Settings) -> None:
    """Re-create Qdrant collection and re-embed all data from S3."""
    from src.ingestion.embedder import Embedder
    from src.ingestion.vector_store import VectorStore
    from src.ingestion.s3_storage import S3Storage
    from src.ingestion.parser import parse_study
    from src.ingestion.chunker import chunk_trial, TrialChunk

    logger.info(
        "Re-indexing with model={m}, dim={d}",
        m=settings.embedding_model,
        d=settings.embedding_dimension,
    )

    vs = VectorStore.from_settings(settings)
    try:
        vs._client.delete_collection(collection_name=settings.qdrant_collection)
        logger.info("Deleted existing collection.")
    except Exception as e:
        logger.debug("Collection delete skipped: {e}", e=str(e))
    vs.ensure_collection(dimension=settings.embedding_dimension)

    embedder = Embedder(model_name=settings.embedding_model)
    storage = S3Storage.from_settings(settings)

    trial_ids = storage.list_trial_ids()
    logger.info("Found {n} trials in S3.", n=len(trial_ids))

    batch_chunks: list[TrialChunk] = []

    for i, nct_id in enumerate(trial_ids):
        if i % 100 == 0:
            logger.info("Processing {i}/{n}...", i=i, n=len(trial_ids))

        raw = storage.download_trial(nct_id)
        if not raw:
            continue

        parsed = parse_study(raw)
        chunks = chunk_trial(
            parsed,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )

        batch_chunks.extend(chunks)

        if len(batch_chunks) >= 500:
            texts = [c.text for c in batch_chunks]
            vectors = embedder.embed_texts(texts)
            vs.upsert_chunks(chunks=batch_chunks, vectors=vectors)
            batch_chunks = []

    if batch_chunks:
        texts = [c.text for c in batch_chunks]
        vectors = embedder.embed_texts(texts)
        vs.upsert_chunks(chunks=batch_chunks, vectors=vectors)

    logger.info("Re-indexing complete.")


def run_embedding_experiments(output_dir: Path) -> list[dict]:
    """Experiment 1: Compare embedding models."""
    print("\n" + "=" * 60)
    print("EXPERIMENT 1: Embedding Models")
    print("=" * 60)

    dataset = get_eval_dataset()
    results = []

    for config in EMBEDDING_MODELS:
        print(f"\n>>> Testing: {config['name']}")

        settings = Settings(
            embedding_model=config["model"],
            embedding_dimension=config["dimension"],
            use_reranker=True,
            reranker_model="cross-encoder/ms-marco-MiniLM-L-6-v2",
            llm_model="llama-3.3-70b-versatile",
        )

        _reindex(settings)

        evaluator = RAGEvaluator.from_settings(settings)
        report = evaluator.evaluate_dataset(dataset)
        evaluator.print_report(report)

        result = _report_to_dict(report, f"embed:{config['name']}")
        results.append(result)

        path = output_dir / f"embed_{config['name'].replace('/', '_')}.json"
        path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
        print(f"Saved: {path}")

    return results


def run_reranker_experiments(output_dir: Path) -> list[dict]:
    """Experiment 2: Compare reranker configurations."""
    print("\n" + "=" * 60)
    print("EXPERIMENT 2: Re-ranker Models")
    print("=" * 60)

    dataset = get_eval_dataset()
    results = []

    for config in RERANKER_CONFIGS:
        print(f"\n>>> Testing: {config['name']}")

        settings = Settings(
            use_reranker=config["use_reranker"],
            reranker_model=config["reranker_model"],
            llm_model="llama-3.3-70b-versatile",
        )

        evaluator = RAGEvaluator.from_settings(settings)
        report = evaluator.evaluate_dataset(dataset)
        evaluator.print_report(report)

        result = _report_to_dict(report, f"rerank:{config['name']}")
        results.append(result)

        path = output_dir / f"rerank_{config['name']}.json"
        path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
        print(f"Saved: {path}")

    return results


def run_llm_experiments(output_dir: Path) -> list[dict]:
    """Experiment 3: Compare LLM models."""
    print("\n" + "=" * 60)
    print("EXPERIMENT 3: LLM Models")
    print("=" * 60)

    dataset = get_eval_dataset()
    results = []

    for config in LLM_MODELS:
        print(f"\n>>> Testing: {config['name']}")

        settings = Settings(
            llm_model=config["model"],
            use_reranker=True,
            reranker_model="cross-encoder/ms-marco-MiniLM-L-6-v2",
        )

        evaluator = RAGEvaluator.from_settings(settings)
        report = evaluator.evaluate_dataset(dataset)
        evaluator.print_report(report)

        result = _report_to_dict(report, f"llm:{config['name']}")
        results.append(result)

        path = output_dir / f"llm_{config['name']}.json"
        path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
        print(f"Saved: {path}")

    return results


def print_comparison_table(results: list[dict], title: str) -> None:
    """Print a formatted comparison table."""
    print(f"\n{'=' * 75}")
    print(f"  {title}")
    print(f"{'=' * 75}")
    print(f"  {'Config':<25} {'Recall':>7} {'Precis':>7} {'Relev':>7} "
          f"{'Faith':>7} {'Time':>7}")
    print(f"  {'─' * 62}")

    for r in results:
        print(
            f"  {r['config']:<25} "
            f"{r['avg_context_recall']:>7.3f} "
            f"{r['avg_context_precision']:>7.3f} "
            f"{r['avg_answer_relevancy']:>7.3f} "
            f"{r['avg_faithfulness']:>7.3f} "
            f"{r['avg_response_time_s']:>6.1f}s"
        )

    print(f"{'=' * 75}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RAG experiments")
    parser.add_argument(
        "--experiment",
        choices=["embeddings", "rerankers", "llms", "all"],
        default="all",
        help="Which experiment to run (default: all)",
    )
    args = parser.parse_args()

    output_dir = Path("experiment_results")
    output_dir.mkdir(exist_ok=True)

    all_results = {}
    start = time.time()

    if args.experiment in ("embeddings", "all"):
        results = run_embedding_experiments(output_dir)
        all_results["embeddings"] = results
        print_comparison_table(results, "Embedding Models Comparison")

    if args.experiment in ("rerankers", "all"):
        results = run_reranker_experiments(output_dir)
        all_results["rerankers"] = results
        print_comparison_table(results, "Re-ranker Comparison")

    if args.experiment in ("llms", "all"):
        results = run_llm_experiments(output_dir)
        all_results["llms"] = results
        print_comparison_table(results, "LLM Models Comparison")

    elapsed = time.time() - start
    print(f"\nTotal experiment time: {elapsed / 60:.1f} minutes")

    combined_path = output_dir / "all_experiments.json"
    combined_path.write_text(json.dumps(all_results, indent=2, ensure_ascii=False))
    print(f"All results saved to {combined_path}")


if __name__ == "__main__":
    main()
