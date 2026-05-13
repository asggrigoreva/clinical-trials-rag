"""Seed specific trials by NCT ID for evaluation.

Fetches individual studies from ClinicalTrials.gov API
and indexes them into the pipeline (S3 + Qdrant).

Usage:
    python -m scripts.seed_eval_trials
"""

import asyncio
from loguru import logger

from src.config import get_settings
from src.ingestion.ct_api_client import ClinicalTrialsClient
from src.ingestion.embedder import Embedder
from src.ingestion.vector_store import VectorStore
from src.ingestion.s3_storage import S3Storage
from src.ingestion.parser import parse_study
from src.ingestion.chunker import chunk_trial

EVAL_NCT_IDS = [
    "NCT01854034",
    "NCT02321293",
    "NCT05364073",
    "NCT06225804",
]


async def main() -> None:
    settings = get_settings()
    client = ClinicalTrialsClient()
    embedder = Embedder(model_name=settings.embedding_model)
    vs = VectorStore.from_settings(settings)
    vs.ensure_collection(dimension=settings.embedding_dimension)
    storage = S3Storage.from_settings(settings)

    loaded = 0
    for nct_id in EVAL_NCT_IDS:
        logger.info("Fetching {nct_id}...", nct_id=nct_id)
        try:
            study = await client.get_study(nct_id)
        except Exception as e:
            logger.error("Failed to fetch {nct_id}: {err}", nct_id=nct_id, err=str(e))
            continue

        if not study:
            logger.warning("Study {nct_id} not found.", nct_id=nct_id)
            continue

        storage.upload_trial(nct_id, study)

        parsed = parse_study(study)
        if not parsed:
            logger.warning("Could not parse {nct_id}.", nct_id=nct_id)
            continue

        chunks = chunk_trial(
            parsed,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )

        texts = [c.text for c in chunks]
        vectors = embedder.embed_texts(texts)
        vs.upsert_chunks(chunks=chunks, vectors=vectors)

        loaded += 1
        logger.info(
            "Indexed {nct_id}: {n} chunks.",
            nct_id=nct_id,
            n=len(chunks),
        )

    logger.info("Loaded {n}/{total} eval trials.", n=loaded, total=len(EVAL_NCT_IDS))
    for nct_id in EVAL_NCT_IDS:
        results = vs.search_by_nct_id(nct_id)
        logger.info(
            "  {nct_id}: {n} chunks in Qdrant",
            nct_id=nct_id,
            n=len(results),
        )


if __name__ == "__main__":
    asyncio.run(main())
