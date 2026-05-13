"""End-to-end integration test: API → S3 → parse → chunk → embed → Qdrant → search.

Run:  python -m scripts.test_e2e_ingestion

Requires:
  - docker compose up -d (Qdrant on 6333, MinIO on 9000)
  - Internet access (ClinicalTrials.gov API)
"""

import asyncio

from src.config import get_settings
from src.ingestion.ct_api_client import ClinicalTrialsClient
from src.ingestion.s3_storage import S3Storage
from src.ingestion.parser import parse_study
from src.ingestion.chunker import chunk_trial
from src.ingestion.embedder import Embedder
from src.ingestion.vector_store import VectorStore


async def main() -> None:
    settings = get_settings()

    print("=" * 60)
    print("STEP 1: Fetch 3 diabetes studies from API")
    print("=" * 60)

    async with ClinicalTrialsClient() as client:
        page = await client.search_studies(condition="diabetes", page_size=3)

    studies = page.studies
    print(f"  Fetched {len(studies)} studies")

    print("\n" + "=" * 60)
    print("STEP 2: Upload to S3")
    print("=" * 60)

    storage = S3Storage.from_settings(settings)
    storage.ensure_bucket()
    count = storage.upload_trials(studies)
    print(f"  Uploaded {count} trials to S3")

    print("\n" + "=" * 60)
    print("STEP 3: Parse studies")
    print("=" * 60)

    parsed = []
    for study in studies:
        p = parse_study(study)
        if p:
            parsed.append(p)
            print(f"  Parsed {p.nct_id}: {len(p.text)} chars, {len(p.metadata)} metadata fields")

    print("\n" + "=" * 60)
    print("STEP 4: Chunk documents")
    print("=" * 60)

    all_chunks = []
    for trial in parsed:
        chunks = chunk_trial(trial, chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)
        all_chunks.extend(chunks)
        print(f"  {trial.nct_id}: {len(chunks)} chunks")

    print(f"  Total chunks: {len(all_chunks)}")

    print("\n" + "=" * 60)
    print("STEP 5: Generate embeddings")
    print("=" * 60)

    embedder = Embedder(model_name=settings.embedding_model)
    texts = [c.text for c in all_chunks]
    vectors = embedder.embed_texts(texts)

    print(f"  Generated {len(vectors)} vectors of dimension {len(vectors[0])}")

    print("\n" + "=" * 60)
    print("STEP 6: Upsert into Qdrant")
    print("=" * 60)

    store = VectorStore.from_settings(settings)
    store.ensure_collection(dimension=embedder.dimension)
    upserted = store.upsert_chunks(all_chunks, vectors)
    print(f"  Upserted {upserted} points")

    info = store.collection_info()
    print(f"  Collection: {info}")

    print("\n" + "=" * 60)
    print("STEP 7: Test search")
    print("=" * 60)

    query = "What drugs are used for diabetes treatment?"
    query_vec = embedder.embed_query(query)

    results = store.search(query_vector=query_vec, top_k=3)
    print(f"  Query: '{query}'")
    print(f"  Found {len(results)} results:\n")

    for i, r in enumerate(results):
        print(f"  --- Result {i+1} (score: {r['score']:.4f}) ---")
        print(f"  NCT ID: {r.get('nct_id')}")
        print(f"  Status: {r.get('status')}")
        print(f"  Text: {r['text'][:150]}...")
        print()

    print("=" * 60)
    print("STEP 8: Cleanup")
    print("=" * 60)

    for trial in parsed:
        store.delete_trial(trial.nct_id)
        storage.delete_trial(trial.nct_id)
    print("  Cleaned up test data from Qdrant and S3.")

    print("\n✅ End-to-end ingestion test passed!")


if __name__ == "__main__":
    asyncio.run(main())
