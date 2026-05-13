"""Smoke test for S3Storage against a running MinIO instance.

Run:  python -m scripts.test_s3_storage

Requires: docker compose up -d (MinIO on localhost:9000)
"""

from src.config import get_settings
from src.ingestion.s3_storage import S3Storage

SAMPLE_STUDY = {
    "protocolSection": {
        "identificationModule": {
            "nctId": "NCT_TEST_001",
            "briefTitle": "Integration Test Study",
        },
        "statusModule": {"overallStatus": "RECRUITING"},
    },
}


def main() -> None:
    settings = get_settings()
    storage = S3Storage.from_settings(settings)

    print("=" * 60)
    print("TEST 1: Ensure bucket exists")
    print("=" * 60)
    storage.ensure_bucket()
    print(f"  Bucket '{settings.s3_bucket}' is ready.")

    print("\n" + "=" * 60)
    print("TEST 2: Upload a trial")
    print("=" * 60)
    key = storage.upload_trial("NCT_TEST_001", SAMPLE_STUDY)
    print(f"  Uploaded to: {key}")

    print("\n" + "=" * 60)
    print("TEST 3: Check existence")
    print("=" * 60)
    assert storage.trial_exists("NCT_TEST_001"), "Should exist!"
    assert not storage.trial_exists("NCT_DOES_NOT_EXIST"), "Should not exist!"
    print("  NCT_TEST_001 exists: True")
    print("  NCT_DOES_NOT_EXIST exists: False")

    print("\n" + "=" * 60)
    print("TEST 4: Download the trial")
    print("=" * 60)
    data = storage.download_trial("NCT_TEST_001")
    assert data is not None
    assert data["protocolSection"]["identificationModule"]["nctId"] == "NCT_TEST_001"
    print(f"  Downloaded NCT ID: {data['protocolSection']['identificationModule']['nctId']}")
    print(f"  Title: {data['protocolSection']['identificationModule']['briefTitle']}")

    print("\n" + "=" * 60)
    print("TEST 5: Download non-existent trial")
    print("=" * 60)
    missing = storage.download_trial("NCT_DOES_NOT_EXIST")
    assert missing is None
    print("  Result: None (correct)")

    print("\n" + "=" * 60)
    print("TEST 6: List trial IDs")
    print("=" * 60)
    ids = storage.list_trial_ids()
    print(f"  Found {len(ids)} trial(s): {ids[:5]}")
    assert "NCT_TEST_001" in ids

    print("\n" + "=" * 60)
    print("TEST 7: Batch upload")
    print("=" * 60)
    studies = []
    for i in range(3):
        study = {
            "protocolSection": {
                "identificationModule": {
                    "nctId": f"NCT_BATCH_{i:03d}",
                    "briefTitle": f"Batch Study {i}",
                },
            },
        }
        studies.append(study)
    count = storage.upload_trials(studies)
    print(f"  Uploaded {count} studies")
    assert count == 3

    print("\n" + "=" * 60)
    print("TEST 8: Cleanup test data")
    print("=" * 60)
    for nct_id in ["NCT_TEST_001", "NCT_BATCH_000", "NCT_BATCH_001", "NCT_BATCH_002"]:
        storage.delete_trial(nct_id)
    print("  Deleted test trials.")

    remaining = storage.list_trial_ids()
    for nct_id in ["NCT_TEST_001", "NCT_BATCH_000"]:
        assert nct_id not in remaining
    print("  Verified deletion.")

    print("\n✅ All S3 storage tests passed!")


if __name__ == "__main__":
    main()
