"""Unit tests for S3Storage (no real S3 calls)."""

from __future__ import annotations

import json
from io import BytesIO
from unittest.mock import MagicMock, patch

import pytest

from src.ingestion.s3_storage import S3Storage, _trial_key



SAMPLE_STUDY = {
    "protocolSection": {
        "identificationModule": {
            "nctId": "NCT00000001",
            "briefTitle": "Test Study",
        },
        "statusModule": {"overallStatus": "RECRUITING"},
    },
}


@pytest.fixture
def storage() -> S3Storage:
    """Create S3Storage with a mocked boto3 client."""
    with patch("src.ingestion.s3_storage.boto3") as mock_boto3:
        mock_client = MagicMock()
        mock_boto3.client.return_value = mock_client
        s = S3Storage(bucket="test-bucket")
        s._client = mock_client
        return s




class TestTrialKey:
    def test_key_format(self) -> None:
        assert _trial_key("NCT00000001") == "trials/NCT00000001.json"

    def test_key_preserves_id(self) -> None:
        assert _trial_key("NCT12345678") == "trials/NCT12345678.json"


class TestUpload:
    def test_upload_trial(self, storage: S3Storage) -> None:
        key = storage.upload_trial("NCT00000001", SAMPLE_STUDY)

        assert key == "trials/NCT00000001.json"
        storage._client.put_object.assert_called_once()
        call_kwargs = storage._client.put_object.call_args[1]
        assert call_kwargs["Bucket"] == "test-bucket"
        assert call_kwargs["Key"] == "trials/NCT00000001.json"

        body = call_kwargs["Body"].decode("utf-8")
        parsed = json.loads(body)
        assert parsed["protocolSection"]["identificationModule"]["nctId"] == "NCT00000001"

    def test_upload_trials_batch(self, storage: S3Storage) -> None:
        studies = [SAMPLE_STUDY, SAMPLE_STUDY]
        count = storage.upload_trials(studies)

        assert count == 2
        assert storage._client.put_object.call_count == 2

    def test_upload_trials_skips_missing_nct_id(self, storage: S3Storage) -> None:
        bad_study = {"protocolSection": {}}
        count = storage.upload_trials([SAMPLE_STUDY, bad_study])

        assert count == 1
        assert storage._client.put_object.call_count == 1


class TestDownload:
    def test_download_trial(self, storage: S3Storage) -> None:
        body_bytes = json.dumps(SAMPLE_STUDY).encode("utf-8")
        storage._client.get_object.return_value = {
            "Body": BytesIO(body_bytes),
        }

        result = storage.download_trial("NCT00000001")

        assert result is not None
        assert result["protocolSection"]["identificationModule"]["nctId"] == "NCT00000001"

    def test_download_trial_not_found(self, storage: S3Storage) -> None:
        from botocore.exceptions import ClientError

        storage._client.get_object.side_effect = ClientError(
            {"Error": {"Code": "NoSuchKey", "Message": "Not found"}},
            "GetObject",
        )

        result = storage.download_trial("NCT99999999")
        assert result is None


class TestExists:
    def test_trial_exists_true(self, storage: S3Storage) -> None:
        storage._client.head_object.return_value = {}
        assert storage.trial_exists("NCT00000001") is True

    def test_trial_exists_false(self, storage: S3Storage) -> None:
        from botocore.exceptions import ClientError

        storage._client.head_object.side_effect = ClientError(
            {"Error": {"Code": "404", "Message": "Not Found"}},
            "HeadObject",
        )
        assert storage.trial_exists("NCT00000001") is False


class TestListTrialIds:
    def test_list_trial_ids(self, storage: S3Storage) -> None:
        mock_paginator = MagicMock()
        mock_paginator.paginate.return_value = [
            {
                "Contents": [
                    {"Key": "trials/NCT00000001.json"},
                    {"Key": "trials/NCT00000002.json"},
                ]
            },
        ]
        storage._client.get_paginator.return_value = mock_paginator

        ids = storage.list_trial_ids()

        assert ids == ["NCT00000001", "NCT00000002"]

    def test_list_trial_ids_empty(self, storage: S3Storage) -> None:
        mock_paginator = MagicMock()
        mock_paginator.paginate.return_value = [{}]
        storage._client.get_paginator.return_value = mock_paginator

        ids = storage.list_trial_ids()
        assert ids == []
