"""Upload / download trial data to S3 (MinIO).

Trials are stored as JSON files with key pattern:
    trials/{nct_id}.json

This module uses boto3 synchronously — S3 calls are fast enough for our
use case, and boto3's async story is poor.  If needed, wrap calls with
asyncio.to_thread().

Usage::

    from src.config import get_settings
    from src.ingestion.s3_storage import S3Storage

    storage = S3Storage.from_settings(get_settings())
    storage.upload_trial("NCT00000001", {"protocolSection": {...}})
    data = storage.download_trial("NCT00000001")
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import boto3
from botocore.exceptions import ClientError
from loguru import logger


def _trial_key(nct_id: str) -> str:
    """S3 object key for a trial."""
    return f"trials/{nct_id}.json"


@dataclass
class S3Storage:
    """Thin wrapper around boto3 for storing / retrieving trial JSON files."""

    bucket: str
    _client: Any = field(init=False, repr=False)

    endpoint_url: str = "http://localhost:9000"
    access_key: str = "minioadmin"
    secret_key: str = "minioadmin"
    region: str = "us-east-1"


    def __post_init__(self) -> None:
        self._client = boto3.client(
            "s3",
            endpoint_url=self.endpoint_url,
            aws_access_key_id=self.access_key,
            aws_secret_access_key=self.secret_key,
            region_name=self.region,
        )

    @classmethod
    def from_settings(cls, settings: Any) -> S3Storage:
        """Create from application Settings object."""
        return cls(
            bucket=settings.s3_bucket,
            endpoint_url=settings.s3_endpoint_url,
            access_key=settings.s3_access_key,
            secret_key=settings.s3_secret_key,
        )


    def ensure_bucket(self) -> None:
        """Create the bucket if it doesn't exist."""
        try:
            self._client.head_bucket(Bucket=self.bucket)
        except ClientError:
            self._client.create_bucket(Bucket=self.bucket)
            logger.info("Created S3 bucket: {bucket}", bucket=self.bucket)


    def upload_trial(self, nct_id: str, data: dict[str, Any]) -> str:
        """Upload a single trial as JSON.

        Args:
            nct_id: e.g. "NCT00000001"
            data:   Full study dict from the API.

        Returns:
            The S3 object key.
        """
        key = _trial_key(nct_id)
        body = json.dumps(data, ensure_ascii=False)
        self._client.put_object(
            Bucket=self.bucket,
            Key=key,
            Body=body.encode("utf-8"),
            ContentType="application/json",
        )
        return key

    def download_trial(self, nct_id: str) -> dict[str, Any] | None:
        """Download a single trial JSON.

        Returns:
            Parsed dict, or None if the key doesn't exist.
        """
        key = _trial_key(nct_id)
        try:
            resp = self._client.get_object(Bucket=self.bucket, Key=key)
            body = resp["Body"].read().decode("utf-8")
            return json.loads(body)
        except ClientError as exc:
            if exc.response["Error"]["Code"] == "NoSuchKey":
                return None
            raise

    def trial_exists(self, nct_id: str) -> bool:
        """Check whether a trial JSON exists in S3."""
        key = _trial_key(nct_id)
        try:
            self._client.head_object(Bucket=self.bucket, Key=key)
            return True
        except ClientError:
            return False


    def upload_trials(self, studies: list[dict[str, Any]]) -> int:
        """Upload a batch of studies to S3.

        Args:
            studies: List of study dicts (must contain protocolSection.identificationModule.nctId).

        Returns:
            Number of studies successfully uploaded.
        """
        uploaded = 0
        for study in studies:
            nct_id = _extract_nct_id(study)
            if not nct_id:
                logger.warning("Study missing NCT ID, skipping.")
                continue
            self.upload_trial(nct_id, study)
            uploaded += 1

        logger.info("Uploaded {n} trials to S3.", n=uploaded)
        return uploaded

    def list_trial_ids(self, max_keys: int = 10_000) -> list[str]:
        """List all stored trial NCT IDs.

        Returns:
            List of NCT IDs (without the 'trials/' prefix and '.json' suffix).
        """
        nct_ids: list[str] = []
        paginator = self._client.get_paginator("list_objects_v2")

        for page in paginator.paginate(Bucket=self.bucket, Prefix="trials/", MaxKeys=max_keys):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                if key.startswith("trials/") and key.endswith(".json"):
                    nct_id = key[len("trials/") : -len(".json")]
                    nct_ids.append(nct_id)

        return nct_ids

    def delete_trial(self, nct_id: str) -> None:
        """Delete a single trial from S3."""
        key = _trial_key(nct_id)
        self._client.delete_object(Bucket=self.bucket, Key=key)




def _extract_nct_id(study: dict[str, Any]) -> str | None:
    """Extract NCT ID from a study dict."""
    try:
        return study["protocolSection"]["identificationModule"]["nctId"]
    except (KeyError, TypeError):
        return None
