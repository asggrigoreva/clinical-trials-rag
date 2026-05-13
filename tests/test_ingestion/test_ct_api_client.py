"""Unit tests for ClinicalTrialsClient (no real HTTP calls)."""

from __future__ import annotations

from datetime import date
from unittest.mock import AsyncMock, patch

import pytest

from src.ingestion.ct_api_client import (
    ClinicalTrialsClient,
    StudiesPage,
    _extract_last_update_date,
    _extract_nct_id,
)



SAMPLE_STUDY = {
    "protocolSection": {
        "identificationModule": {
            "nctId": "NCT00000001",
            "briefTitle": "Test Study Title",
        },
        "statusModule": {
            "overallStatus": "RECRUITING",
            "lastUpdatePostDateStruct": {"date": "2025-03-15"},
        },
        "designModule": {
            "phases": ["PHASE3"],
        },
        "conditionsModule": {
            "conditions": ["Diabetes Mellitus"],
        },
    },
    "hasResults": False,
}

SAMPLE_RESPONSE = {
    "studies": [SAMPLE_STUDY],
    "totalCount": 42,
    "nextPageToken": "abc123",
}

SAMPLE_RESPONSE_LAST_PAGE = {
    "studies": [SAMPLE_STUDY],
    "totalCount": 42,
}




class TestExtractHelpers:
    def test_extract_nct_id(self) -> None:
        assert _extract_nct_id(SAMPLE_STUDY) == "NCT00000001"

    def test_extract_nct_id_missing(self) -> None:
        assert _extract_nct_id({}) is None

    def test_extract_last_update_date(self) -> None:
        result = _extract_last_update_date(SAMPLE_STUDY)
        assert result == date(2025, 3, 15)

    def test_extract_last_update_date_missing(self) -> None:
        assert _extract_last_update_date({}) is None

    def test_extract_last_update_date_bad_format(self) -> None:
        study = {
            "protocolSection": {
                "statusModule": {
                    "lastUpdatePostDateStruct": {"date": "not-a-date"},
                },
            },
        }
        assert _extract_last_update_date(study) is None




class TestClinicalTrialsClient:
    @pytest.fixture
    def mock_get(self) -> AsyncMock:
        """Patch _get method on the client."""
        return AsyncMock()

    @pytest.fixture
    async def client(self, mock_get: AsyncMock) -> ClinicalTrialsClient:
        c = ClinicalTrialsClient()
        c._get = mock_get  # type: ignore[assignment]
        return c

    @pytest.mark.asyncio
    async def test_search_studies_basic(self, client: ClinicalTrialsClient, mock_get: AsyncMock) -> None:
        mock_get.return_value = SAMPLE_RESPONSE

        page = await client.search_studies(condition="diabetes", page_size=10)

        assert isinstance(page, StudiesPage)
        assert len(page.studies) == 1
        assert page.total_count == 42
        assert page.next_page_token == "abc123"

        call_args = mock_get.call_args
        params = call_args[1]["params"] if "params" in call_args[1] else call_args[0][1]
        assert params["query.cond"] == "diabetes"
        assert params["pageSize"] == 10

    @pytest.mark.asyncio
    async def test_search_studies_with_filters(self, client: ClinicalTrialsClient, mock_get: AsyncMock) -> None:
        mock_get.return_value = SAMPLE_RESPONSE

        await client.search_studies(
            condition="cancer",
            overall_status=["RECRUITING", "COMPLETED"],
            phase=["PHASE2", "PHASE3"],
        )

        call_args = mock_get.call_args
        params = call_args[1]["params"] if "params" in call_args[1] else call_args[0][1]
        assert params["filter.overallStatus"] == "RECRUITING,COMPLETED"
        assert params["filter.advanced"] == "AREA[Phase](PHASE2 OR PHASE3)"

    @pytest.mark.asyncio
    async def test_search_studies_with_page_token(self, client: ClinicalTrialsClient, mock_get: AsyncMock) -> None:
        mock_get.return_value = SAMPLE_RESPONSE_LAST_PAGE

        page = await client.search_studies(page_token="xyz789")

        call_args = mock_get.call_args
        params = call_args[1]["params"] if "params" in call_args[1] else call_args[0][1]
        assert params["pageToken"] == "xyz789"
        assert page.next_page_token is None

    @pytest.mark.asyncio
    async def test_get_study(self, client: ClinicalTrialsClient, mock_get: AsyncMock) -> None:
        mock_get.return_value = SAMPLE_STUDY

        study = await client.get_study("NCT00000001")

        assert study["protocolSection"]["identificationModule"]["nctId"] == "NCT00000001"
        mock_get.assert_called_once_with("/studies/NCT00000001")

    @pytest.mark.asyncio
    async def test_fetch_all_studies_pagination(self, client: ClinicalTrialsClient, mock_get: AsyncMock) -> None:
        """Test that fetch_all_studies iterates pages correctly."""
        mock_get.side_effect = [
            SAMPLE_RESPONSE,           # page 1 → has nextPageToken
            SAMPLE_RESPONSE_LAST_PAGE,  # page 2 → no nextPageToken
        ]

        studies = await client.fetch_all_studies(page_size=1, delay=0)

        assert len(studies) == 2
        assert mock_get.call_count == 2

    @pytest.mark.asyncio
    async def test_fetch_all_studies_max_pages(self, client: ClinicalTrialsClient, mock_get: AsyncMock) -> None:
        """Test that max_pages stops pagination early."""
        mock_get.return_value = SAMPLE_RESPONSE  # always has next token

        studies = await client.fetch_all_studies(page_size=1, max_pages=1, delay=0)

        assert len(studies) == 1
        assert mock_get.call_count == 1

    @pytest.mark.asyncio
    async def test_fetch_recent_updates_stops_on_old_study(
        self, client: ClinicalTrialsClient, mock_get: AsyncMock
    ) -> None:
        """Test that fetch_recent_updates stops when it finds an old study."""
        old_study = {
            "protocolSection": {
                "identificationModule": {"nctId": "NCT00000002"},
                "statusModule": {
                    "overallStatus": "COMPLETED",
                    "lastUpdatePostDateStruct": {"date": "2020-01-01"},
                },
            },
        }
        mock_get.return_value = {
            "studies": [SAMPLE_STUDY, old_study],
            "totalCount": 100,
            "nextPageToken": "more",
        }

        studies = await client.fetch_recent_updates(since=date(2024, 1, 1), delay=0)

        assert len(studies) == 1
        assert _extract_nct_id(studies[0]) == "NCT00000001"
