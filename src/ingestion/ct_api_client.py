"""Async client for ClinicalTrials.gov API v2.

API docs: https://clinicaltrials.gov/data-api/api
No API key required.  Rate-limit: be reasonable (a few req/s).

Uses curl_cffi instead of httpx because clinicaltrials.gov blocks
requests based on TLS fingerprinting.  curl_cffi impersonates a real
browser TLS stack, which avoids 403 errors.

Main endpoints used:
  GET /api/v2/studies          – search / list studies (cursor pagination)
  GET /api/v2/studies/{nctId}  – single study by NCT ID
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from curl_cffi.requests import AsyncSession
from loguru import logger
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

BASE_URL = "https://clinicaltrials.gov/api/v2"

DEFAULT_FIELDS: list[str] | None = None

MAX_PAGE_SIZE = 1000


@dataclass
class StudiesPage:
    """One page of results from the /studies endpoint."""

    studies: list[dict[str, Any]]
    total_count: int | None
    next_page_token: str | None


def _is_retryable(exc: BaseException) -> bool:
    """Decide whether an exception warrants a retry."""
    from curl_cffi.requests.errors import RequestsError

    if isinstance(exc, RequestsError):
        return True
    if isinstance(exc, ConnectionError | TimeoutError | OSError):
        return True
    return False


@dataclass
class ClinicalTrialsClient:
    """Async HTTP client for ClinicalTrials.gov API v2.

    Uses curl_cffi to bypass TLS fingerprinting protections.

    Usage::

        async with ClinicalTrialsClient() as client:
            page = await client.search_studies(condition="lung cancer", page_size=10)
            study = await client.get_study("NCT04852770")
    """

    base_url: str = BASE_URL
    timeout: float = 30.0
    _session: AsyncSession = field(init=False, repr=False)


    def __post_init__(self) -> None:
        self._session = AsyncSession(
            impersonate="chrome",
            timeout=self.timeout,
            headers={"Accept": "application/json"},
        )

    async def close(self) -> None:
        await self._session.close()

    async def __aenter__(self) -> ClinicalTrialsClient:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()


    @retry(
        retry=retry_if_exception(_is_retryable),
        wait=wait_exponential(multiplier=1, min=1, max=30),
        stop=stop_after_attempt(5),
        reraise=True,
    )
    async def _get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Make a GET request with retry logic."""
        url = f"{self.base_url}{path}"
        resp = await self._session.get(url, params=params)
        resp.raise_for_status()
        return resp.json()


    async def search_studies(
        self,
        *,
        condition: str | None = None,
        intervention: str | None = None,
        term: str | None = None,
        sponsor: str | None = None,
        overall_status: list[str] | None = None,
        phase: list[str] | None = None,
        advanced_filter: str | None = None,
        sort: str | None = None,
        fields: list[str] | None = DEFAULT_FIELDS,
        page_size: int = MAX_PAGE_SIZE,
        page_token: str | None = None,
        count_total: bool = True,
    ) -> StudiesPage:
        """Search studies with query filters and pagination.

        Args:
            condition:      Disease or condition (e.g. "breast cancer").
            intervention:   Drug / device (e.g. "pembrolizumab").
            term:           Free-text across all fields.
            sponsor:        Sponsor name.
            overall_status: List of statuses, e.g. ["RECRUITING", "COMPLETED"].
            phase:          List of phases, e.g. ["PHASE3"].
            sort:           Sort expression, e.g. "LastUpdatePostDate:desc".
            fields:         Restrict returned fields (None = all).
            page_size:      Results per page (max 1000).
            page_token:     Cursor from a previous response.
            count_total:    Ask API to include totalCount.

        Returns:
            StudiesPage with studies list, optional total count, and next page token.
        """
        params: dict[str, Any] = {
            "format": "json",
            "pageSize": min(page_size, MAX_PAGE_SIZE),
        }

        if condition:
            params["query.cond"] = condition
        if intervention:
            params["query.intr"] = intervention
        if term:
            params["query.term"] = term
        if sponsor:
            params["query.spons"] = sponsor

        if overall_status:
            params["filter.overallStatus"] = ",".join(overall_status)

        if advanced_filter:
            if "filter.advanced" in params:
                params["filter.advanced"] += f" AND {advanced_filter}"
            else:
                params["filter.advanced"] = advanced_filter

        if phase:
            if len(phase) == 1:
                phase_expr = f"AREA[Phase]{phase[0]}"
            else:
                inner = " OR ".join(phase)
                phase_expr = f"AREA[Phase]({inner})"
            if "filter.advanced" in params:
                params["filter.advanced"] += f" AND {phase_expr}"
            else:
                params["filter.advanced"] = phase_expr

        if sort:
            params["sort"] = sort

        if fields:
            params["fields"] = ",".join(fields)

        if page_token:
            params["pageToken"] = page_token
        if count_total:
            params["countTotal"] = "true"

        data = await self._get("/studies", params=params)

        return StudiesPage(
            studies=data.get("studies", []),
            total_count=data.get("totalCount"),
            next_page_token=data.get("nextPageToken"),
        )

    async def get_study(self, nct_id: str) -> dict[str, Any]:
        """Fetch a single study by its NCT identifier.

        Args:
            nct_id: e.g. "NCT04852770"

        Returns:
            Full study JSON as dict.
        """
        data = await self._get(f"/studies/{nct_id}")
        return data

    async def fetch_all_studies(
        self,
        *,
        page_size: int = MAX_PAGE_SIZE,
        max_pages: int | None = None,
        delay: float = 0.25,
        **search_kwargs: Any,
    ) -> list[dict[str, Any]]:
        """Iterate through all pages and collect studies.

        This is a convenience wrapper around :meth:`search_studies`
        that handles cursor-based pagination automatically.

        Args:
            page_size:     Results per page.
            max_pages:     Safety cap (None = no limit).
            delay:         Seconds to sleep between pages (be nice to the API).
            **search_kwargs: Forwarded to :meth:`search_studies`.

        Returns:
            Flat list of all studies fetched.
        """
        all_studies: list[dict[str, Any]] = []
        page_token: str | None = None
        page_num = 0

        while True:
            page = await self.search_studies(
                page_size=page_size,
                page_token=page_token,
                **search_kwargs,
            )
            all_studies.extend(page.studies)
            page_num += 1

            total_info = f"/{page.total_count}" if page.total_count else ""
            logger.info(
                "Page {page}: fetched {n} studies (total collected: {total}{total_info})",
                page=page_num,
                n=len(page.studies),
                total=len(all_studies),
                total_info=total_info,
            )

            if not page.next_page_token:
                break
            if max_pages and page_num >= max_pages:
                logger.info("Reached max_pages={max_pages}, stopping.", max_pages=max_pages)
                break

            page_token = page.next_page_token
            await asyncio.sleep(delay)

        return all_studies

    async def fetch_recent_updates(
        self,
        *,
        since: date,
        page_size: int = MAX_PAGE_SIZE,
        max_pages: int | None = None,
        delay: float = 0.25,
    ) -> list[dict[str, Any]]:
        """Fetch studies updated after a given date.

        Uses sort=LastUpdatePostDate:desc so newest come first.

        Args:
            since: Only include studies updated on or after this date.
            page_size: Results per page.
            max_pages: Safety cap.
            delay: Seconds between pages.

        Returns:
            List of studies updated since the given date.
        """
        all_studies: list[dict[str, Any]] = []
        page_token: str | None = None
        page_num = 0

        while True:
            page = await self.search_studies(
                sort="LastUpdatePostDate:desc",
                page_size=page_size,
                page_token=page_token,
            )

            for study in page.studies:
                last_update = _extract_last_update_date(study)
                if last_update and last_update < since:
                    logger.info(
                        "Reached study older than {since}, stopping.",
                        since=since,
                    )
                    return all_studies
                all_studies.append(study)

            page_num += 1
            logger.info(
                "Recent updates page {page}: collected {total} studies so far.",
                page=page_num,
                total=len(all_studies),
            )

            if not page.next_page_token:
                break
            if max_pages and page_num >= max_pages:
                break

            page_token = page.next_page_token
            await asyncio.sleep(delay)

        return all_studies




def _extract_last_update_date(study: dict[str, Any]) -> date | None:
    """Extract lastUpdatePostDate from a study dict.

    The field lives at:
      protocolSection -> statusModule -> lastUpdatePostDateStruct -> date
    Format: "YYYY-MM-DD"
    """
    try:
        date_str = (
            study["protocolSection"]["statusModule"]["lastUpdatePostDateStruct"]["date"]
        )
        return date.fromisoformat(date_str)
    except (KeyError, TypeError, ValueError):
        return None


def _extract_nct_id(study: dict[str, Any]) -> str | None:
    """Extract NCT ID from a study dict."""
    try:
        return study["protocolSection"]["identificationModule"]["nctId"]
    except (KeyError, TypeError):
        return None
