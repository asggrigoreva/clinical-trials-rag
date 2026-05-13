"""Smoke test for ClinicalTrialsClient.

Run:  python -m scripts.test_api_client
"""

import asyncio
import json
from datetime import date, timedelta

from src.ingestion.ct_api_client import ClinicalTrialsClient, _extract_nct_id, _extract_last_update_date


async def main() -> None:
    async with ClinicalTrialsClient() as client:

        print("=" * 60)
        print("TEST 1: Search for 'diabetes' studies (first 3)")
        print("=" * 60)

        page = await client.search_studies(condition="diabetes", page_size=3)
        print(f"  Total count: {page.total_count}")
        print(f"  Studies returned: {len(page.studies)}")
        print(f"  Next page token: {page.next_page_token is not None}")

        for study in page.studies:
            nct_id = _extract_nct_id(study)
            title = study.get("protocolSection", {}).get("identificationModule", {}).get("briefTitle", "N/A")
            status = study.get("protocolSection", {}).get("statusModule", {}).get("overallStatus", "N/A")
            print(f"  - [{nct_id}] ({status}) {title[:80]}")

        print("\n" + "=" * 60)
        print("TEST 2: Get single study by NCT ID")
        print("=" * 60)

        first_nct_id = _extract_nct_id(page.studies[0])
        if first_nct_id:
            study = await client.get_study(first_nct_id)
            protocol = study.get("protocolSection", {})
            print(f"  NCT ID:  {first_nct_id}")
            print(f"  Title:   {protocol.get('identificationModule', {}).get('briefTitle', 'N/A')}")
            print(f"  Status:  {protocol.get('statusModule', {}).get('overallStatus', 'N/A')}")
            phases = protocol.get("designModule", {}).get("phases", [])
            print(f"  Phase:   {phases}")
            conditions = protocol.get("conditionsModule", {}).get("conditions", [])
            print(f"  Conditions: {conditions}")

        print("\n" + "=" * 60)
        print("TEST 3: Recruiting Phase 3 cancer trials (first 3)")
        print("=" * 60)

        page = await client.search_studies(
            condition="cancer",
            overall_status=["RECRUITING"],
            phase=["PHASE3"],
            page_size=3,
        )
        print(f"  Total count: {page.total_count}")
        for study in page.studies:
            nct_id = _extract_nct_id(study)
            title = study.get("protocolSection", {}).get("identificationModule", {}).get("briefTitle", "N/A")
            print(f"  - [{nct_id}] {title[:80]}")

        print("\n" + "=" * 60)
        print("TEST 4: Studies updated in the last 2 days (max 1 page)")
        print("=" * 60)

        since = date.today() - timedelta(days=2)
        recent = await client.fetch_recent_updates(
            since=since,
            page_size=10,
            max_pages=1,
        )
        print(f"  Found {len(recent)} studies updated since {since}")
        for study in recent[:3]:
            nct_id = _extract_nct_id(study)
            last_update = _extract_last_update_date(study)
            print(f"  - [{nct_id}] updated {last_update}")

        print("\n" + "=" * 60)
        print("TEST 5: Paginated fetch (2 pages of 5)")
        print("=" * 60)

        studies = await client.fetch_all_studies(
            condition="alzheimer",
            page_size=5,
            max_pages=2,
        )
        print(f"  Collected {len(studies)} studies across 2 pages")

    print("\n✅ All tests passed!")


if __name__ == "__main__":
    asyncio.run(main())
