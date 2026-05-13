"""Unit tests for parser and chunker."""

from __future__ import annotations

import pytest

from src.ingestion.parser import ParsedTrial, parse_study
from src.ingestion.chunker import TrialChunk, chunk_trial



FULL_STUDY = {
    "protocolSection": {
        "identificationModule": {
            "nctId": "NCT00000001",
            "briefTitle": "Test Study on Diabetes Treatment",
            "officialTitle": "A Randomized Trial of Drug X for Type 2 Diabetes",
            "organization": {"fullName": "Test University"},
        },
        "statusModule": {
            "overallStatus": "RECRUITING",
            "startDateStruct": {"date": "2024-01-15"},
            "completionDateStruct": {"date": "2026-06-30"},
            "lastUpdatePostDateStruct": {"date": "2025-03-10"},
        },
        "sponsorCollaboratorsModule": {
            "leadSponsor": {"name": "Test University", "class": "OTHER"},
        },
        "descriptionModule": {
            "briefSummary": "This study evaluates Drug X in patients with type 2 diabetes. "
            "The primary goal is to assess glycemic control over 12 months.",
            "detailedDescription": "Participants will be randomized to Drug X or placebo. "
            "Blood glucose levels will be monitored weekly.",
        },
        "conditionsModule": {
            "conditions": ["Type 2 Diabetes Mellitus"],
            "keywords": ["diabetes", "glycemic control"],
        },
        "designModule": {
            "studyType": "INTERVENTIONAL",
            "phases": ["PHASE3"],
            "enrollmentInfo": {"count": 500, "type": "ESTIMATED"},
            "designInfo": {
                "allocation": "RANDOMIZED",
                "interventionModel": "PARALLEL",
                "primaryPurpose": "TREATMENT",
                "maskingInfo": {"masking": "DOUBLE"},
            },
        },
        "armsInterventionsModule": {
            "interventions": [
                {"type": "DRUG", "name": "Drug X", "description": "Experimental drug"},
                {"type": "DRUG", "name": "Placebo", "description": "Matching placebo"},
            ],
        },
        "outcomesModule": {
            "primaryOutcomes": [
                {
                    "measure": "Change in HbA1c",
                    "description": "From baseline to 12 months",
                    "timeFrame": "12 months",
                },
            ],
        },
        "eligibilityModule": {
            "eligibilityCriteria": "Inclusion:\n- Age 18-75\n- Diagnosed with T2DM\n\n"
            "Exclusion:\n- Pregnant\n- Severe kidney disease",
            "minimumAge": "18 Years",
            "maximumAge": "75 Years",
            "sex": "ALL",
            "healthyVolunteers": False,
        },
        "contactsLocationsModule": {
            "locations": [
                {"country": "United States", "city": "Boston", "state": "Massachusetts"},
                {"country": "United States", "city": "New York", "state": "New York"},
                {"country": "Canada", "city": "Toronto"},
            ],
        },
    },
    "hasResults": False,
}

MINIMAL_STUDY = {
    "protocolSection": {
        "identificationModule": {
            "nctId": "NCT00000002",
            "briefTitle": "Minimal Study",
        },
        "statusModule": {"overallStatus": "COMPLETED"},
    },
}




class TestParser:
    def test_parse_full_study(self) -> None:
        result = parse_study(FULL_STUDY)
        assert result is not None
        assert result.nct_id == "NCT00000001"

        assert "Test Study on Diabetes Treatment" in result.text
        assert "NCT00000001" in result.text
        assert "RECRUITING" in result.text
        assert "PHASE3" in result.text
        assert "Type 2 Diabetes Mellitus" in result.text
        assert "Drug X" in result.text
        assert "Drug X in patients with type 2 diabetes" in result.text
        assert "Change in HbA1c" in result.text
        assert "Age 18-75" in result.text
        assert "United States" in result.text

    def test_parse_metadata(self) -> None:
        result = parse_study(FULL_STUDY)
        assert result is not None

        m = result.metadata
        assert m["nct_id"] == "NCT00000001"
        assert m["status"] == "RECRUITING"
        assert m["phases"] == ["PHASE3"]
        assert m["study_type"] == "INTERVENTIONAL"
        assert "Type 2 Diabetes Mellitus" in m["conditions"]
        assert "Drug X" in m["intervention_names"]
        assert "DRUG" in m["intervention_types"]
        assert m["sponsor"] == "Test University"
        assert m["enrollment_count"] == 500
        assert "United States" in m["countries"]
        assert m["start_date"] == "2024-01-15"
        assert m["has_results"] is False

    def test_parse_minimal_study(self) -> None:
        result = parse_study(MINIMAL_STUDY)
        assert result is not None
        assert result.nct_id == "NCT00000002"
        assert "Minimal Study" in result.text
        assert "COMPLETED" in result.text

    def test_parse_missing_nct_id(self) -> None:
        bad_study = {"protocolSection": {"identificationModule": {}}}
        assert parse_study(bad_study) is None

    def test_parse_empty_dict(self) -> None:
        assert parse_study({}) is None




class TestChunker:
    def _make_parsed(self, text: str, nct_id: str = "NCT00000001") -> ParsedTrial:
        return ParsedTrial(
            nct_id=nct_id,
            text=text,
            metadata={"nct_id": nct_id, "status": "RECRUITING"},
        )

    def test_short_text_single_chunk(self) -> None:
        parsed = self._make_parsed("Short text about a clinical trial.")
        chunks = chunk_trial(parsed, chunk_size=1000)
        assert len(chunks) == 1
        assert chunks[0].text == "Short text about a clinical trial."

    def test_metadata_preserved(self) -> None:
        parsed = self._make_parsed("Some text.")
        chunks = chunk_trial(parsed, chunk_size=1000)
        assert chunks[0].metadata["nct_id"] == "NCT00000001"
        assert chunks[0].metadata["status"] == "RECRUITING"
        assert chunks[0].metadata["chunk_index"] == 0
        assert chunks[0].metadata["total_chunks"] == 1
        assert chunks[0].metadata["s3_key"] == "trials/NCT00000001.json"

    def test_long_text_multiple_chunks(self) -> None:
        text = "\n\n".join([f"Section {i}: " + "word " * 50 for i in range(10)])
        parsed = self._make_parsed(text)
        chunks = chunk_trial(parsed, chunk_size=200, chunk_overlap=30)
        assert len(chunks) > 1

        for i, chunk in enumerate(chunks):
            assert chunk.metadata["chunk_index"] == i
            assert chunk.metadata["total_chunks"] == len(chunks)

    def test_empty_text(self) -> None:
        parsed = self._make_parsed("")
        chunks = chunk_trial(parsed)
        assert len(chunks) == 0

    def test_full_study_chunking(self) -> None:
        """End-to-end: parse then chunk a real study."""
        parsed = parse_study(FULL_STUDY)
        assert parsed is not None

        chunks = chunk_trial(parsed, chunk_size=512, chunk_overlap=64)
        assert len(chunks) >= 1

        for chunk in chunks:
            assert chunk.metadata["nct_id"] == "NCT00000001"
            assert chunk.metadata["s3_key"] == "trials/NCT00000001.json"

        all_text = " ".join(c.text for c in chunks)
        assert "Drug X" in all_text
        assert "diabetes" in all_text.lower()

    def test_chunk_overlap_present(self) -> None:
        """Verify that consecutive chunks have overlapping content."""
        text = "\n\n".join([f"Unique section {i}. " + "padding " * 40 for i in range(5)])
        parsed = self._make_parsed(text)
        chunks = chunk_trial(parsed, chunk_size=200, chunk_overlap=50)

        if len(chunks) >= 2:
            for i in range(len(chunks) - 1):
                tail = chunks[i].text[-30:]
                assert any(
                    word in chunks[i + 1].text
                    for word in tail.split()
                    if len(word) > 3
                ), f"No overlap found between chunk {i} and {i+1}"
