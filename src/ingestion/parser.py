"""Parse raw ClinicalTrials.gov JSON into structured documents.

Each study JSON from the API is deeply nested.  This module extracts the
fields relevant for RAG, flattens them into a human-readable text block,
and preserves structured metadata for filtering in the vector store.

Usage::

    from src.ingestion.parser import parse_study, ParsedTrial

    parsed: ParsedTrial = parse_study(raw_study_dict)
    print(parsed.text)       # readable text for embedding
    print(parsed.metadata)   # dict for Qdrant payload
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any


@dataclass
class ParsedTrial:
    """A clinical trial parsed into text + metadata."""

    nct_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


def parse_study(study: dict[str, Any]) -> ParsedTrial | None:
    """Parse a raw study dict into a ParsedTrial.

    Args:
        study: Raw JSON dict from ClinicalTrials.gov API.

    Returns:
        ParsedTrial with readable text and structured metadata,
        or None if essential fields (nct_id) are missing.
    """
    protocol = study.get("protocolSection", {})

    id_module = protocol.get("identificationModule", {})
    nct_id = id_module.get("nctId")
    if not nct_id:
        return None

    brief_title = id_module.get("briefTitle", "")
    official_title = id_module.get("officialTitle", "")
    org_name = id_module.get("organization", {}).get("fullName", "")

    status_module = protocol.get("statusModule", {})
    overall_status = status_module.get("overallStatus", "")
    start_date = _get_date_str(status_module, "startDateStruct")
    completion_date = _get_date_str(status_module, "completionDateStruct")
    last_update = _get_date_str(status_module, "lastUpdatePostDateStruct")

    sponsor_module = protocol.get("sponsorCollaboratorsModule", {})
    lead_sponsor = sponsor_module.get("leadSponsor", {}).get("name", "")

    desc_module = protocol.get("descriptionModule", {})
    brief_summary = desc_module.get("briefSummary", "")
    detailed_description = desc_module.get("detailedDescription", "")

    cond_module = protocol.get("conditionsModule", {})
    conditions = cond_module.get("conditions", [])
    keywords = cond_module.get("keywords", [])

    design_module = protocol.get("designModule", {})
    study_type = design_module.get("studyType", "")
    phases = design_module.get("phases", [])
    enrollment = design_module.get("enrollmentInfo", {})
    enrollment_count = enrollment.get("count", "")
    enrollment_type = enrollment.get("type", "")

    design_info = design_module.get("designInfo", {})
    allocation = design_info.get("allocation", "")
    intervention_model = design_info.get("interventionModel", "")
    primary_purpose = design_info.get("primaryPurpose", "")
    masking = design_info.get("maskingInfo", {}).get("masking", "")

    arms_module = protocol.get("armsInterventionsModule", {})
    interventions = arms_module.get("interventions", [])
    intervention_names = [i.get("name", "") for i in interventions]
    intervention_types = list({i.get("type", "") for i in interventions if i.get("type")})

    elig_module = protocol.get("eligibilityModule", {})
    eligibility_criteria = elig_module.get("eligibilityCriteria", "")
    min_age = elig_module.get("minimumAge", "")
    max_age = elig_module.get("maximumAge", "")
    sex = elig_module.get("sex", "")
    healthy_volunteers = elig_module.get("healthyVolunteers", False)

    outcomes_module = protocol.get("outcomesModule", {})
    primary_outcomes = outcomes_module.get("primaryOutcomes", [])
    secondary_outcomes = outcomes_module.get("secondaryOutcomes", [])

    contacts_module = protocol.get("contactsLocationsModule", {})
    locations = contacts_module.get("locations", [])
    countries = list({loc.get("country", "") for loc in locations if loc.get("country")})

    sections = []

    sections.append(f"Title: {brief_title}")
    if official_title and official_title != brief_title:
        sections.append(f"Official Title: {official_title}")

    sections.append(f"NCT ID: {nct_id}")
    sections.append(f"Status: {overall_status}")

    if phases:
        sections.append(f"Phase: {', '.join(phases)}")
    if study_type:
        sections.append(f"Study Type: {study_type}")

    if conditions:
        sections.append(f"Conditions: {'; '.join(conditions)}")

    if intervention_names:
        sections.append(f"Interventions: {'; '.join(intervention_names)}")

    if lead_sponsor:
        sections.append(f"Sponsor: {lead_sponsor}")
    if org_name and org_name != lead_sponsor:
        sections.append(f"Organization: {org_name}")

    if enrollment_count:
        sections.append(f"Enrollment: {enrollment_count} ({enrollment_type})")

    if allocation:
        design_parts = [f"Allocation: {allocation}"]
        if intervention_model:
            design_parts.append(f"Model: {intervention_model}")
        if primary_purpose:
            design_parts.append(f"Purpose: {primary_purpose}")
        if masking:
            design_parts.append(f"Masking: {masking}")
        sections.append("Design: " + ", ".join(design_parts))

    if start_date:
        sections.append(f"Start Date: {start_date}")
    if completion_date:
        sections.append(f"Completion Date: {completion_date}")

    if brief_summary:
        sections.append(f"\nSummary:\n{brief_summary.strip()}")

    if detailed_description:
        sections.append(f"\nDetailed Description:\n{detailed_description.strip()}")

    if primary_outcomes:
        outcome_texts = []
        for o in primary_outcomes:
            measure = o.get("measure", "")
            desc = o.get("description", "")
            timeframe = o.get("timeFrame", "")
            parts = [measure]
            if desc:
                parts.append(f"({desc})")
            if timeframe:
                parts.append(f"[{timeframe}]")
            outcome_texts.append(" ".join(parts))
        sections.append(f"\nPrimary Outcomes:\n" + "\n".join(f"- {t}" for t in outcome_texts))

    if eligibility_criteria:
        sections.append(f"\nEligibility:\n{eligibility_criteria.strip()}")

    if countries:
        sections.append(f"\nCountries: {', '.join(sorted(countries))}")

    text = "\n".join(sections)

    metadata = {
        "nct_id": nct_id,
        "status": overall_status,
        "phases": phases,
        "study_type": study_type,
        "conditions": conditions,
        "intervention_names": intervention_names,
        "intervention_types": intervention_types,
        "sponsor": lead_sponsor,
        "enrollment_count": enrollment_count if isinstance(enrollment_count, int) else 0,
        "countries": countries,
        "start_date": start_date,
        "completion_date": completion_date,
        "last_update": last_update,
        "has_results": study.get("hasResults", False),
    }

    return ParsedTrial(nct_id=nct_id, text=text, metadata=metadata)




def _get_date_str(module: dict[str, Any], key: str) -> str:
    """Extract a date string from a dateStruct field."""
    struct = module.get(key, {})
    return struct.get("date", "")
