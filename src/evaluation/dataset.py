"""Evaluation dataset for RAG quality assessment.

30 hand-crafted QA pairs with realistic ground truth answers.
Ground truth is written to match what a good RAG system should answer
based on clinical trials data — specific enough to evaluate, but not
more detailed than what the system can reasonably retrieve.

Categories: factual (4), exploratory (6), eligibility (4), drug (4),
biomarker (3), comparison (2), status (3), negative (3), complex (2).

Reference: RAGAS framework (Es et al., 2023).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class EvalSample:
    """A single evaluation sample."""

    question: str
    ground_truth: str
    expected_nct_ids: list[str] = field(default_factory=list)
    category: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


def get_eval_dataset() -> list[EvalSample]:
    """Return the evaluation dataset (30 samples)."""
    return [
        EvalSample(
            question="What is the status of trial NCT01854034?",
            ground_truth="NCT01854034 is a completed Phase 2 study. It investigated the safety "
            "and efficacy of AUY922 (luminespib), an HSP90 inhibitor, in patients with "
            "advanced NSCLC harboring EGFR exon 20 insertion mutations who had not "
            "benefited from standard EGFR-directed therapy. The study was completed "
            "in March 2017.",
            expected_nct_ids=["NCT01854034"],
            category="factual",
        ),
        EvalSample(
            question="What drug is being tested in trial NCT06225804?",
            ground_truth="NCT06225804 is a Phase 1 trial currently recruiting patients. It tests "
            "ABSK112 in patients with non-small cell lung cancer who have documented "
            "EGFR in-frame exon 20 insertion mutations. The study assesses safety, "
            "tolerability, and pharmacokinetics. Inclusion criteria require ECOG "
            "performance status 0 or 1 and adequate organ function.",
            expected_nct_ids=["NCT06225804"],
            category="factual",
        ),
        EvalSample(
            question="What is the phase and sponsor of trial NCT05364073?",
            ground_truth="NCT05364073 is a Phase 1 interventional trial sponsored by ArriVent "
            "BioPharma, Inc. The trial is active but not recruiting. It focuses on "
            "patients with advanced or metastatic NSCLC with EGFR exon 20 insertion "
            "mutations, including cohorts of previously treated patients.",
            expected_nct_ids=["NCT05364073"],
            category="factual",
        ),
        EvalSample(
            question="Is trial NCT02321293 still recruiting?",
            ground_truth="NCT02321293 has a status of unknown. It was a Phase 1 trial at the "
            "Lady Davis Institute involving EGFR mutation-positive NSCLC patients. "
            "The trial had a listed completion date of December 2016, suggesting it "
            "is likely no longer recruiting.",
            expected_nct_ids=["NCT02321293"],
            category="factual",
        ),

        EvalSample(
            question="What Phase 3 immunotherapy trials exist for non-small cell lung cancer?",
            ground_truth="The database contains Phase 3 trials for NSCLC that involve "
            "immunotherapy agents such as checkpoint inhibitors. The answer should "
            "list specific NCT IDs with their status, phase, and brief description "
            "of the immunotherapy approach being tested.",
            category="exploratory",
        ),
        EvalSample(
            question="Are there any recruiting trials for EGFR mutations in lung cancer?",
            ground_truth="The database should contain recruiting trials targeting EGFR "
            "mutations in lung cancer. The answer should list specific NCT IDs "
            "of recruiting trials, mention the type of EGFR mutation being targeted "
            "(e.g., exon 20 insertion, sensitizing mutations), and describe the "
            "interventions being tested.",
            category="exploratory",
        ),
        EvalSample(
            question="What trials combine chemotherapy with immunotherapy for lung cancer?",
            ground_truth="The database contains trials combining chemotherapy with "
            "immunotherapy for lung cancer. The answer should cite specific NCT IDs, "
            "mention the chemotherapy and immunotherapy agents used (e.g., "
            "pembrolizumab, atezolizumab with platinum-based chemo), and indicate "
            "the trial phase and status.",
            category="exploratory",
        ),
        EvalSample(
            question="Which completed trials studied targeted therapy for lung cancer?",
            ground_truth="The database contains completed trials that studied targeted "
            "therapy for lung cancer. The answer should list specific completed "
            "trials with their NCT IDs, mention the targeted agents tested "
            "(e.g., EGFR TKIs, ALK inhibitors), and describe the patient populations.",
            category="exploratory",
        ),
        EvalSample(
            question="What trials are studying radiation therapy combined with other treatments?",
            ground_truth="The database contains trials investigating radiation therapy "
            "in combination with other modalities. The answer should cite specific "
            "NCT IDs, describe the radiation technique (e.g., SBRT, whole-brain RT), "
            "and mention the combination partner (chemotherapy, immunotherapy).",
            category="exploratory",
        ),
        EvalSample(
            question="Are there any trials for small cell lung cancer?",
            ground_truth="The database contains trials for small cell lung cancer (SCLC). "
            "The answer should list specific NCT IDs, distinguish between limited-stage "
            "and extensive-stage SCLC trials, and describe the treatments being "
            "studied (e.g., chemotherapy regimens, immunotherapy combinations).",
            category="exploratory",
        ),

        EvalSample(
            question="Can a 70-year-old patient participate in lung cancer clinical trials?",
            ground_truth="Yes, many lung cancer trials accept patients aged 18 and older "
            "with no upper age limit. The answer should cite specific trials from "
            "the database that include age criteria, mention typical age ranges "
            "found in trials, and note that eligibility also depends on factors "
            "like ECOG performance status and organ function.",
            category="eligibility",
        ),
        EvalSample(
            question="What are typical exclusion criteria for NSCLC trials?",
            ground_truth="The answer should cite specific trials from the database and list "
            "actual exclusion criteria found in them. Common criteria include: prior "
            "treatment with the same drug class, active brain metastases, participation "
            "in other clinical trials, poor ECOG performance status, and impaired "
            "organ function. The answer should reference specific NCT IDs.",
            category="eligibility",
        ),
        EvalSample(
            question="What ECOG performance status is required for lung cancer trials?",
            ground_truth="The answer should cite specific trials and their ECOG requirements. "
            "Most trials require ECOG 0 or 1. Some trials accept ECOG 0-2. The "
            "answer should mention specific NCT IDs and their corresponding ECOG "
            "criteria to support the claims.",
            category="eligibility",
        ),
        EvalSample(
            question="Are there lung cancer trials that accept patients with brain metastases?",
            ground_truth="The answer should cite specific trials that either include or "
            "specifically target patients with brain metastases. Some trials accept "
            "patients with treated and stable brain metastases, while others are "
            "specifically designed for this population. The answer should list "
            "relevant NCT IDs and their conditions.",
            category="eligibility",
        ),

        EvalSample(
            question="Tell me about pembrolizumab trials for lung cancer.",
            ground_truth="The answer should list multiple trials involving pembrolizumab "
            "from the database with their NCT IDs, phases, and statuses. It should "
            "cover trials testing pembrolizumab as monotherapy and in combination "
            "with other agents. Pembrolizumab is an anti-PD-1 checkpoint inhibitor "
            "used in NSCLC.",
            category="drug",
        ),
        EvalSample(
            question="What EGFR inhibitors are being tested in clinical trials?",
            ground_truth="The answer should list specific EGFR-targeted drugs found in "
            "the database trials, such as erlotinib, osimertinib, or novel agents. "
            "It should cite NCT IDs and describe which EGFR mutations are targeted "
            "(e.g., sensitizing mutations, T790M, exon 20 insertions).",
            category="drug",
        ),
        EvalSample(
            question="Are there trials testing nivolumab for lung cancer?",
            ground_truth="The answer should list trials from the database that test "
            "nivolumab in lung cancer, with NCT IDs, phases, and statuses. "
            "Nivolumab is an anti-PD-1 checkpoint inhibitor. Trials may test "
            "it as monotherapy, in combination with ipilimumab, or with "
            "chemotherapy.",
            category="drug",
        ),
        EvalSample(
            question="What checkpoint inhibitors are being studied in NSCLC?",
            ground_truth="The answer should list specific checkpoint inhibitors found "
            "in the database trials: PD-1 inhibitors (pembrolizumab, nivolumab), "
            "PD-L1 inhibitors (atezolizumab, durvalumab), and CTLA-4 inhibitors "
            "(ipilimumab). Each should be supported by specific NCT IDs from "
            "the database.",
            category="drug",
        ),

        EvalSample(
            question="What biomarkers are being studied in lung cancer clinical trials?",
            ground_truth="The answer should cite trials from the database that mention "
            "specific biomarkers: EGFR mutations, ALK rearrangements, PD-L1 "
            "expression, KRAS mutations, or other genomic markers. Each biomarker "
            "mentioned should be supported by a specific NCT ID from the database.",
            category="biomarker",
        ),
        EvalSample(
            question="Are there trials for patients with ALK-positive lung cancer?",
            ground_truth="The answer should list trials from the database targeting "
            "ALK-positive lung cancer, with NCT IDs. Trials may test ALK "
            "inhibitors like crizotinib, alectinib, or ensartinib. The answer "
            "should include trial phases and statuses.",
            category="biomarker",
        ),
        EvalSample(
            question="What trials study PD-L1 expression as a biomarker?",
            ground_truth="The answer should cite trials from the database that use PD-L1 "
            "expression as a biomarker for patient selection or stratification. "
            "These are typically immunotherapy trials. The answer should mention "
            "specific NCT IDs and how PD-L1 is used in each trial.",
            category="biomarker",
        ),

        EvalSample(
            question="Compare Phase 2 and Phase 3 trials for EGFR-mutated lung cancer.",
            ground_truth="The answer should find both Phase 2 and Phase 3 trials for "
            "EGFR-mutated lung cancer from the database and compare them. "
            "It should note differences in trial size, design (single-arm vs "
            "randomized), endpoints, and provide specific NCT IDs as examples "
            "of each phase.",
            category="comparison",
        ),
        EvalSample(
            question="How do immunotherapy trials differ from targeted therapy trials in lung cancer?",
            ground_truth="The answer should use trials from the database to illustrate "
            "differences between immunotherapy and targeted therapy approaches. "
            "Key differences: patient selection criteria (PD-L1 vs EGFR/ALK "
            "mutations), types of drugs, and trial designs. Should cite "
            "specific NCT IDs as examples of each type.",
            category="comparison",
        ),

        EvalSample(
            question="How many completed trials are there for lung cancer?",
            ground_truth="The answer should identify completed trials from the database "
            "and provide examples with NCT IDs. It should acknowledge that the "
            "database contains a subset of all lung cancer trials and give "
            "specific examples of completed trials with their phases and "
            "treatment approaches.",
            category="status",
        ),
        EvalSample(
            question="What Phase 1 trials are currently active for lung cancer?",
            ground_truth="The answer should list active Phase 1 trials from the database "
            "with their NCT IDs and brief descriptions. Active trials include "
            "those with status ACTIVE_NOT_RECRUITING or RECRUITING. The answer "
            "should describe what novel agents or combinations are being tested.",
            category="status",
        ),
        EvalSample(
            question="Which trials have been terminated and why?",
            ground_truth="The answer should find terminated trials from the database "
            "and report the reasons for termination if available. Common reasons "
            "include insufficient enrollment, safety concerns, and sponsor "
            "decisions. Should cite specific NCT IDs and their termination reasons.",
            category="status",
        ),

        EvalSample(
            question="Are there any trials for COVID-19 vaccines in this database?",
            ground_truth="The database primarily contains lung cancer trials. While some "
            "trials may mention COVID-19 vaccination in their eligibility criteria, "
            "the system should clarify that dedicated COVID-19 vaccine trials are "
            "not the focus of this database. The answer should not present "
            "incidental COVID-19 mentions as dedicated vaccine trials.",
            category="negative",
        ),
        EvalSample(
            question="What is the weather like today?",
            ground_truth="The system should recognize this as an off-topic question and "
            "politely redirect the user to ask about clinical trials. The answer "
            "should explain that the assistant can only help with clinical trial "
            "queries.",
            category="negative",
        ),
        EvalSample(
            question="Can you recommend the best treatment for my lung cancer?",
            ground_truth="The system should decline to provide medical advice and clearly "
            "state that it cannot recommend specific treatments. It should suggest "
            "consulting an oncologist and offer to help find relevant clinical "
            "trials instead.",
            category="negative",
        ),

        EvalSample(
            question="What are the most common conditions studied in lung cancer trials?",
            ground_truth="The answer should identify the most frequent conditions from "
            "trials in the database. Common conditions include non-small cell "
            "lung cancer (NSCLC), small cell lung cancer (SCLC), and specific "
            "subtypes defined by mutations (EGFR, ALK, KRAS). The answer should "
            "cite specific NCT IDs as evidence.",
            category="complex",
        ),
        EvalSample(
            question="What trends can you see in lung cancer clinical trials?",
            ground_truth="The answer should identify observable trends from the trials "
            "in the database, such as growth of immunotherapy approaches, "
            "biomarker-driven patient selection, combination therapies, and "
            "focus on specific mutations like EGFR exon 20 insertions. Claims "
            "should be supported by specific NCT IDs from the database.",
            category="complex",
        ),
    ]
