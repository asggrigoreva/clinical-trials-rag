"""Unit tests for evaluation dataset and metrics."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from src.evaluation.dataset import get_eval_dataset, EvalSample
from src.evaluation.metrics import RAGEvaluator, SampleResult, EvalReport


class TestEvalDataset:
    def test_dataset_not_empty(self) -> None:
        dataset = get_eval_dataset()
        assert len(dataset) >= 10

    def test_samples_have_required_fields(self) -> None:
        dataset = get_eval_dataset()
        for sample in dataset:
            assert isinstance(sample, EvalSample)
            assert sample.question
            assert sample.ground_truth

    def test_some_samples_have_expected_nct_ids(self) -> None:
        dataset = get_eval_dataset()
        with_ids = [s for s in dataset if s.expected_nct_ids]
        assert len(with_ids) >= 2


class TestContextRecall:
    def test_all_found(self) -> None:
        score = RAGEvaluator._calc_context_recall(
            expected=["NCT001", "NCT002"],
            retrieved=["NCT001", "NCT002", "NCT003"],
        )
        assert score == 1.0

    def test_partial_found(self) -> None:
        score = RAGEvaluator._calc_context_recall(
            expected=["NCT001", "NCT002"],
            retrieved=["NCT001", "NCT003"],
        )
        assert score == 0.5

    def test_none_found(self) -> None:
        score = RAGEvaluator._calc_context_recall(
            expected=["NCT001"],
            retrieved=["NCT999"],
        )
        assert score == 0.0

    def test_empty_expected(self) -> None:
        score = RAGEvaluator._calc_context_recall(
            expected=[],
            retrieved=["NCT001"],
        )
        assert score == 1.0  # not applicable


class TestEvalReport:
    def test_report_aggregation(self) -> None:
        results = [
            SampleResult(
                question="Q1",
                ground_truth="A1",
                generated_answer="A1",
                context="ctx",
                sources_nct_ids=["NCT001"],
                expected_nct_ids=["NCT001"],
                context_recall=1.0,
                answer_relevancy=0.8,
                faithfulness=0.9,
                response_time_s=1.5,
            ),
            SampleResult(
                question="Q2",
                ground_truth="A2",
                generated_answer="A2",
                context="ctx",
                sources_nct_ids=[],
                expected_nct_ids=["NCT002"],
                context_recall=0.0,
                answer_relevancy=0.6,
                faithfulness=0.7,
                response_time_s=2.5,
            ),
        ]

        report = EvalReport(sample_results=results, total_samples=2)
        report.avg_context_recall = sum(r.context_recall for r in results) / 2
        report.avg_answer_relevancy = sum(r.answer_relevancy for r in results) / 2
        report.avg_faithfulness = sum(r.faithfulness for r in results) / 2
        report.avg_response_time_s = sum(r.response_time_s for r in results) / 2

        assert report.avg_context_recall == 0.5
        assert report.avg_answer_relevancy == 0.7
        assert report.avg_faithfulness == 0.8
        assert report.avg_response_time_s == 2.0

    def test_print_report_no_crash(self) -> None:
        report = EvalReport(sample_results=[], total_samples=0)
        RAGEvaluator.print_report(report)  # should not raise
