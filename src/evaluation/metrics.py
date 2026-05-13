"""RAG quality metrics aligned with RAGAS framework (Es et al., 2023).

Five metrics evaluated:
  1. Context Recall    — fraction of expected NCT IDs found in retrieved sources
  2. Context Precision — LLM-judged relevance of each retrieved chunk to the query
  3. Answer Relevancy  — LLM-judged relevance of answer vs ground truth
  4. Faithfulness      — LLM-judged faithfulness of answer to retrieved context
  5. Response Time     — end-to-end latency

Metrics 2–4 use the LLM-as-judge pattern. The original RAGAS paper shows
high agreement between LLM judges and human annotators (95% for faithfulness).

Usage::

    from src.evaluation.metrics import RAGEvaluator

    evaluator = RAGEvaluator.from_settings(get_settings())
    report = evaluator.evaluate_dataset(get_eval_dataset())
    evaluator.print_report(report)
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import HumanMessage
from loguru import logger

from src.config import Settings, get_settings
from src.evaluation.dataset import EvalSample
from src.rag.chain import RAGChain, RAGAnswer


@dataclass
class SampleResult:
    """Evaluation result for a single sample."""

    question: str
    ground_truth: str
    generated_answer: str
    context: str
    sources_nct_ids: list[str]
    expected_nct_ids: list[str]
    category: str = ""

    context_recall: float = 0.0
    context_precision: float = 0.0
    answer_relevancy: float = 0.0
    faithfulness: float = 0.0
    response_time_s: float = 0.0


@dataclass
class EvalReport:
    """Aggregated evaluation report."""

    sample_results: list[SampleResult]
    avg_context_recall: float = 0.0
    avg_context_precision: float = 0.0
    avg_answer_relevancy: float = 0.0
    avg_faithfulness: float = 0.0
    avg_response_time_s: float = 0.0
    total_samples: int = 0


@dataclass
class RAGEvaluator:
    """Evaluate RAG pipeline quality."""

    chain: RAGChain

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> RAGEvaluator:
        s = settings or get_settings()
        chain = RAGChain.from_settings(s)
        return cls(chain=chain)

    def evaluate_sample(self, sample: EvalSample) -> SampleResult:
        """Evaluate a single QA sample."""
        start = time.time()
        answer = self.chain.ask(sample.question)
        elapsed = time.time() - start

        sources_nct_ids = [s.nct_id for s in answer.sources]

        result = SampleResult(
            question=sample.question,
            ground_truth=sample.ground_truth,
            generated_answer=answer.text,
            context=answer.context,
            sources_nct_ids=sources_nct_ids,
            expected_nct_ids=sample.expected_nct_ids,
            category=sample.category,
            response_time_s=elapsed,
        )

        result.context_recall = self._calc_context_recall(
            expected=sample.expected_nct_ids,
            retrieved=sources_nct_ids,
        )

        result.context_precision = self._llm_judge_context_precision(
            question=sample.question,
            context=answer.context,
        )

        result.answer_relevancy = self._llm_judge_relevancy(
            question=sample.question,
            answer=answer.text,
            ground_truth=sample.ground_truth,
        )

        result.faithfulness = self._llm_judge_faithfulness(
            answer=answer.text,
            context=answer.context,
        )

        return result

    def evaluate_dataset(self, dataset: list[EvalSample]) -> EvalReport:
        """Evaluate all samples and produce an aggregated report."""
        results = []

        for i, sample in enumerate(dataset):
            logger.info(
                "Evaluating [{i}/{n}]: '{q}'",
                i=i + 1,
                n=len(dataset),
                q=sample.question[:60],
            )
            try:
                result = self.evaluate_sample(sample)
                results.append(result)
            except Exception as e:
                logger.error("Failed on sample {i}: {err}", i=i + 1, err=str(e))

        report = EvalReport(
            sample_results=results,
            total_samples=len(results),
        )

        if results:
            report.avg_context_recall = _avg(r.context_recall for r in results)
            report.avg_context_precision = _avg(r.context_precision for r in results)
            report.avg_answer_relevancy = _avg(r.answer_relevancy for r in results)
            report.avg_faithfulness = _avg(r.faithfulness for r in results)
            report.avg_response_time_s = _avg(r.response_time_s for r in results)

        return report


    @staticmethod
    def _calc_context_recall(
        expected: list[str],
        retrieved: list[str],
    ) -> float:
        """Fraction of expected NCT IDs found in retrieved sources.

        Returns 1.0 if no expected NCT IDs specified (not applicable).

        This is a simplified version of RAGAS Context Recall:
        instead of checking sentence-level coverage of ground truth,
        we check whether specific expected documents were retrieved.
        """
        if not expected:
            return 1.0
        found = sum(1 for nct in expected if nct in retrieved)
        return found / len(expected)

    def _llm_judge_context_precision(
        self,
        question: str,
        context: str,
    ) -> float:
        """LLM-judged precision of retrieved context for the question.

        Evaluates: what fraction of retrieved chunks are actually relevant
        to the question? High precision means less noise in the context.

        Based on RAGAS Context Precision metric.
        """
        prompt = (
            "You are an evaluation judge. Assess how precisely the retrieved "
            "context matches the question. Context precision measures what "
            "fraction of the retrieved passages are actually relevant to "
            "answering the question (vs irrelevant noise).\n\n"
            f"Question: {question}\n\n"
            f"Retrieved context:\n{context[:3000]}\n\n"
            "Rate context precision on a scale of 0 to 10, where:\n"
            "0 = none of the retrieved passages are relevant to the question\n"
            "5 = about half of the passages are relevant\n"
            "10 = all retrieved passages are highly relevant to the question\n\n"
            "Respond with ONLY a single number (0-10), nothing else."
        )
        return self._llm_score(prompt)

    def _llm_judge_relevancy(
        self,
        question: str,
        answer: str,
        ground_truth: str,
    ) -> float:
        """LLM-judged answer relevancy.

        Based on RAGAS Answer Relevancy: how relevant and correct is the
        generated answer compared to the expected answer?
        """
        prompt = (
            "You are an evaluation judge. Rate how relevant and correct the "
            "generated answer is compared to the reference answer for the "
            "given question.\n\n"
            f"Question: {question}\n\n"
            f"Reference answer: {ground_truth}\n\n"
            f"Generated answer: {answer[:1500]}\n\n"
            "Rate the relevancy on a scale of 0 to 10, where:\n"
            "0 = completely irrelevant or wrong\n"
            "5 = partially relevant, some correct information\n"
            "10 = highly relevant, covers the key points\n\n"
            "Respond with ONLY a single number (0-10), nothing else."
        )
        return self._llm_score(prompt)

    def _llm_judge_faithfulness(
        self,
        answer: str,
        context: str,
    ) -> float:
        """LLM-judged faithfulness of the answer to retrieved context.

        Based on RAGAS Faithfulness: does the answer only contain information
        that can be found in or inferred from the context? Low faithfulness
        indicates hallucination.
        """
        prompt = (
            "You are an evaluation judge. Rate whether the generated answer "
            "is faithful to the provided context. A faithful answer only "
            "contains information that can be found in or reasonably inferred "
            "from the context. Penalize any claims not supported by context.\n\n"
            f"Context:\n{context[:3000]}\n\n"
            f"Generated answer:\n{answer[:1500]}\n\n"
            "Rate faithfulness on a scale of 0 to 10, where:\n"
            "0 = mostly hallucinated, contains information not in context\n"
            "5 = partially faithful, some claims not supported by context\n"
            "10 = fully faithful, all claims supported by context\n\n"
            "Respond with ONLY a single number (0-10), nothing else."
        )
        return self._llm_score(prompt)

    def _llm_score(self, prompt: str) -> float:
        """Get a 0-1 score from LLM judge."""
        try:
            response = self.chain.llm.invoke([HumanMessage(content=prompt)])
            text = response.content.strip()
            score = float(text.split()[0].strip(".,;:"))
            return min(max(score / 10.0, 0.0), 1.0)
        except (ValueError, IndexError):
            logger.warning("Could not parse LLM judge score from: '{t}'", t=text[:50])
            return 0.0


    @staticmethod
    def print_report(report: EvalReport) -> None:
        """Print a formatted evaluation report with per-category breakdown."""
        print("\n" + "=" * 75)
        print("RAG EVALUATION REPORT")
        print("=" * 75)

        print(f"\nSamples evaluated: {report.total_samples}")
        print(f"\n  {'Metric':<22} {'Score':>8}")
        print(f"  {'─' * 30}")
        print(f"  {'Context Recall':<22} {report.avg_context_recall:>8.3f}")
        print(f"  {'Context Precision':<22} {report.avg_context_precision:>8.3f}")
        print(f"  {'Answer Relevancy':<22} {report.avg_answer_relevancy:>8.3f}")
        print(f"  {'Faithfulness':<22} {report.avg_faithfulness:>8.3f}")
        print(f"  {'Avg Response Time':<22} {report.avg_response_time_s:>7.2f}s")

        categories = defaultdict(list)
        for r in report.sample_results:
            cat = r.category or "other"
            categories[cat].append(r)

        if len(categories) > 1:
            print(f"\n{'─' * 75}")
            print("Per-category Breakdown:")
            print(f"{'─' * 75}")
            print(f"  {'Category':<14} {'N':>3}  {'Recall':>7} {'Precis':>7} "
                  f"{'Relev':>7} {'Faith':>7} {'Time':>7}")
            print(f"  {'─' * 62}")

            for cat in sorted(categories):
                rs = categories[cat]
                n = len(rs)
                print(
                    f"  {cat:<14} {n:>3}  "
                    f"{_avg(r.context_recall for r in rs):>7.3f} "
                    f"{_avg(r.context_precision for r in rs):>7.3f} "
                    f"{_avg(r.answer_relevancy for r in rs):>7.3f} "
                    f"{_avg(r.faithfulness for r in rs):>7.3f} "
                    f"{_avg(r.response_time_s for r in rs):>6.1f}s"
                )

        print(f"\n{'─' * 75}")
        print("Per-sample Results:")
        print(f"{'─' * 75}")

        for i, r in enumerate(report.sample_results, 1):
            cat_tag = f"[{r.category}]" if r.category else ""
            print(f"\n  [{i:>2}] {r.question[:60]} {cat_tag}")
            print(f"       Recall: {r.context_recall:.2f} | "
                  f"Precision: {r.context_precision:.2f} | "
                  f"Relevancy: {r.answer_relevancy:.2f} | "
                  f"Faithful: {r.faithfulness:.2f} | "
                  f"Time: {r.response_time_s:.1f}s")
            if r.expected_nct_ids:
                found = [nct for nct in r.expected_nct_ids if nct in r.sources_nct_ids]
                missed = [nct for nct in r.expected_nct_ids if nct not in r.sources_nct_ids]
                if found:
                    print(f"       ✅ Found: {', '.join(found)}")
                if missed:
                    print(f"       ❌ Missed: {', '.join(missed)}")

        print(f"\n{'=' * 75}")


def _avg(values) -> float:
    """Safe average of an iterable."""
    items = list(values)
    return sum(items) / len(items) if items else 0.0
