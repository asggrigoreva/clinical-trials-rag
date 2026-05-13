"""Run RAG evaluation pipeline.

Run:  python -m src.evaluation.run_eval
      (or: make eval)

Requires:
  - docker compose up -d
  - Seeded data
  - LLM API key in .env
"""

import json
from pathlib import Path

from loguru import logger

from src.config import get_settings
from src.evaluation.dataset import get_eval_dataset
from src.evaluation.metrics import RAGEvaluator


def main() -> None:
    settings = get_settings()

    print("Loading RAG evaluator...")
    evaluator = RAGEvaluator.from_settings(settings)
    print("Evaluator ready.\n")

    dataset = get_eval_dataset()
    print(f"Evaluating {len(dataset)} samples...\n")

    report = evaluator.evaluate_dataset(dataset)

    evaluator.print_report(report)

    output_path = Path("eval_results.json")
    results_json = {
        "total_samples": report.total_samples,
        "avg_context_recall": report.avg_context_recall,
        "avg_context_precision": report.avg_context_precision,
        "avg_answer_relevancy": report.avg_answer_relevancy,
        "avg_faithfulness": report.avg_faithfulness,
        "avg_response_time_s": report.avg_response_time_s,
        "samples": [
            {
                "question": r.question,
                "ground_truth": r.ground_truth,
                "generated_answer": r.generated_answer,
                "sources_nct_ids": r.sources_nct_ids,
                "expected_nct_ids": r.expected_nct_ids,
                "category": r.category,
                "context_recall": r.context_recall,
                "context_precision": r.context_precision,
                "answer_relevancy": r.answer_relevancy,
                "faithfulness": r.faithfulness,
                "response_time_s": r.response_time_s,
            }
            for r in report.sample_results
        ],
    }

    output_path.write_text(json.dumps(results_json, indent=2, ensure_ascii=False))
    print(f"\nDetailed results saved to {output_path}")


if __name__ == "__main__":
    main()
