"""Test the RAG chain interactively.

Run:  python -m scripts.test_rag

Requires:
  - docker compose up -d
  - Seeded data (python -m scripts.seed_data ...)
  - OPENAI_API_KEY in .env
"""

from src.config import get_settings
from src.rag.chain import RAGChain


def main() -> None:
    settings = get_settings()
    print("Loading RAG chain...")
    chain = RAGChain.from_settings(settings)
    print("Ready!\n")

    test_questions = [
        "What Phase 3 immunotherapy trials are there for non-small cell lung cancer?",
        "Are there any trials testing EGFR inhibitors? What are their NCT IDs?",
        "What are the eligibility criteria for pembrolizumab trials in lung cancer?",
    ]

    for q in test_questions:
        print("=" * 70)
        print(f"Q: {q}")
        print("=" * 70)

        answer = chain.ask(q)

        print(f"\nA: {answer.text}\n")
        print(f"Sources ({len(answer.sources)}):")
        for s in answer.sources:
            print(f"  - {s.nct_id} (score: {s.score:.4f}, status: {s.metadata.get('status')})")
        print()

    print("\n" + "=" * 70)
    print("Interactive mode. Type 'quit' to exit.")
    print("=" * 70)

    while True:
        question = input("\nYour question: ").strip()
        if question.lower() in ("quit", "exit", "q"):
            break
        if not question:
            continue

        answer = chain.ask(question)
        print(f"\n{answer.text}")
        print(f"\nSources: {', '.join(s.nct_id for s in answer.sources)}")


if __name__ == "__main__":
    main()
