.PHONY: help install lint test infra-up infra-down seed-data bot scheduler

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

# ── Setup ─────────────────────────────────────────────
install:  ## Install dependencies into current venv
	pip install -e ".[dev,eval]"

# ── Code quality ──────────────────────────────────────
lint:  ## Run linter (ruff)
	ruff check src/ tests/ scripts/
	ruff format --check src/ tests/ scripts/

format:  ## Auto-format code
	ruff check --fix src/ tests/ scripts/
	ruff format src/ tests/ scripts/

typecheck:  ## Run mypy
	mypy src/

# ── Tests ─────────────────────────────────────────────
test:  ## Run unit tests
	pytest tests/ -v --tb=short

test-cov:  ## Run tests with coverage
	pytest tests/ -v --cov=src --cov-report=html

# ── Local development ────────────────────────────────
infra-up:  ## Start infrastructure (Qdrant, MinIO, Redis, Loki, Grafana)
	docker compose up -d qdrant minio minio-init redis prometheus loki grafana

infra-down:  ## Stop infrastructure
	docker compose down

infra-reset:  ## Stop and remove volumes (DESTROYS DATA)
	docker compose down -v

seed-data:  ## Run initial data load (local)
	python -m scripts.seed_data

scheduler:  ## Start periodic ingestion scheduler (local)
	python -m scripts.run_scheduler

bot:  ## Start Telegram bot (local)
	python -m src.bot.app

eval:  ## Run RAG evaluation
	python -m src.evaluation.run_eval

experiments:  ## Run model comparison experiments (all)
	python -m scripts.run_experiments --experiment all

experiments-embed:  ## Run embedding model experiments only
	python -m scripts.run_experiments --experiment embeddings

experiments-rerank:  ## Run reranker experiments only
	python -m scripts.run_experiments --experiment rerankers

experiments-llm:  ## Run LLM experiments only
	python -m scripts.run_experiments --experiment llms

# ── Production (Docker) ──────────────────────────────
prod-build:  ## Build Docker image
	docker compose build bot

prod-up:  ## Start ALL services in Docker (bot + scheduler + infra + observability)
	docker compose up -d

prod-down:  ## Stop all services
	docker compose down

prod-logs:  ## Follow bot logs
	docker compose logs -f bot scheduler

prod-seed:  ## Seed data via Docker
	docker compose run --rm seed python -m scripts.seed_data --max-pages 5

prod-restart:  ## Restart bot and scheduler
	docker compose restart bot scheduler
