# Clinical Trials RAG Assistant

RAG-ассистент для ответов на вопросы о клинических исследованиях.
Данные загружаются из [ClinicalTrials.gov](https://clinicaltrials.gov/), индексируются в векторную БД, и Telegram-бот отвечает на вопросы на естественном языке с цитированием источников.

## Возможности

- **Гибридный поиск** — dense (sentence-transformers) + keyword (по NCT ID) с cross-encoder реранкингом
- **Conversation memory** — бот помнит контекст диалога, поддерживает уточняющие вопросы
- **Query rewriting** — автоматическая переформулировка уточняющих вопросов для корректного поиска
- **Инкрементальное обновление** — scheduler подтягивает новые исследования из API
- **Мульти-провайдерный LLM** — Groq (бесплатно), OpenAI, Ollama — переключение через .env
- **Eval-фреймворк** — 30 QA-пар, 5 RAGAS-метрик, per-category breakdown
- **Observability** — Prometheus + Loki + Grafana
- **Docker deploy** — один `docker compose up` разворачивает всё

## Быстрый старт

### Требования

- Python 3.12+
- Docker и Docker Compose
- Groq API ключ (бесплатно: [console.groq.com](https://console.groq.com))
- Telegram Bot Token (через [@BotFather](https://t.me/BotFather))

### 1. Установка

```bash
git clone https://github.com/<username>/clinical-trials-rag.git
cd clinical-trials-rag

python -m venv .venv
source .venv/bin/activate
make install
```

### 2. Конфигурация

```bash
cp .env.example .env
```

Отредактируй `.env` — нужно установить как минимум:
```
LLM_API_KEY=gsk_...            # Groq API ключ
TELEGRAM_BOT_TOKEN=123456:...  # Токен от BotFather
```

Остальные значения (Qdrant, MinIO, Redis) имеют дефолты для локальной разработки.

### 3. Запуск инфраструктуры

```bash
make infra-up
# Поднимает: Qdrant (6333), MinIO (9000), Redis (6379)
```

### 4. Загрузка данных

```bash
make seed-data                                      # 5000 исследований (все темы)
python -m scripts.seed_data --condition "lung cancer" --max-pages 5  # по теме
python -m scripts.seed_eval_trials                   # 4 конкретных trial для eval
```

### 5. Запуск бота

```bash
make bot
```

Открой бота в Telegram → `/start` → задай вопрос.

## Команды бота

| Команда | Описание |
|---------|----------|
| `/start` | Приветствие |
| `/help` | Справка |
| `/clear` | Сброс истории диалога |
| `/details NCT01854034` | Полная информация об исследовании |

## Архитектура

```
Ingestion Pipeline (периодически):
  ClinicalTrials.gov API → S3/MinIO → Parser → Chunker → Embedder → Qdrant

Query Pipeline (реальное время):
  User (Telegram) → Query Rewrite → Hybrid Search → Re-ranker → LLM → Answer
                                     (keyword+dense)  (cross-enc)  (Groq)

Side services:
  Redis (memory)  |  APScheduler (updates)  |  Prometheus+Grafana (monitoring)
```

## Стек

| Компонент | Технология |
|-----------|-----------|
| Язык | Python 3.12 |
| Векторная БД | Qdrant |
| Объектное хранилище | MinIO (S3) |
| Память диалогов | Redis |
| LLM | Groq API (Llama 3.3 70B) / OpenAI / Ollama |
| Эмбеддинги | sentence-transformers (MiniLM / BGE / E5) |
| Реранкер | cross-encoder (ms-marco-MiniLM) |
| RAG-оркестрация | LangChain |
| Telegram | aiogram 3.x |
| Scheduler | APScheduler |
| Мониторинг | Prometheus + Loki + Grafana |

## Разработка

```bash
make test            # 99 юнит-тестов
make lint            # Проверка стиля (ruff)
make format          # Авто-форматирование
make eval            # Оценка качества RAG (30 вопросов, 5 метрик)
make experiments     # Сравнение моделей (эмбеддинги, реранкеры, LLM)
```

## Eval-метрики (RAGAS)

| Метрика | Значение | Описание |
|---------|----------|----------|
| Context Recall | 1.000 | Нужные документы найдены |
| Context Precision | 0.665 | Доля релевантных среди найденных |
| Answer Relevancy | 0.816 | Соответствие ответа вопросу |
| Faithfulness | 0.897 | Отсутствие галлюцинаций |
| Response Time | 1.53s | End-to-end latency |

## Деплой на сервер

```bash
# На VPS (Ubuntu 22.04+):
git clone <repo>
cd clinical-trials-rag
cp .env.example .env && nano .env   # вставить ключи

make prod-build    # собрать Docker-образ
make prod-up       # запустить все сервисы
make prod-seed     # загрузить данные
make prod-logs     # логи бота
```

Рекомендуемый сервер: 4 vCPU, 8GB RAM

## Структура проекта

```
src/
├── ingestion/       # API клиент, парсер, чанкер, эмбеддер, Qdrant, S3
├── retrieval/       # Гибридный retriever, cross-encoder реранкер
├── rag/             # RAG chain, промпты, conversation memory
├── bot/             # Telegram бот (aiogram)
├── scheduler/       # Периодическое обновление данных
├── evaluation/      # Eval датасет, метрики, скрипт экспериментов
└── observability/   # Prometheus метрики, логирование
scripts/             # CLI: seed_data, run_scheduler, run_experiments
tests/               # 99 юнит-тестов
infra/               # Prometheus, Grafana конфиги
deploy/              # Setup скрипт для deployment
```