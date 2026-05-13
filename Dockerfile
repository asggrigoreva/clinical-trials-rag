FROM python:3.12-slim

WORKDIR /app

# System dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends curl && \
    rm -rf /var/lib/apt/lists/*

# Python dependencies
COPY pyproject.toml .
RUN pip install --no-cache-dir ".[dev]"

# Application code
COPY src/ src/
COPY scripts/ scripts/

# Embedding model will be downloaded on first run and cached
ENV HF_HOME=/app/.cache/huggingface
ENV PYTHONUNBUFFERED=1

EXPOSE 8000

CMD ["python", "-m", "src.bot.app"]
