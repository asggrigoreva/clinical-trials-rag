#!/usr/bin/env bash
# ── Server setup script for Clinical Trials RAG ──
#
# Run on a fresh Ubuntu 22.04+ VPS:
#   curl -sSL https://raw.githubusercontent.com/<user>/clinical-trials-rag/main/deploy/setup.sh | bash
#
# Or manually:
#   scp deploy/setup.sh user@server:~/
#   ssh user@server 'bash setup.sh'

set -euo pipefail

echo "=== Clinical Trials RAG: Server Setup ==="

# ── 1. Install Docker ────────────────────────────────
if ! command -v docker &> /dev/null; then
    echo "Installing Docker..."
    curl -fsSL https://get.docker.com | sh
    sudo usermod -aG docker "$USER"
    echo "Docker installed. You may need to log out and back in for group changes."
else
    echo "Docker already installed: $(docker --version)"
fi

# ── 2. Install Docker Compose plugin ─────────────────
if ! docker compose version &> /dev/null; then
    echo "Installing Docker Compose plugin..."
    sudo apt-get update
    sudo apt-get install -y docker-compose-plugin
else
    echo "Docker Compose already installed: $(docker compose version)"
fi

# ── 3. Create project directory ──────────────────────
PROJECT_DIR="$HOME/clinical-trials-rag"
echo "Project directory: $PROJECT_DIR"

if [ ! -d "$PROJECT_DIR" ]; then
    echo "Clone your repo first:"
    echo "  git clone https://github.com/<user>/clinical-trials-rag.git $PROJECT_DIR"
    echo "Then run this script again from inside the project directory."
    exit 1
fi

cd "$PROJECT_DIR"

# ── 4. Create .env if not exists ─────────────────────
if [ ! -f .env ]; then
    echo "Creating .env from template..."
    cp .env.example .env
    echo ""
    echo "⚠️  IMPORTANT: Edit .env and set at minimum:"
    echo "   - LLM_API_KEY (Groq API key)"
    echo "   - TELEGRAM_BOT_TOKEN (from @BotFather)"
    echo ""
    echo "  nano .env"
    echo ""
    exit 0
fi

# ── 5. Build and start ──────────────────────────────
echo "Building Docker images..."
docker compose build

echo "Starting infrastructure..."
docker compose up -d

echo "Waiting for services to be healthy..."
sleep 15

# ── 6. Seed initial data ─────────────────────────────
echo ""
echo "=== Seeding initial data ==="
echo "This will load clinical trials from ClinicalTrials.gov"
echo ""
docker compose run --rm seed python -m scripts.seed_data --max-pages 5

echo ""
echo "=== Setup Complete ==="
echo ""
echo "Services running:"
docker compose ps
echo ""
echo "URLs:"
echo "  Grafana:    http://$(hostname -I | awk '{print $1}'):3000  (admin/admin)"
echo "  Prometheus: http://$(hostname -I | awk '{print $1}'):9090"
echo "  MinIO:      http://$(hostname -I | awk '{print $1}'):9001  (minioadmin/minioadmin)"
echo ""
echo "Telegram bot is running. Find it in Telegram and send /start"
echo ""
echo "Useful commands:"
echo "  docker compose logs -f bot        # bot logs"
echo "  docker compose logs -f scheduler  # scheduler logs"
echo "  docker compose restart bot        # restart bot"
echo "  docker compose down               # stop everything"
echo "  docker compose down -v            # stop and delete data"
