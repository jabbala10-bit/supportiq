# Makefile — SupportIQ developer workflow
.PHONY: install dev api ui test test-unit test-integration test-e2e \
        lint format typecheck security-scan check \
        docker-up docker-down models ingest clean help

install:
	pip install -r requirements.txt

dev:
	pip install -r requirements-dev.txt
	pre-commit install

api:
	uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

ui:
	python src/ui/app.py

# ── Testing ───────────────────────────────────────────────────────────────────

test:
	pytest tests/ --cov=src --cov-report=term-missing --cov-report=html

test-unit:
	pytest tests/unit/ -v --timeout=30

test-integration:
	pytest tests/integration/ -v --timeout=60

test-e2e:
	pytest tests/e2e/ -v --timeout=120

# ── Code Quality ──────────────────────────────────────────────────────────────

lint:
	ruff check src/ tests/

format:
	ruff format src/ tests/

typecheck:
	mypy src/

security-scan:
	bandit -r src/ -c pyproject.toml
	safety check -r requirements.txt

check: lint typecheck security-scan
	@echo "✅ All checks passed"

# ── Infrastructure ────────────────────────────────────────────────────────────

docker-up:
	docker compose -f deployment/docker/docker-compose.yml up -d

docker-down:
	docker compose -f deployment/docker/docker-compose.yml down

docker-logs:
	docker compose -f deployment/docker/docker-compose.yml logs -f

models:
	@echo "⬇️  Pulling required models..."
	ollama pull qwen2.5:7b
	ollama pull nomic-embed-text
	@echo "✅ Models ready"

ingest:
	@echo "📄 Ingesting knowledge base PDFs..."
	python -m src.scripts.ingest_docs --docs-dir ./data/knowledge_base/

# ── Cleanup ───────────────────────────────────────────────────────────────────

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	find . -name ".coverage" -delete 2>/dev/null || true

help:
	@echo ""
	@echo "SupportIQ — Developer Commands"
	@echo "═════════════════════════════"
	@echo "  make dev           Install dev dependencies"
	@echo "  make api           Start FastAPI (hot reload)"
	@echo "  make ui            Start Gradio UI"
	@echo "  make test          All tests + coverage"
	@echo "  make test-unit     Unit tests only (~5s)"
	@echo "  make lint          Ruff lint"
	@echo "  make format        Ruff auto-format"
	@echo "  make typecheck     mypy"
	@echo "  make security-scan bandit + safety"
	@echo "  make docker-up     Start infrastructure"
	@echo "  make models        Pull Ollama models"
	@echo "  make ingest        Ingest PDF knowledge base"
	@echo ""
