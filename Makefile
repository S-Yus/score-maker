.PHONY: help test test-py test-frontend eval e2e dev-api dev-worker dev-frontend up up-gpu down logs

PYTHON ?= .venv/bin/python
PYTEST ?= .venv/bin/pytest
UVICORN ?= .venv/bin/uvicorn
DSM_CONFIG ?= config/default.yaml

help:
	@echo "Drum Score Maker — Available Targets:"
	@echo "  make test          Run all Python (src/*/tests) and frontend unit tests"
	@echo "  make eval          Run transcription & engraving evaluation harness"
	@echo "  make e2e           Run Playwright E2E tests (eval/e2e)"
	@echo "  make dev-api       Run FastAPI backend locally (without Docker)"
	@echo "  make dev-worker    Run pipeline worker locally (without Docker)"
	@echo "  make dev-frontend  Run Next.js frontend locally (without Docker)"
	@echo "  make up            Build and start all services via Docker Compose (CPU)"
	@echo "  make up-gpu        Build and start all services with NVIDIA GPU override"
	@echo "  make down          Stop and remove Docker Compose containers"
	@echo "  make logs          Tail Docker Compose service logs"

test: test-py test-frontend

test-py:
	$(PYTEST) src/separator/tests src/beat_tracker/tests src/transcriber/tests src/engraver/tests src/backend/tests

test-frontend:
	cd frontend && npm test

eval:
	$(PYTHON) -m eval.run_eval

e2e:
	$(PYTEST) eval/e2e

dev-api:
	DSM_CONFIG=$(DSM_CONFIG) $(UVICORN) src.backend.app:app --reload --host 0.0.0.0 --port 8000

dev-worker:
	DSM_CONFIG=$(DSM_CONFIG) $(PYTHON) -m src.backend.worker

dev-frontend:
	cd frontend && npm run dev

up:
	docker compose up --build -d

up-gpu:
	docker compose -f docker-compose.yml -f infra/docker-compose.gpu.yml up --build -d

down:
	docker compose down

logs:
	docker compose logs -f
