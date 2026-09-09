.PHONY: help up down logs ps build rebuild install test lint typecheck \
        cycle screen api web stack stack-down clean

help:
	@echo "AlphaDesk"
	@echo ""
	@echo "  Containers (no local Python or Node needed)"
	@echo "    make stack       build and run everything: db, redis, api, ui"
	@echo "    make logs        follow the logs"
	@echo "    make ps          what is running"
	@echo "    make stack-down  stop everything"
	@echo "    make rebuild     rebuild the images after a dependency change"
	@echo "    make typecheck   typecheck the frontend in a container"
	@echo ""
	@echo "  Databases only (for running the app locally)"
	@echo "    make up          start TimescaleDB + Redis"
	@echo "    make down        stop them"
	@echo ""
	@echo "  Local (needs Python 3.11+, and Node for the frontend)"
	@echo "    make install     install backend, and frontend if npm is present"
	@echo "    make test        run the backend test suite"
	@echo "    make lint        ruff"
	@echo "    make screen      stages 1+2 only, no LLM - instant sanity check"
	@echo "    make cycle       one full analysis cycle, prints the Top 10"
	@echo "    make api         REST + WebSocket server on :8000"
	@echo "    make web         React dev server on :5173"
	@echo ""
	@echo "  The app runs without Postgres or Redis - it falls back to an"
	@echo "  in-process store and cache, and says so in the logs."

# ------------------------------------------------------------------ containers

stack:
	docker compose up -d --build
	@echo ""
	@echo "  UI       http://localhost:5173"
	@echo "  API      http://localhost:8000/docs"
	@echo "  Postgres localhost:5433   Redis localhost:6380"

stack-down:
	docker compose down

build:
	docker compose build

rebuild:
	docker compose build --no-cache

logs:
	docker compose logs -f --tail 100

ps:
	docker compose ps

typecheck:
	docker compose run --rm --no-deps frontend npm run typecheck

# ------------------------------------------------------------- databases only

up:
	docker compose up -d db redis

down:
	docker compose stop db redis

# -------------------------------------------------------------------- local

install:
	cd backend && pip install -e ".[dev]"
	@command -v npm >/dev/null 2>&1 && (cd frontend && npm install) || echo "node not found - skipping frontend install"

test:
	cd backend && python -m pytest tests/ -q

lint:
	cd backend && ruff check alphadesk tests

screen:
	cd backend && python -m alphadesk.cli screen

cycle:
	cd backend && python -m alphadesk.cli cycle

api:
	cd backend && python -m alphadesk.cli api

web:
	cd frontend && npm run dev

clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -prune -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .ruff_cache -prune -exec rm -rf {} + 2>/dev/null || true
