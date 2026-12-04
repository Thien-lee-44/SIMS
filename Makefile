.PHONY: test lint backend frontend start-database stop-database building-demo

PYTHON ?= python
BUILDING_WORK_DIR ?=
BUILDING_ANALYSIS_SETUP ?=
BUILDING_SIMULATION_PROJECT ?= sims-building-simulation
export BUILDING_WORK_DIR BUILDING_ANALYSIS_SETUP BUILDING_SIMULATION_PROJECT

DEMO_DATABASE_URL := postgresql+asyncpg://incident:incident@127.0.0.1:5432/incident

backend:
	cd apps/api && $(PYTHON) -m uvicorn incident_platform.main:app --reload --no-access-log

frontend:
	cd apps/web && npm start

test:
	cd apps/api && $(PYTHON) -m pytest

lint:
	cd apps/api && $(PYTHON) -m ruff check src tests && $(PYTHON) -m mypy src

start-database:
	docker compose up -d postgres

stop-database:
	docker compose down

building-demo:
	@test -n "$$BUILDING_WORK_DIR" && test -d "$$BUILDING_WORK_DIR" || { \
		echo "Set BUILDING_WORK_DIR to the folder with the prepared building models." >&2; exit 2; }
	docker compose up -d --wait --wait-timeout 60 postgres
	cd apps/api && DATABASE_URL="$(DEMO_DATABASE_URL)" $(PYTHON) -m alembic upgrade head
	cd apps/web && npm ci && npm run build
	docker compose -f simulation/boptest/compose.yaml -p "$$BUILDING_SIMULATION_PROJECT" up -d
	@published_address=$$(docker compose -f simulation/boptest/compose.yaml -p "$$BUILDING_SIMULATION_PROJECT" port web 80) && test -n "$$published_address" || exit 1; \
	set --; \
	if [ -n "$$BUILDING_ANALYSIS_SETUP" ]; then set -- --analysis-setup "$$BUILDING_ANALYSIS_SETUP"; fi; \
	DATABASE_URL="$(DEMO_DATABASE_URL)" $(PYTHON) -m incident_platform.buildings serve-demo \
		simulation/building_catalog.json "$$BUILDING_WORK_DIR" apps/web/dist \
		--address "http://$$published_address" \
		--database-env DATABASE_URL --collect-every 10 "$$@"
