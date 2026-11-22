# Smart Incident Management System

Smart Incident Management System (SIMS) is a research-oriented platform for incident decision support in smart buildings and campuses. It combines structured incident evidence, a versioned shared incident state, standard operating procedures (SOPs), Digital Twin context, and agent-based reasoning.

> **Project status:** This repository is under active development. The default FastAPI application currently exposes a health-check endpoint; the React frontend is a starter screen. Research components and experiments in the codebase are not automatically enabled as production features.

## What the project explores

SIMS focuses on incidents such as fire or smoke events and equipment or utility abnormalities. It assumes upstream detection has already converted sensor readings, images, or field reports into normalized evidence.

The research compares four decision-making configurations:

| Configuration | Approach |
| --- | --- |
| **B1** | Single agent using raw evidence |
| **B2** | Single agent using structured incident state |
| **B3** | Fixed five-role multi-agent workflow |
| **B4** | Adaptive multi-agent coordination driven by incident state |

Across these configurations, the design emphasizes evidence provenance, consistent state transitions, SOP-grounded recommendations, and reproducible evaluation.

## Technology

- **Backend:** Python 3.12, FastAPI, Pydantic
- **Frontend:** React, TypeScript, Vite
- **Database:** PostgreSQL, SQLAlchemy, Alembic
- **Testing:** pytest and Playwright
- **Local infrastructure:** Docker Compose
- **Inference:** Provider-independent interfaces with opt-in adapters

## Getting started

### Prerequisites

Install Python 3.12, Node.js with npm, and Git. Docker with Docker Compose is required only for local PostgreSQL workflows.

### 1. Run the backend

From the repository root:

```bash
cd apps/api
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
uvicorn incident_platform.main:app --reload
```

On Windows, activate the virtual environment with `.venv\Scripts\activate` instead.

The API runs locally at `http://127.0.0.1:8000`. Check that it is responding:

```bash
curl http://127.0.0.1:8000/health
```

Expected response:

```json
{"status":"ok"}
```

FastAPI's interactive API documentation is available at `http://127.0.0.1:8000/docs`. This URL is served by FastAPI; it does not depend on a repository `docs/` folder.

### 2. Run the frontend

Open a separate terminal from the repository root:

```bash
cd apps/web
npm install
npm run dev
```

Open the local URL printed by Vite (normally `http://localhost:5173`). The current page is a development placeholder, not a complete incident-management dashboard.

### 3. Start PostgreSQL when needed

From the repository root:

```bash
docker compose up -d postgres
```

The Compose service uses PostgreSQL 16 and exposes port `5432`. Stop it with:

```bash
docker compose down
```

The `.env.example` file lists example environment variables, including `DATABASE_URL` and `TEST_DATABASE_URL`. Configure the variables needed by your workflow in your local environment and never commit credentials. The default health-check endpoint does not require a database connection.

## Running checks

After installing the backend development dependencies, run its unit tests from `apps/api`:

```bash
python -m pytest -q tests
ruff check .
mypy src
```

For frontend checks, run these commands in `apps/web`:

```bash
npm run lint
npm run build
```

The PostgreSQL integration tests under `tests/integration/postgresql` are separate from the backend unit-test suite. They require a running PostgreSQL instance and an explicitly configured `TEST_DATABASE_URL` pointing to a **disposable test database**, never a production database.

From the repository root, with the backend package installed and the test database configured:

```bash
python -m pytest -q tests/integration/postgresql
```

Playwright end-to-end tests can be run from `apps/web` using `npm run test:e2e` after installing the required Playwright browsers.

## Optional inference integration

The backend includes an opt-in OpenAI Responses HTTP adapter at `apps/api/src/incident_platform/inference/openai_responses.py`. It is not enabled by default. A calling application must explicitly provide its model settings, inference limits, tool registry, and credentials. The adapter returns outputs for validation and does not execute tools itself.

## License

No license file is currently included in this repository. Do not assume permission to redistribute or reuse the code outside the terms granted by the repository owner.
