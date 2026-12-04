# Smart Incident Management System (SIMS)

SIMS helps operators review incident evidence, maintain incident state, consult standard operating procedures (SOPs) and Digital Twin context, and review recommendations. Physical actions remain with the operator.

## Start the application

Use Linux or WSL, Git, Make, Python 3.12 and Node.js 22. Docker is needed for PostgreSQL and the building simulation. Clone the public repository and enter its root:

```sh
git clone https://github.com/Thien-lee-44/SIMS.git
cd SIMS
```

From the repository root:

```sh
python3.12 -m venv apps/api/.venv
source apps/api/.venv/bin/activate
python -m pip install -e './apps/api[checks]'
make backend
```

In a second shell, verify the API and start the web app:

```sh
curl --fail --silent --show-error http://127.0.0.1:8000/health
cd apps/web
npm ci
npm start
```

The health reply is `{"status":"ok"}`. Open the URL printed by Vite. Basic startup needs neither PostgreSQL nor a model key. See [Run SIMS](docs/operations/run_sims.md) for operator access, environment settings, PostgreSQL and checks. Use [.env.example](.env.example) for configuration names. Keep credentials outside Git.

## Repository layout

| Path | Purpose |
|---|---|
| [apps/api](apps/api/) | Python API and backend |
| [apps/web](apps/web/) | Web application |
| [digital_twin](digital_twin/) | Building context data |
| [sops](sops/) | Standard operating procedures |
| [scenarios](scenarios/) | Scenario inputs |
| [simulation](simulation/) | Building models and simulation configuration |
| [run_data](run_data/) and [evaluation](evaluation/) | Inputs for executable checks and evaluation |
| [tests](tests/) | Database and integration checks |
| [docs](docs/) | Setup, operation and technical reference |

## Database and building simulation

With Docker Compose installed, `make start-database` starts the local PostgreSQL service. Apply migrations with the API virtual environment active and a configured `DATABASE_URL`; see [database setup](docs/architecture/save_incident_history.md#set-up-and-test-postgresql) for the exact commands.

For the building demo, install the simulation extra, prepare the building models and then follow [Run a building exercise](docs/operations/run_building_demo.md). The demo does not automatically prepare FMUs or configure a model provider.

## Run benchmarks

Start with the [benchmark quickstart](docs/run_guides/run_benchmarks.md). Each benchmark has its own input and execution rules.

| Benchmark | Run guide | Offline availability |
|---|---|---|
| AppleWorm | [Guide](docs/run_guides/run_appleworm.md) | Numerical runs and tests |
| Digital Twin | [Guide](docs/run_guides/run_digital_twin.md) | Generated inputs and offline tests; encoder download for full integration |
| Native SIMS B1–B3 | [Guide](evaluation/b123_benchmark/README.md) | Requires the exact external native source snapshot |
| Independent incident architecture | [Guide](evaluation/incident_architecture_benchmark/README.md) | Tests and launch-plan checks |
| Interactive incident benchmark | [Guide](evaluation/incident_interaction_benchmark/README.md) | Fixed-reply runs and tests |

Keep generated outputs, model credentials, private references, and result archives outside the checkout. Live model runs may incur charges; follow each benchmark's approval and budget checks.

## Checks

With the API environment active, install the simulation extra before running the general backend tests: `python -m pip install -e './apps/api[checks,simulation]'`. Run `make test` and `make lint`. Benchmark-specific tests use their own environments in the benchmark guide. For the web build, run `npm run build` in `apps/web`. See the [operations guide](docs/operations/run_sims.md#run-the-full-checks) for CI and database checks.
