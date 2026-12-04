# Run the SIMS benchmarks

Use Linux or Ubuntu WSL and Python 3.12. Clone [SIMS](https://github.com/Thien-lee-44/SIMS) and run these commands in the checkout. Use a separate environment for each dependency group. The benchmarks are separate from the web application; the offline checks below do not require starting the API, web server or PostgreSQL.

```sh
git clone https://github.com/Thien-lee-44/SIMS.git
cd SIMS
export SIMS_ROOT="$PWD"
mkdir -p "$HOME/sims-runs" "$HOME/sims-venvs"
export SIMS_RUN_DIR="$HOME/sims-runs/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$SIMS_RUN_DIR"
```

Run the setup block once for a session, then choose the benchmark(s) below. Each output path under `SIMS_RUN_DIR` must be new; choose a fresh run directory for a repeat. Do not mix benchmark environments. Keep credentials, private source snapshots, model replies, scores and generated archives outside Git. The commands below assume Bash.

## Choose the check

| Benchmark | First offline command after installation | Full execution |
|---|---|---|
| AppleWorm | `pytest .../test_appleworm*.py` (see below) | CPU only |
| Digital Twin | `pytest .../digital_twin` (see below) | Model API and explicit budget; full offline integration needs the encoder |
| Native SIMS B1–B3 | `python benchmark.py preflight` | Exact external snapshot, then authorized model API |
| Incident architecture | `python -m unittest discover -s tests -v` | Prepared plan, authorized credential and budget |
| Interactive incident | `python3.12 benchmark.py` | Fixed replies offline; full study requires a separate authorized archive |

## 1. AppleWorm (no model API)

```sh
cd "$SIMS_ROOT"
python3.12 -m venv "$HOME/sims-venvs/appleworm"
source "$HOME/sims-venvs/appleworm/bin/activate"
python -m pip install -e './apps/api[checks,simulation,appleworm]'
python -m pytest apps/api/tests/evaluation/test_appleworm*.py -q
python -m incident_platform.experiments.appleworm generate --output "$SIMS_RUN_DIR/appleworm-inputs"
python -m incident_platform.experiments.appleworm run --data "$SIMS_RUN_DIR/appleworm-inputs" --output "$SIMS_RUN_DIR/appleworm-comparison" --jobs 3
python -m incident_platform.experiments.appleworm depth --data "$SIMS_RUN_DIR/appleworm-inputs" --output "$SIMS_RUN_DIR/appleworm-depth" --jobs 3
deactivate
```

Numerical simulations may take substantial CPU time. The optional external result reference is only needed to compare against previously saved results. See the [full guide](run_appleworm.md).

## 2. Digital Twin (six context methods)

```sh
cd "$SIMS_ROOT"
python3.12 -m venv "$HOME/sims-venvs/digital-twin"
source "$HOME/sims-venvs/digital-twin/bin/activate"
python -m pip install --require-hashes -r evaluation/digital_twin/requirements.lock
python -m pip install -e './apps/api[digital-twin,checks]'
python -m pytest apps/api/tests/experiment_runs/digital_twin -q
export DT_BENCHMARK_DIR="$SIMS_RUN_DIR/digital-twin"
python -m incident_platform.experiments.digital_twin --root "$DT_BENCHMARK_DIR" generate
python -m incident_platform.experiments.digital_twin --root "$DT_BENCHMARK_DIR" prepare
python -m incident_platform.experiments.digital_twin --root "$DT_BENCHMARK_DIR" validate
python -m incident_platform.experiments.digital_twin --root "$DT_BENCHMARK_DIR" self-test
deactivate
```

The first test command can skip the real encoder integration check if its cache is absent. To repeat only the integration-enabled test suite after preparation, run `DT_BENCHMARK_TEST_CACHE="$DT_BENCHMARK_DIR/cache" python -m pytest apps/api/tests/experiment_runs/digital_twin -q` in the active Digital Twin environment. Preparation downloads and verifies the pinned MiniLM encoder (network required, no language-model API calls). The subsequent self-test uses that cache. Follow the [full guide](run_digital_twin.md) to configure the provider and explicit spending profile before paid `check-api`, `run` or `resume`. Scoring and export are offline.

## 3. Native SIMS B1–B3 (external source snapshot required)

```sh
cd "$SIMS_ROOT/evaluation/b123_benchmark"
python3.12 -m venv "$HOME/sims-venvs/b123"
source "$HOME/sims-venvs/b123/bin/activate"
python -m pip install -r harness/sims-b123-benchmark/requirements.txt
python benchmark.py --help
```

Obtain the exact 548-file native source snapshot from the separately distributed runnable archive. The snapshot contains the incident_platform package and is checked by hash. The current SIMS application checkout is not equivalent. Once extracted outside Git:

```sh
export SIMS_B123_NATIVE_SOURCE_ROOT=/absolute/path/to/extracted/source/native
python benchmark.py preflight
python -m unittest discover -s tests -v
deactivate
```

Without that external snapshot, preflight and tests are blocked. See the [native benchmark guide](../../evaluation/b123_benchmark/README.md) for saved-run scoring and explicitly authorized paid runs.

## 4. Independent incident architecture

```sh
cd "$SIMS_ROOT/evaluation/incident_architecture_benchmark"
python3.12 -m venv "$HOME/sims-venvs/incident-architecture"
source "$HOME/sims-venvs/incident-architecture/bin/activate"
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m architecture_study.prepare --destination "$SIMS_RUN_DIR/incident-architecture-check"
python -m architecture_study.runner check --root "$SIMS_RUN_DIR/incident-architecture-check"
deactivate
```

Preparation and checking do not authorize paid execution. Use the [full guide](../../evaluation/incident_architecture_benchmark/README.md) for the checked plan digest, credential file and spending controls.

## 5. Interactive incident benchmark

```sh
cd "$SIMS_ROOT/evaluation/incident_interaction_benchmark"
python3.12 benchmark.py
python3.12 benchmark.py scripted-run --profile expanded_cases
python3.12 benchmark.py scripted-run --profile shared_action_context
python3.12 benchmark.py scripted-run --profile new_operating_situations
python3.12 -m unittest discover -s tests -v
```

These fixed-reply checks require no provider SDK or credentials. Full paid campaigns require the separate authorized archive with the original manifest and private reference files. See the [full guide](../../evaluation/incident_interaction_benchmark/README.md).

## Application and general checks

For the API, web UI, PostgreSQL, and CI, follow [Run SIMS](../operations/run_sims.md). For the building simulation, use [Run a building exercise](../operations/run_building_demo.md) and [Configure building analysis](../operations/configure_building_analysis.md). Do not treat a successful unit test as a reproduced research result or permission to control equipment.
