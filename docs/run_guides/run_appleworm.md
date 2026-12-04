# Run AppleWorm comparisons

The `run` command compares the two-step AppleWorm policy with ECED, EffECXtive,
information gain and one-step value of information. The five methods share their
Bayesian model, observations, source classes, costs, stop rule and room checks. Only
the first-action ranking changes. The separate `depth` command compares planning depth.

The default input plan contains 216 simulated physical episodes: 180 faults and 36
normal cases. Four observation conditions, three budgets and five methods schedule
12,960 method records, plus 864 automatic-reading records. Repeating an episode under
different settings does not make it a new independent incident.

## Install and run

Use Python 3.12 or later on Linux. Start in the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e './apps/api[appleworm]'
python -m incident_platform.experiments.appleworm run \
  --output "$HOME/sims-runs/appleworm" --jobs 3
```

Choose an output folder that does not exist. A repeated command must use a different
folder. The optional `appleworm` dependency group pins the numerical packages for this
experiment without changing the app's existing dependency ranges.

No API key, model call, database, server or BOPTEST session is needed. This command
does not run the four Ho Chi Minh City service cases. CPU limits use Linux process
timers. Each worker uses one numerical-library thread; use one to three workers.

## Input, flow and output

| Step | What the command does |
|---|---|
| Check setup | Read `evaluation/appleworm/protocol.json`, check costs and thresholds against the implementation, and check the three building design hashes. |
| Generate input | Build training signatures, normal calibration, test observations and scoring answers from the recorded seeds. Check the scientific fields against `input_reference.json`. |
| Repeat each case | Read the common past observations, choose one point and sample time, receive that value when its time arrives, update the posterior, then choose again or stop. |
| Score | Keep correct, wrong, undecided and time-limited attempts. Calculate room tracking from the posterior available at the start of each time interval. |
| Summarize | Write paired bootstrap intervals, primary McNemar tests and tables by condition, budget, source and layout. The five-method analysis uses Holm adjustment for its four primary comparisons. |
| Compare when requested | With `--reference`, compare results with separately supplied reference files. Without it, record the comparison as `not_requested`. |

Truth records and future observations are not passed to a ranking function. A policy
receives its current posterior and allowed actions. The replay passes only the chosen
point value to the posterior update. A missing reading still spends its declared budget.
Physical values, scoring answers and numerical arrays stay separate on disk.

| Path within the output folder | Contents |
|---|---|
| `run_started.json`, `run_finished.json` | Run ID, times, code hashes, available Git commit, dependency versions and completion counts. |
| `planned_attempts.csv`, `run_failed.json` | Every planned identity; an unexpected failure writes a separate failure record and raises the error. |
| `inputs/` | Generated inputs when `--data` was not supplied. |
| `input_check.json` | Checks of the scientific fields used by the model and scoring. |
| `results/rows/` | Per-case decisions, read order, simulated time, room measures and CPU/elapsed process time for completed groups. |
| `results/attempts/` | Each completed case is written immediately, so a later group failure does not erase it. |
| `results/logs/` | Selection, arrival, posterior, decision and room-watch events with simulated timestamps. |
| `results/automatic/` | Automatic-reading results for the five-method run. |
| `summary/` | Generated CSV and JSON tables. |
| `report_comparison.json` | External reference comparison, or `not_requested` when no reference was supplied. |

## Reuse inputs or rebuild tables

Generate inputs without running methods:

```bash
python -m incident_platform.experiments.appleworm generate \
  --output "$HOME/sims-runs/appleworm-inputs"
```

Use those inputs for a full run; their scientific fields are checked before use:

```bash
python -m incident_platform.experiments.appleworm run \
  --data "$HOME/sims-runs/appleworm-inputs" \
  --output "$HOME/sims-runs/appleworm-repeat" --jobs 3
```

Rebuild the five-method tables from an existing run:

```bash
python -m incident_platform.experiments.appleworm summarize \
  --results "$HOME/sims-runs/appleworm/results" \
  --data "$HOME/sims-runs/appleworm/inputs" \
  --output "$HOME/sims-runs/appleworm-tables"
```

All commands accept `--inputs PATH` before the subcommand when the settings are stored
outside the repository root. Keep generated inputs, results, logs, plots and report
files outside Git. The repository contains the runnable code, designs and input plans.

## Compare planning depths

The `depth` command uses the same input model, source classes, costs, thresholds and
total budgets. It schedules three arms across the 216 episodes, four observation
conditions and three budgets, for 7,776 arm records. Arm order rotates within each group.

| Arm | Action ranking | Continue or stop |
|---|---|---|
| `one_step` | Read and wait cost plus expected stop risk after one action | Compare that one-step value with the current stop risk |
| `two_steps` | Include the best conditional second action or stop | Compare that two-step value with the current stop risk |
| `one_step_shared_stop` | Same ranking as `one_step` | Use the two-step continuation value for the selected action |

Every arm continues only when its continuation value is lower than the current stop
risk by the common numerical tolerance. All arms plan again after receiving a reading
and may spend the full total budget. One step does not mean one allowed reading for the
whole episode. The third arm still pays for the second-step calculation.

```bash
python -m incident_platform.experiments.appleworm depth \
  --output "$HOME/sims-runs/appleworm-depth" --jobs 3
```

To reuse inputs from an earlier run:

```bash
python -m incident_platform.experiments.appleworm depth \
  --data "$HOME/sims-runs/appleworm/inputs" \
  --output "$HOME/sims-runs/appleworm-depth-repeat" --jobs 3
```

Settings are in `evaluation/appleworm/depth_plan.json`. Decision logs name
`ranking_horizon_steps` and `stop_horizon_steps`; `continuation_values` holds the
action values used by the stop calculation. The depth summary contains:

| File | Contents |
|---|---|
| `depth_counts.csv` | Counts, reading budgets, room measures and CPU by condition, budget and group. |
| `depth_primary.json` | One-step minus two-step source accuracy at base condition and budget six. |
| `depth_stop_rule_sensitivity.json` | One-step ranking with shared stop, compared with two steps. |
| `depth_paired.csv`, `depth_estimates.csv` | Paired differences and per-arm estimates with episode bootstrap intervals. |
| `depth_by_source.csv`, `depth_by_layout.csv` | Source and layout results. |
| `depth_summary.json` | Episode and record counts, pairing rules and analysis limits. |

## Supply an external result reference

Reference results are supplied separately with the results archive. Extract its
reference folder outside the repository. That folder must contain both:

- `report_reference.json`, which defines the compared fields and expected records;
- `report_case_checks.csv`, which contains per-case quality fingerprints.

Both `run` and `depth` accept an optional `--reference PATH`. For example:

```bash
python -m incident_platform.experiments.appleworm run \
  --reference "$HOME/sims-results/appleworm/reference" \
  --output "$HOME/sims-runs/appleworm-checked" --jobs 3

python -m incident_platform.experiments.appleworm depth \
  --reference "$HOME/sims-results/appleworm/reference" \
  --output "$HOME/sims-runs/appleworm-depth-checked" --jobs 3
```

The five-method command checks its method and automatic-reading records. The depth
command checks the two-step arm, which has 2,592 planned records. Without `--reference`,
both commands still generate or load inputs, run methods and write summary tables;
the reference check is `not_requested`, not a successful match.

To compare saved five-method results without running the methods again, `compare`
requires `--reference`:

```bash
python -m incident_platform.experiments.appleworm compare \
  --results "$HOME/sims-runs/appleworm/results" \
  --reference "$HOME/sims-results/appleworm/reference" \
  --output "$HOME/sims-runs/appleworm-repeat-check.json"
```

A completed comparison exits with code 2 if its results differ from the supplied
reference. CPU and elapsed process time are excluded from quality equality checks.
Quality fingerprints round numeric values to twelve decimal places; saved result
values stay unrounded. Inspect any changed case before interpreting the difference.

## Method scope

The input seed text `sims-multiaxis-v2` and opaque `mx2` case prefix identify the existing
input set; they are not new release names. Long RNG seeds are written as decimal strings
to meet the repository JSON number rules, then read as integers when used.

The experiment calls the report's shared-factor model across rooms served by one air
handler. It imports current reading data types but does not call the application's
per-room selector or continuous alarm detector. Its reject cost, source classes,
time grid and total budget differ from those application components.

The depth study is exploratory on the existing report episodes. Its pointwise intervals
describe episode variation within the supplied layouts, not independent new buildings.
Replay time and additional point budgets are simulated. CPU measures policy work and
excludes common model fitting; one run is not a repeated hardware timing experiment.
Research interpretation, measured result tables, figures and PDFs are delivered
separately from this code and run guide.
