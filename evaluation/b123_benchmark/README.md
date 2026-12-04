# SIMS B1–B3 benchmark

Compare incident reasoning on the same evidence, sources and cutoff with B1
(normalized evidence), B2 (IncidentState) and B3 (fixed roles over IncidentState).
The recorded plan has 360 episodes. Each workflow has 24 development episodes
and 96 holdout episodes from 48 variants with two repetitions. The checks
use gpt-6-luna, Standard service tier, the recorded source and output checks,
and the same Digital Twin and SOP data for all three workflows.

## Setup in Linux or WSL

Open a Linux or Ubuntu WSL shell in this directory. With Python 3.12 installed,
create an environment and install the pinned dependencies.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r harness/sims-b123-benchmark/requirements.txt
python benchmark.py --help
```

The help command is available without the external snapshot. Do not run preflight, tests, or a paid command until the exact native source has been supplied.

The runnable ZIP includes all 548 native files under `source/native`. This
snapshot was checked by source hash when the benchmark ran. The original Git
base is `44475572810921c2fecb315616d799e89f971cad`. The native files contain
additional working-tree changes. Use the exact snapshot even if the Git
checkout is at the same base. With the Git version of the benchmark, extract
`source/native` from the separate runnable or results ZIP and pass that
directory to `--native-source` before the subcommand.

```sh
export SIMS_B123_NATIVE_SOURCE_ROOT=/absolute/path/to/extracted/source/native
python benchmark.py preflight
python -m unittest discover -s tests -v
```

The environment variable is inherited by the test subprocess. Set it before running `unittest` or importing the benchmark harness. The example uses an absolute path; a missing or mismatched snapshot is a setup failure, not a benchmark score. The public checkout does not contain the 548-file snapshot; the current app source is not a substitute. Keep the extracted snapshot outside Git.

## Score saved runs offline

Point at the directory containing the results ZIP's `runs/` and its
`settings.json`. Choose a new output directory outside the saved results.
Scoring keeps each planned ID, including unexecuted entries, and writes the raw
scorer view and the separately labelled disputed-reference view. The latter
leaves disputed content metrics blank for `air_handler_fan_fault.conflicting`.
The synthetic references support comparison. They have not been independently
reviewed for operational correctness.

```sh
python benchmark.py score --results-dir /path/to/extracted/results \
  --output-dir /path/to/new/scores
```

## Run a new comparison

The `run` command makes paid requests. Use it only after approving the recorded
plan and an explicit USD limit. Set `API_TOKEN` in your shell or make a private
`harness/sims-b123-benchmark/.env` using `.env.example`. Use a new directory
for a new batch and keep it private. The files there include model requests
and replies. Keep the directory to continue work after an interruption.

```sh
python benchmark.py run --output-dir /path/to/new/runs --budget-usd 10
```

The command takes a single Linux file lock and checks the exact source and plan.
It uses the provider's input count and maximum response length to reserve cost
before each paid request. The upper estimate uses the recorded rate card.
Confirm rates if reproducing on another date. The provider controls the model
alias. Its reported model revision must stay the same within each batch.
The runner continues after proved model-output rejections without changing
native checks. It skips valid saved attempts and stops for manual review
before sending anything when an earlier charge, response or partial attempt
cannot be verified. It never resubmits such an attempt automatically.

The separate runnable ZIP contains the original study controllers under
`reproduction/`. Those files refer to the original machine paths and
authorizations. The original requests, replies, results and operator review
are distributed separately.
