# Compare runs with and without Digital Twin context

Use this guide to run the same test cases with and without Digital Twin
context. The runner prepares both conditions, saves the original run records and
exports the results. Use the quick setup for exploratory work. For a controlled
comparison, review the model settings, data sources and call limits first.
Read the completed records before reporting results.

## Set up a comparison

Use the Python environment from [Run SIMS and its checks](../operations/run_sims.md). Start in the checkout with a PostgreSQL database that has the [repository schema](../architecture/save_incident_history.md#set-up-and-test-postgresql).

<a id="gemini-exploratory-run-no-profile-json"></a>

### Try a comparison with Gemini

Keep your existing `DATABASE_URL` for the migrated PostgreSQL database and
`API_KEY` for Gemini in the checkout's Git-ignored `.env`. If the same
variables are already in the process environment, those values take precedence.
Do not pass the key on the command line or use placeholder values from
`.env.example`.

From the checkout with the virtual environment active, set `MODEL` to the exact
Gemini model ID available to your key (without a `models/` prefix):

```sh
MODEL='YOUR_GEMINI_MODEL_ID'
WORK="$HOME/sims-case-runs/gemini"

python -m incident_platform.experiments campaign run \
  --gemini-model "$MODEL" --work "$WORK" --max-attempts-per-condition 3

python -m incident_platform.experiments campaign export \
  --work "$WORK" --output "$WORK/scores-first.json"
```

The first command saves and locks both plans and starts real provider calls. Gemini
must return the exact `modelVersion` in the plan. By default it must match
`--gemini-model`. If you already know that Gemini returns a different exact
version for the requested ID, use `--gemini-resolved-model MODEL_VERSION` on the
first run in a new work directory. A different model or expected version
needs a different work directory; there is no wildcard matching.

The limit allows at most three attempts per Digital Twin condition. The saved
settings allow up to eight model calls per attempt, or 48 calls across both
conditions. Check the provider allowance first. To run more cases, use
`status` to find the missing ones and follow [Run selected cases](#run-selected-cases).
Keep each report under a new file name.

The two Digital Twin conditions use the same requested generation settings saved in the plan. The
export's `settings_evidence` marks this as exploratory: Gemini does not attest
its effective settings. Read measured coverage and observed metrics from the
report. `exploratory_paired_telemetry` summarizes durations and available token
counts for completed pairs. Missing pairs and unsupported scores are not evidence
of a Digital Twin benefit.

<a id="openai-gpt-exploratory-run-no-profile-json"></a>

### Run an exploratory comparison with OpenAI

Use the migrated PostgreSQL database. In the checkout's
Git-ignored `.env`, keep `DATABASE_URL` and set `API_KEY` to a **direct OpenAI
API key** for the commands below, not a Gemini or 9Router key. If the same names
are already set in the shell, those values take precedence. If the existing
`API_KEY` must stay on Gemini, put the OpenAI key in `OPENAI_API_KEY` and leave out
`--key-env API_KEY` on a **new** OpenAI setup. Never include key values in CLI
arguments. OpenAI access and billing are managed by the API account; the
runner does not create keys, add credit or configure a router.

From the checkout with the virtual environment active, run B1–B3 separately
for each model and export after each run:

```sh
for MODEL in gpt-6-luna gpt-6-sol gpt-5.6-sol; do
  WORK="$HOME/sims-case-runs/$MODEL-available-dt"
  python -m incident_platform.experiments campaign run \
    --openai-model "$MODEL" --key-env API_KEY --work "$WORK" || break
  python -m incident_platform.experiments campaign export \
    --work "$WORK" --output "$WORK/scores-b1-b3-$(date +%Y%m%d-%H%M%S).json" || break
done
```

`run` makes API calls that may cost money. Use `prepare` with the same options to write the plan without calling the model. The returned model identity must match
the exact model saved in the plan. Use a new work directory for each execution.
Use `status` and `export` to read the files saved by earlier runs. This run requests at most one tool
call per response and disables tool selection after the planned round or attempt
budget is exhausted.

The saved source policy keeps the same audited role and
tool registry. It offers Digital Twin lookup to OpenAI when the case has an assigned map. With Digital Twin off, the same SOP tools remain available. The source reader checks whether map access is allowed. Use a new work directory for this policy and compare
both conditions within it rather than combining older results.

New OpenAI runs with the current profile request up to 16,384 output tokens per response in both Digital Twin
conditions, with the same sampling defaults and no added retries. This gives
reasoning and final output more headroom; it does not change timeouts or the
HTTP byte and application character limits. Older profiles use the limits saved for each run.

Select each baseline with `--baseline`. With no selection or approval flags,
the runner uses B1–B3. Add the [B4 approvals](#b4-admission) for each condition
to run all four. The export shows which saved results form complete pairs.

The plan limits the response size and leaves sampling settings to OpenAI. The provider sets temperature, top-p, reasoning effort and seed. The two Digital Twin conditions
use the same requested controls. Provider-reported sampling defaults are not
settings explicitly requested by the campaign. Use the exploratory report to
compare Digital Twin on and off within each model; do not treat it as strict evidence that
effective settings matched across models.

### Run with an installed model

Use `campaign worker-settings` to print the model identity, tool settings ID
and limits for the installed worker. The reviewer uses these values to prepare
a `--profile` file and sets `transport.max_model_calls` for the whole run.
Use `campaign schema` for the profile fields. The run checks
the files for the selected model and uses the supplied Python executable.

```sh
python -m incident_platform.experiments campaign run \
  --profile "$PROFILE" --work "$WORK" --baseline B3 \
  --worker-python "$MODEL_PYTHON" --model-files "$MODEL_FILES" --confirm-model-run
```

This transport uses one worker and finishes within the 30 minute run limit.
The call limit covers both Digital Twin settings and includes the verifier.
Set the PostgreSQL URL before running. Model
files and the executable stay outside the checkout. Keep the same profile and
limits when comparing results. The run saves the model requests and
measurements from the common workflow.

### Run with a reviewed profile

The person who approves research runs supplies **one reviewed `team-profile.json`**, shared unchanged
by operators. Both the existing full template and the compact operator profile
are accepted. The compact form removes duplicate tool/schema/source/verifier
identities; it does not select a provider, seed, router policy or experimental
settings. The [profile reference](set_up_comparison.md#compact-operator-profile)
lists what the run approver must supply. The approver supplies a profile for provider calls outside this repository.

Set up [the database and credential names](set_up_comparison.md#database-and-model-keys)
before starting the run.

```sh
# Writes both fixed plans and their call limits without contacting the provider.
python -m incident_platform.experiments campaign prepare \
  --profile ~/team-profile.json --work ~/sims-case-runs/model-a

# Only after the new campaign's reviewed model settings and budget are in place:
python -m incident_platform.experiments campaign run --work ~/sims-case-runs/model-a

# Check or export the saved results.
python -m incident_platform.experiments campaign status --work ~/sims-case-runs/model-a
python -m incident_platform.experiments campaign export --work ~/sims-case-runs/model-a
```

Run from the checkout, or add `--repo CHECKOUT`. Choose a `--work` directory outside the checkout.
Preparation saves the plans and call limits without opening provider access.
Use `--progress` to see setup, case and model request progress on standard error.
A saved result can be a failure. Check the outcome in the JSON on standard output.
`status` shows the saved and missing cases without opening the model or database.
`export` checks results against the original source and database records.

<a id="b4-admission"></a>

### Approve and run B4

After `prepare`, use the [B4 approval fields](set_up_comparison.md#b4-stage-admission)
to review the saved plan, B4 settings and source access for each condition.
The following command starts all four baselines in the prepared directory:

```sh
python -m incident_platform.experiments campaign run --work ~/sims-case-runs/model-a \
  --b4-on ~/b4-on-approval.json --b4-off ~/b4-off-approval.json --workers 2
```

Add `--baseline B4` to run just B4. B4 reads the planned case and the selected
sources. It can run before any B1, B2 or B3 results exist. Use `--condition on`
or `off` to run or inspect one Digital Twin condition. Give the approval for
each condition that will run B4, including case selections. Keep the saved
files and database records if an operation has an unconfirmed result.

| Error code | What to check |
| --- | --- |
| `PROFILE_REQUIRED` | For a new work directory, use `--gemini-model MODEL`, `--openai-model MODEL`, or a reviewed `--profile FILE`. |
| `PROFILE_OR_SETUP_INVALID` | For a manual profile, inspect required fields with `python -m incident_platform.experiments campaign schema` and check the original plan files. |
| `WORK_INSIDE_REPOSITORY` | Use a directory such as `~/sims-case-runs/model-a` outside the checkout. |
| `ENVIRONMENT_MISSING` | Set the exact names in the checkout's `.env` or in the shell. Clear empty shell values that override the file. |
| `RUN_ENVIRONMENT_INVALID` | Check dotenv syntax, duplicate selected names, UTF-8/64 KiB regular-file limits and transport-specific key selection. |
| `DATABASE_UNAVAILABLE` | Check the existing PostgreSQL URL, reachability and repository schema. No automatic migration occurs. |
| `MODAL_SETTINGS_UNATTESTED` | The installed adapter reports `provider_managed`; the verifier requires actual `applied` values. A reviewed transport that proves effective settings is needed. Do not change the verifier or relabel requested settings. |
| `RESPONSES_SEED_UNSUPPORTED` | The installed Responses adapter cannot apply a non-null requested seed. Obtain a separately reviewed compatible profile. |
| `PROFILE_CHANGED` / `SETUP_CHANGED` / `ALLOCATION_CHANGED` | Restore the original setup or start a different campaign in a new work directory. |
| `CHECKPOINT_CONFLICT` | Stop other writers and check which process has the run. Keep its lock and saved records until you know how that attempt ended. |

The installed Modal adapter still needs a strict verifier check,
even with an endpoint and token. The Gemini and OpenAI exploratory
policies are separate opt-ins; neither changes the strict verifier for existing
reviewed profiles. Passing a static transport check does not prove a provider
applied settings. Advanced commands remain available with their original contracts.

This path records case intake, checked SOP and Digital Twin reads, the output
decision, and the files needed to continue a run. Reading sources leaves
incident state unchanged. See the design note.

### Run a short check of B4

The opt-in `--b4-case-check` saves and locks the same three cases (clean, missing, conflicting)
in both Digital Twin conditions. This gives 18 planned B1–B3 cells and 6 B4
cells. The default uses the full set. From the repository root, set `SIMS_PYTHON`
to the API environment's Python and `SIMS_WORK` to a new directory outside Git.
Use your existing database and provider key names.

```bash
"$SIMS_PYTHON" -B -m incident_platform.experiments campaign prepare \
  --b4-case-check --openai-model gpt-6-luna --key-env API_KEY --work "$SIMS_WORK"
"$SIMS_PYTHON" -B -m incident_platform.experiments campaign run --work "$SIMS_WORK"
"$SIMS_PYTHON" -B -m incident_platform.experiments campaign status --work "$SIMS_WORK"
```

The command above starts B1–B3. To include B4, prepare a new directory and
add the [B4 approvals](#b4-admission) to its first run. The report keeps the
full 24-cell plan and identifies the cases selected for this execution.


## Cases and comparisons

The [controlled comparison](../architecture/compare_runs.md) and
[#280](https://github.com/Thien-lee-44/smart-incident-management-system/issues/280)
govern B1–B4. Each immutable batch gives every baseline the same Digital Twin condition.
B1 uses raw evidence; B2 uses State; B3 uses the fixed five roles; B4 uses the
existing limits for choosing the next step and the original checks for output and final decisions.

The independent Digital Twin comparison holds each baseline's agent configuration fixed
between two batches and changes only Digital Twin availability and its selectors. SOP
remains available in both. B3 and B4 create separate incidents. After both run,
the export lists `b3_b4_pairs` for completed results with the same case
inputs, Digital Twin condition, shared model and source settings, repetition, and role
limits. It shows the two run IDs and their recorded outcomes and measurements.

| Per model and repetition | Digital Twin on | Digital Twin off | Total |
| --- | ---: | ---: | ---: |
| B1 | 30 | 30 | 60 |
| B2 | 30 | 30 | 60 |
| B3 | 30 | 30 | 60 |
| B4 | 30 | 30 | 60 |
| Original cells | 120 | 120 | 240 |

Each baseline/condition has 15 fire/smoke and 15 equipment/utility cases: five
for each condition: clean, delayed, repeated, out of date or unrelated, missing, and conflicting.
The [reviewed catalog](check_case_sources.md) selects
30 variants from eight bases, not 30 independent bases. Group by base for
generalization; do not randomly split sibling variants. There is no simultaneous
incident variant. Models stay separate, repetitions are explicit, and one
repetition does not measure repeat reliability. Retries add attempts, not cells.
This case set is for testing the workflows. Use separate cases for final evaluation and run the Digital Twin query check separately.

## Paths for the manual commands

Use the [same Python environment](#set-up-a-comparison) for the commands below.
Set the paths to your checkout, installed Python and work area outside Git.
Create the parent work area first and use new plan and report paths.

```sh
SIMS_REPO="$PWD"
SIMS_PYTHON="$(command -v python)"
SIMS_WORK="$(mktemp -d "$HOME/sims-expanded-cases.XXXXXX")"
```

Prepare explicit public factors and private runtime configuration using the
[configuration reference](set_up_comparison.md). Runtime JSON contains
environment variable names, never credential values. Use a secret store.
Keep secrets out of command arguments, plans, Git and logs. Treat the example file as a list of settings. Original State inspection requires database access but never
selects or uses the provider key.

## Prepare a run by hand

The remaining examples are the existing manual interface. For a work directory
created by the short entry point, pass `WORK/setup/plans` and
`WORK/setup/runtime.json` to advanced commands; keep the same `WORK/private` and
`WORK/bundles`. Do not create a second plan/runtime alongside the saved setup.

The actual execution CLI exposes input schemas, not approved example profiles:

```sh
"$SIMS_PYTHON" -B -m incident_platform.experiments batch schema --kind template
"$SIMS_PYTHON" -B -m incident_platform.experiments batch schema --kind runtime
"$SIMS_PYTHON" -B -m incident_platform.experiments batch schema --kind b4-approval

"$SIMS_PYTHON" -B -m incident_platform.experiments batch plan \
  --repository-root "$SIMS_REPO" --template "$SIMS_WORK/template.json" \
  --plans "$SIMS_WORK/plans"

"$SIMS_PYTHON" -B -m incident_platform.experiments check-runs preflight \
  --repo "$SIMS_REPO" --model-key model-a --repetition 1 \
  --native-plans "$SIMS_WORK/plans" \
  --output "$SIMS_WORK/plan-preflight.json"
```

The planner writes `plans/dt-on/plan.json` and `plans/dt-off/plan.json`, all 240
cells per explicit repetition. It binds pinned cases/sources and keeps
explicit randomness and same-case resource parity. It does not select a model,
dispatch inference or approve B4. Allocate sufficient attempts/calls/output
tokens for both exact plan hashes in `runtime.json`.

Repeat `--repetition` for each index in the template. This check confirms the
sources and plans. Check the model settings, database, and approval before
starting a run.

## Run one Digital Twin condition

Use the plan saved by `campaign prepare`. Select the condition when you start
the run. Include the reviewed approval for that condition if you select B4.

```sh
python -m incident_platform.experiments campaign run --work "$WORK" \
  --baseline B4 --condition off --b4-off "$APPROVAL"
```

The router can hand off before a model call when authority or source
availability is unknown. The result records why the router stopped.
A handoff with no model calls does not measure adaptive reasoning quality.

Use `batch inspect` to inspect earlier saved batches when the original plans
and storage directories are separate.

## Run selected cases

Use a new `--work` directory for each execution. Each checked attempt, including
its traces, is saved under `WORK/results` as it finishes. Completed results stay
there if you stop the campaign. Use `status` to see the missing cases:

```sh
python -m incident_platform.experiments campaign status --work "$WORK"
```

Select only the cases you want to run in the next directory. For example,
`--cell` takes the baseline, Digital Twin condition, case ID and repetition
shown by `status`:

```sh
python -m incident_platform.experiments campaign run \
  --profile ~/team-profile.json --work "$NEXT_WORK" \
  --cell B3:off:smoke-in-corridor-complete-evidence:1
```

Repeat `--cell` to add other runs. For an exact B4 cell, give the approval
for its saved plan and condition. Keep the same reviewed settings when you
intend to compare the new attempt with earlier results. Use `--case-id` for
the same case across selected baselines and conditions, or `--standard-cases`
for the standard set. `--workers` runs independent cases together. A slow
case can hold up the ordered report while other cases keep running. The
runner limits how many results can wait. Each attempt is saved as it finishes.
Use one worker when you set a limit on attempts per condition.

## Check one B4 case with test facts

Select B4 with `--baseline B4` and choose a case, or use
`--cell B4:on|off:CASE_ID:REPETITION` to choose one planned run. To check the
roles and verifier with sample routing facts, supply `--b4-test-data`.
The report shows actual steps and calls. Use these results to check the
workflow. A benchmark with reviewed settings and answers provides the score.

To check how the planning role summarizes cited facts, add
`--b4-summarize-cited-facts`. A case failure report includes its phase and
the part of the system that found the problem.

Set `MODEL` to the reviewed model ID before running.

```bash
LOG_DIR=$(mktemp -d)
python -m incident_platform.experiments campaign run --baseline B4 \
  --b4-test-data "$PWD/run_data/run_inputs/b4_routing_cases.json" \
  --case-id smoke-in-corridor-complete-evidence --openai-model "$MODEL" \
  --key-env API_KEY --repo "$PWD" --work "$LOG_DIR/work" --progress \
  >"$LOG_DIR/results.ndjson" 2>"$LOG_DIR/progress.log"
```

Use the designated synthetic benchmark database, not a production database.
The manifest names the original sources. The runner gives the model only the allowed source data. Status, route observations, and model-call counts are recorded for
both Digital Twin arms without an official score. Optional `--save-replies` keeps
original structured responses private under the new work directory.
For a wider check, `--standard-cases` in place of `--case-id` selects the ten
manifest cases in another new work directory.

## Inspect and export saved results

```sh
python -m incident_platform.experiments campaign export --work "$WORK"
```

The command writes `WORK/scores.json`. Use `--output NEW_PATH` for a new copy.
Keep `setup/`, `results/`, `private/`, `bundles/` and the original PostgreSQL
records so the verifier can check the stored results. An unconfirmed operation
keeps its original records and run ID for investigation. To inspect an archive
from the manual `batch` command, use `batch inspect` with the same paths.

Choose the exact checkpoint directories reported when the runs were saved:

```sh
"$SIMS_PYTHON" -B -m incident_platform.experiments check-runs score \
  --repo "$SIMS_REPO" --model-key model-a --repetition 1 \
  --native-plans "$SIMS_WORK/plans" \
  --observed-on-archive /path/reported/by/on-checkpoint \
  --observed-off-archive /path/reported/by/off-checkpoint \
  --runtime-config "$SIMS_WORK/runtime.json" \
  --authority-directory "$SIMS_WORK/private" --bundle-directory "$SIMS_WORK/bundles" \
  --output "$SIMS_WORK/scores.json"
```

`inspect` and `export` use the same verified reading path. Leaving out a condition's
archive keeps all its cells missing and installs no reader for that missing
archive; an explicitly supplied nonexistent archive is an error. Existing
archives require original records from the private database, along with their hashes.

The full comparison lists all 240 planned cells per repetition, including retries, failed attempts, attempts still open, unavailable usage and links to the source and trace records. It lists
120 pairs within each baseline across both Digital Twin settings and 180 pairs
across baselines within one setting per repetition. The report scores completed outcomes. The 18 variants excluded from the older 48-case set are outside this comparison.

Agreement on decision categories uses the same independently reviewed reference answers,
separately for candidates and accepted content. Action/SOP/evidence/handoff
reports show the original source links. To judge the action, authority, or coverage, check the applicable rules and reviewed answers. Effective handoff class/event is separate
from correctness of its content/authority. Full task quality and undefined
metrics remain null with reasons. The paired comparison rules require the full 48-case grid for its interval. Read [scoring scope](../evaluation/check_saved_decisions.md).

## What the checks show

Tests with fake providers cover run setup, case selection, interruption, matching
settings and the saved record format. Use the saved run
results to report provider behavior and scores.

Prepared plans and missing-attempt exports are not benchmark results or
evidence that an endpoint applied requested settings. Use the kept results
from the exact work directory and the associated metrics and coverage to report
what was actually observed.

### Read replies with Digital Twin on and off

To save model replies, choose a new work directory and pass `--save-replies`.
Keep that run's usual sanitized NDJSON written to stdout separate from the private
`$WORK/saved_replies/cases.ndjson`. From the same installed environment, render:

```bash
python -m incident_platform.experiments compare-responses "$WORK/saved_replies/cases.ndjson"
```

To add run details, pass the saved output from the same run as a second file. Open
`$WORK/saved_replies/side-by-side.html` on your computer. The HTML contains private
case content: do not upload or commit it. The command makes no provider calls
and will not overwrite an existing report. Use only results from the same run.
Accepted outputs, unaccepted candidates, and grounded handoff summaries appear
in separate blocks; a missing arm does not imply failure or success.
