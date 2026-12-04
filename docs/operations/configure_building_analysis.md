# Configure building analysis from .env

Use the official checkout and complete the model preparation in
[Prepare building evaluation](prepare_building_evaluation.md). The built-in loader
runs the existing B3 five-role workflow with PostgreSQL reports, a checked SOP and
the matching building map.

Copy `.env.example` to `.env` in the repository root. Set:

- `DATABASE_URL` to the intended demo database; migrate that database before starting.
- `BUILDING_ANALYSIS_ENABLED=true`.
- `BUILDING_ANALYSIS_MODEL` to the model identifier approved for this installation.
- Optionally `BUILDING_ANALYSIS_MAX_OUTPUT_TOKENS` to a positive per-call output
  budget supported by that model (default `8192`). An incomplete response remains
  a failed attempt; increase this budget only when its recorded limit is insufficient.
- `OPENAI_API_KEY` to its approved key. The built-in adapter uses OpenAI Responses.
- `BUILDING_ANALYSIS_SOURCE_PROFILE` to the profile generated below.
- Optionally `BUILDING_ANALYSIS_RECORDS_DIR` to a private directory outside the
  checkout. It receives the application-level model requests and adapter responses by run, trace and
  call ID. These files contain report data and must not be committed.

Existing process variables take priority over `.env`. Values are literal; the
loader does not expand shell expressions or import a module named in `.env`.
The explicit `--analysis-setup` CLI option remains available for deliberately
installed integrations.

Create a source profile after the two buildings have been prepared. Substitute the
actual map files generated during preparation:

```sh
python -m incident_platform.buildings.analysis.prepare_analysis_sources \
  "$BUILDING_WORK_DIR/analysis_sources.json" \
  --procedure simulation/building_analysis/measurement_review.json \
  --building simulation/ho_chi_minh_city_public_office/building.json "$HCM_MAP" \
  --building simulation/da_nang_training_centre/building.json "$DN_MAP"
```

The command verifies the SOP, each design/map pair and checksums before writing.
Paths in the profile are relative to its directory. Re-run this command on a new
checkout or machine; do not copy a profile containing paths to another machine.

Start the existing viewer with `serve-demo` and `--env-file .env`, supplying the
prepared catalog, model directory, built web directory and loopback BOPTEST
address as described in the operations guide. Select the building and scenario.
After a report appears, select B3 and the specific saved report to analyze.
System reports and user reports are labelled separately.

B3 always checks the reading-model entries in this same source catalog before
calling the model. There is no separate reading-profile environment switch.
Selection requires the exact building, FMU and signal-map checksums. Missing or
incompatible data is reported separately from the model answer; an inconclusive
source estimate is not a normal-operation classification.

Prepare a temporal reading model from independent BOPTEST exploration recordings:

```sh
python -m incident_platform.buildings.analysis.prepare_reading_model \
  "$BUILDING_WORK_DIR/reading_models/exploration-manifest.json" \
  "$BUILDING_WORK_DIR/reading_models/reading-model.json"
```

The manifest uses `ExplorationInputs`: checked `design` and acquisition `policy`
files, a `reference_class`, and `recordings` grouped by independent operating day
and candidate source. Every recording includes checksum-checked telemetry,
original simulator replies, signal map and collection completion time. Keep
evaluation recordings and their expected labels out of this input. Use complete
independent groups with at least two candidate sources and exactly one nominal
reference per group. A group may contain several independent target examples of
a source; declared class priors do not depend on their count. The preparer checks
matching operating-input echoes and a nominal reference. One normal path alone
cannot calibrate diagnosis.

The preparation command estimates pooled within-source, same-point and same-time
residual dispersion across those groups. This is variation among model paths,
not a claim about measured sensor accuracy. It excludes zero-dispersion points
instead of inventing a positive noise floor. Freeze the acquisition policy before
evaluation. The search selects up to four points plus two additional points. The 600-second
policy limits acquisition wait, not the age of already-saved observations.
Calibration rows retain paired reference values, recording checksums and run IDs.

Add each generated file to the source-catalog command with
`--reading-model "$BUILDING_WORK_DIR/reading_models/reading-model.json"`.
Repeat the option for the other building or FMU. The command attaches it to its
matching building automatically; the runtime selects its matching FMU/map.
Point the existing `BUILDING_ANALYSIS_SOURCE_PROFILE` at the resulting catalog.
Install the repository's `building-study` extra in the same Python environment
as the viewer.

At analysis time the search reads only physical points in the selected report's
scope and measurements available by its cutoff. Its result, selected points,
times and calibration checksum are included in the B3 request before inference
and saved by execution/report. When another independent temperature point is
available in the same room, unit and observation frame, the search checks that
point before stopping on a single reading, within the same read budget. A pair
that fits no candidate path leaves the source unknown; it does not establish a
sensor fault. The LLM also receives the scoped report history;
do not describe its entire input as only algorithm-selected readings.
The saved-history planner reads older observations from the exact building run
only if both receipt and storage preceded the selected report cutoff. It checks
all already-available physical samples against a registered nominal reference;
the selected-point count does not represent the size of this archive scan.

Register each current-run/reference binding as a checksum-checked
ReadingReferenceFiles document in the same catalog. It contains current_run_id,
reference_run and files (SavedReferenceFiles). Paths are relative to that
document. The files bind both runs, FMU/map, matching operating schedules and
reference observations. Supply it to the existing catalog preparation command:

```sh
# Add this argument alongside --procedure, --building and --reading-model:
--reading-reference "$BUILDING_WORK_DIR/reading_references/current-run.json"
```

Repeat the argument for each registered run binding. This is source registration,
not another environment switch or alternate analysis path. A nominal reference
must have been recorded independently; do not invent one or reuse a scored
fault run as its reference. Exact observation times are required, without
nearest-time substitution. Missing or incompatible references are reported as
unavailable before inference. The runtime does not generate nominal references.

The revised method is experimental. See
Building source history for independent
results, calibration coverage and limits. In particular, exact equality
against a reference is not a calibrated noise test for real sensors.

Do not count a model reply or HTTP 200 alone as an end-to-end evaluation pass.

Saved operating references use a checksum-checked observation file containing
run_id and observations, registered as reference_observations in
SavedReferenceFiles. The reader requires the same reference run ID, matching
FMU/map and operating schedule, and available observation times. Do not attach
bare observation batches from a different run, even in the same building.

The model can cite only physical reports and the selected operator report visible
within the question scope and read time. The saved incident and complete SOP
source checks remain unchanged. Procedure citations must select an exact
registered evaluation/step pair. A malformed citation remains a failed check;
the viewer still shows the original model response with its unverified status.
