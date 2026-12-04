# Run a building exercise

Choose a building and a scenario in the Building page. The demo uses one
BOPTEST session and saves readings and reports before advancing to the next
step. [Prepare the catalog](prepare_building_catalog.md) describes the files
needed for each choice.

## Prepare the services

Prepare the catalog models and load their FMUs into BOPTEST once, using the
[simulation guide](check_building_simulation.md). Install the API package
with its simulation support, Node.js and Docker Compose before starting.
From the repository root, with the API virtual environment active, install
simulation support and run:

```sh
python -m pip install -e './apps/api[simulation]'
make building-demo BUILDING_WORK_DIR=/absolute/path/to/prepared/models
```

This starts the standard Compose database, applies the database changes,
builds the web app, starts the BOPTEST services and passes their HTTP
address to the app. Open the printed operator link and select **Building**.
The command does not build or upload models, set up a model provider, or
grant access to the log database. Keep the work folder and provisioned
models between starts.

Set `BUILDING_SIMULATION_PROJECT` when the models were loaded into a
different Compose project. To run the app directly, prepare the database
and web app first and set `BOPTEST_ADDRESS` to the running service:

```sh
python -m incident_platform.buildings serve-demo \
  simulation/building_catalog.json "$work_dir" apps/web/dist \
  --address "$BOPTEST_ADDRESS" \
  --database-env PRACTICE_DATABASE_URL --collect-every 10
```

The app checks the HTTP service at that address. It does not start or
manage the simulation services.

## Use the Building page

- Choose a building and scenario. **Start** opens a new session. **Stop**
  ends the session. Read the latest saved reports and last confirmed frame
  before selecting another run.
- The floor plan shows rooms, doors and devices from the same scene as the
  optional 3D view. Open a saved report to find its object on the plan.
- A run with a schedule applies its own controls. Use the separate
  simulation viewer for manual fan changes.
- The BOPTEST step is simulated time. The collection interval is the wait
  in real time between steps. A report entry gives elapsed simulation time
  and separate UTC times for observation and intake. The database keeps
  the time it read the report's context. When using a report delay within
  a step, the report is sent after its frame is saved and before the next
  advance. This is a schedule setting, not a measured delay.
- If a database write can be retried, collection saves the same frame and
  reports before advancing. If BOPTEST has not confirmed an advance, the
  operator starts a new run rather than repeating that command.
- Stop the server to close the current BOPTEST session and database pools.
  The shared Compose services remain available for other runs.
- The same operator link can open Logs and Admin. Set the read-only log
  database URL and private response review file described in the
  [operator read setup](run_sims.md#read-saved-logs-and-agent-responses-in-the-web-app)
  before starting `serve-demo`. Without either source, its page shows that
  saved records are unavailable. Set up the scoped log writer as well to
  see new building and analysis events in **Logs**. The page uses colour
  for log levels. Export the original events as JSON lines.

## Send a report

Open **Incident chat**. **System reports** shows reports sent by the building
run. Under **People reports**, select a floor and room, describe what you saw,
and send the report. The building run must be active and have saved a reading
before you can send. The report records your words and the selected room, not a
confirmed cause or a sensor reading.

## Analyze an incident

`serve-demo --analysis-setup MODULE` loads an approved Python module from
the server's Python environment. Give the module a
`build_analysis_installation(database_url=...)` function that returns a
`BuildingAnalysisInstallation`. Register `FixedBuildingAnalysis` under B3
and `AdaptiveBuildingAnalysis` under B4 to offer both choices. Each adapter
uses the saved workflow for that configuration. Use a module you maintain
and trust: it runs as part of the server. The module supplies the approved
building sources, SOP and model settings. Without it, the demo shows the
building without analysis. The catalog does not grant source access. When using
`make building-demo`, pass `BUILDING_ANALYSIS_SETUP=MODULE` to load the same
approved setup. Run the first model check with B3.

After the first report is saved, choose a configuration from the ones installed
and select **Analyze incident**. Both runners check the same report input and
start from the current incident state. If a report changes the state before
the workflow starts, start the analysis again. Requests use
checked evidence and permitted sources; the schedule and later reports stay
with the operator.

The operator API reads saved attempts using
`GET /simulation/analysis/{incident_id}` and
`GET /simulation/analysis/{incident_id}/{execution_id}` for the selected
incident. Open **Saved analyses** to read an earlier result for that
incident. Use the role records to inspect calls, checks and output.
For B4, the service reports a decision as complete after it checks the saved
decision and its link to the incident. A route that stopped without a saved
decision is unfinished. A failed or cancelled run keeps that status. Reading
a result does not start any more work.

For a comparison, start each configuration from a separate incident with the
same evidence in the same order and the same starting state content. Use the
same model settings, source access, Digital Twin mode and checks. Running
one configuration after the other on the same incident can change the input
for the second run. The building demo does not produce a paired comparison
report.

## Check a source from saved readings

An approved analysis setup can supply `plan_source_readings` in its
`BuildingAnalysisInstallation`. Use a reading plan and source check prepared
for the same building run, model and signal map, with at most six points and
a 600-second time limit. Install the tooling needed by that source check.
Do not use the comparison input or its expected answers as an analysis setup.

The check uses only readings already saved with the current report. It can
fill a missing answer for a point and time the search requested. It does not
change the reading order, the rooms to watch or the workflow decision. Read the
separate source check on the analysis page. A check without enough evidence
does not name a source. If there is no matching plan, the rest of the workflow
can still run.

## Compare ways to choose readings

Run the reading search against copied measurements before connecting it to
an incident workflow. Install the API package, then run:

```bash
python -m incident_platform.buildings.analysis.measurement_replay input.json results.json
```

The input contains `choices`, `possible_runs`, `test_runs`, and `settings`.
Each choice lists its name, time in seconds from the alert, sensor points, and
cut values for grouping a reading. Each possible run gives a source class,
one value per choice, and the rooms affected at each modeled step. Test runs
supply the available values and the answers used for scoring. Use `null`
for a reading that did not arrive. The search sees a test value only if it
asks for that choice.

Compare the same runs and limits with a fixed order, expected entropy,
entropy per estimated second, the EC2 class pair rule, and expected loss.
Entropy per second uses wait plus `estimated_point_read_seconds` for each
point it reads. This time is for ranking choices; reported wait still comes
from the saved reading times. The EC2 rule compares pairs of possible
runs with different source classes. Both rules can stop when another
reading costs more than the loss it may prevent. The EC2 rule here is
part of a search with a read limit and a deadline.

To compare a required first reading, set `first_read_name`. Every method
reads that choice first and pays its usual time and point costs, even if it
does not return a value. Use this option to measure the effect of checking
a same-room sensor pair without giving one method more reads than the others.

To compare a temperature check driven by an alert, add `temperature_pairs`
and the optional `temperature_alert` for each test run:

```json
{
  "temperature_pairs": [{
    "first_read": "room_temperature",
    "reference_read": "room_reference_temperature",
    "difference_limits": [-0.2, 0.2],
    "first_read_limits": [-0.3, 0.3]
  }],
  "temperature_alert": {
    "first_read": "room_temperature",
    "second": -10,
    "first_value": 0.7,
    "reference_value": 0.1
  }
}
```

Place `temperature_pairs` at the top level and `temperature_alert` inside a
test run. The choice names must point to distinct, same-room thermometers at
second zero. Use the same unit for the alert, the repeated first reading,
and their limits. Get the limits from separate normal readings, not from
the cases scored in the comparison. Start the extra check if both alert
values arrived before the search and their difference is outside the
limits. Read the first point, then ask for its reference if the first
reading is still outside its own limits and a model path remains. The main
search takes over when the extra check does not choose a reading. Each
attempt uses one point from the normal budget. This option cannot be
combined with `first_read_name`.

The tool adds `expected_loss_with_temperature_check` alongside the unchanged
expected loss results. It reports measured case loss, but leaves the
model's expected loss empty for this option because alerts differ by case.
The option is for the comparison command; it does not change SIMS runs.

To also check exact saved copies of unreadable measurements, add
`saved_source_readings` to this input alongside `reading_errors`. Map each
test run name to an object with `check_at` and a `readings` list. Each entry
has `choice` (an existing choice name), `value`, `received_at` and
`available_at`. Give each time a UTC offset. The source check can use a
copy only if it was received and available by `check_at` and matches a
measurement attempt that returned no value. It does not change which
readings were requested or which rooms were followed.

Each possible run can give room changes at a finer step than the reading
schedule. The watch list uses the union over these steps when room costs
are zero. This covers the steps supplied by the model; a pair of sensor
readings does not establish coverage between its times.

 Set `missed_room_cost` and `extra_room_cost` in `settings`
to make the search weigh room errors. Both default to zero. When enabled,
the search weighs the cost of missing a room against the cost of watching
it when it is unaffected. Compare different settings on the same runs and
score all results with the same costs.

For a second source check using the raw values, install the
`building-study` package extra. Set `reading_errors` to a map from each
choice name to a positive error scale in its own unit. The check uses only
the values requested by the search. It does not change the reading order or
the rooms to watch. Its noise model assumes readings are independent given
a possible path. The expected loss in the report is still for the reading
plan that uses grouped values, not this second check.

A sensor pair costs two reads. The report separates read counts, simulated
wait, and search time on the machine. With both room costs set to zero, the
watch list includes rooms from every remaining path. Use independent building
runs before taking these paths or costs as operating rules.

## Records for review

| Item | What to keep |
|---|---|
| Selected inputs | Catalog, design, map, scene, model, signal list, build record and provision record |
| Building run | Selection and input checksums under the work folder's `runs` folder; observations and stop reason in the database |
| Incident | Reports, source and entity links, observation and intake times, saved context and state |
| Analysis | Execution and trace IDs, state used, role calls, checks and result |

Follow the [on-screen checks](check_building_demo_on_screen.md) for
steps, screenshots and log files. The
[building evaluation suite](prepare_building_evaluation.md) is separate from
this catalog.
