# Check a building design and simulation

The design tool checks JSON and writes inputs for a separate simulator.
Install the extra dependencies from the repository root.

```sh
python -m pip install -e './apps/api[simulation,checks]'
python -m incident_platform.buildings check simulation/one_room/building.json
python -m incident_platform.buildings schema
```

The sample describes a test office. Its dimensions, weather and loads
help check the software. Use measured or approved data for a building study.
The design records metres, kelvin and seconds. Floor and room outlines use
X and Z. The Y axis measures height. Rooms can share walls. Their floor
areas cannot overlap.

## Write the map and model

Choose new output directories. Keep model files and run results outside the
repository.

```sh
work_dir="$(mktemp -d)"
python -m incident_platform.buildings generate-map \
  simulation/one_room/building.json "$work_dir/map" \
  --data-as-of 2026-01-01T00:00:00Z
python -m incident_platform.buildings generate \
  simulation/one_room/building.json "$work_dir/model"
```

The map command writes the checked Digital Twin map, the scene and the extra
links. Both commands record the design checksum. The model command writes
Modelica source, the signal map and the BOPTEST test case settings. These
settings use a fixed outside temperature for this check. Use
`simulation/office_building/building.json` with the same commands for the
sample office with three floors and nine simulated rooms.

Use the Building map selector in the SIMS web app to inspect the Ho Chi Minh
City public office, Da Nang training centre, or practice office. For a
custom export, use **Data & files → Open scene file** and select the generated
`building_scene.json`.
The scene holds positions, sizes and mounting surfaces from the design.

The selector serves scenes from `apps/web/public/buildings/`. To refresh a
bundled scene, run `generate-map` as above with the matching `building.json`
from `simulation/` and `--data-as-of 2026-11-28T00:00:00Z`. Copy the exported
`building_scene.json` to that web folder as `<building_id>.json`. The practice
office design is `simulation/office_building/building.json` with ID
`simulation_office`. These exports let the map load before a simulation starts.
Choose a floor to see doors, desks, chairs, air outlets and sensors. The
office design uses 3.2 m between finished floors, 2.8 m clear room height
and 0.2 m slabs. The design check allows contact at mounting surfaces and
shared doors. It rejects overlaps between objects.

The model provides a value, switch and applied value point for each control.
The viewer shows the applied value when the simulator reply includes it.
The measurements contain temperature and airflow.

## Check the simulator

Use Docker with Compose. The compiler runs separately from the web app.
The build script pins the OpenModelica image, checks both Modelica library
archives and exports an FMI 2.0 Co-Simulation FMU. It builds the generated
C against the worker's operating system, then checks the ports and packages
the model with the BOPTEST settings.

```sh
python simulation/boptest/build_fmu.py \
  "$work_dir/model" "$work_dir/build" --cache "$work_dir/libraries"
docker compose -f simulation/boptest/compose.yaml -p sims-building-simulation up -d
python simulation/boptest/provision_fmu.py "$work_dir/build" test_office \
  > "$work_dir/provision.json"
BOPTEST_ADDRESS="http://$(docker compose -f simulation/boptest/compose.yaml \
  -p sims-building-simulation port web 80)"
python -m incident_platform.buildings check-runtime \
  "$BOPTEST_ADDRESS" test_office "$work_dir/model/signal_map.json"
```

The simulation stack uses the published BOPTEST worker and web images.
Redis and the S3-compatible object store use the private Docker network.
The web port is on loopback. Build outputs and upstream libraries stay
outside the SIMS checkout. The store keeps completed test case files when
its containers are stopped.

The command starts a test, checks the measured units and input ranges,
advances it and checks that slowing the fan lowers airflow. It then
stops the test. A lost advance reply ends the check without retrying
the advance.

Keep the check's raw API reply with the build evidence. It carries simulation
control values as well as readings. The agent input uses sensor readings.

## Record and replay readings

Generate and build the office design to use the schedules under
`simulation/office_building`. Run the normal schedule and each fault
schedule in a separate output directory. Each starts from the same
model conditions.

The fan and cooling schedules change the ground-floor air handler. The
sensor schedule changes one center-office temperature reading. The north
wall sensor in the same room supplies a second reading. Power panels, doors,
furniture, stairs and the elevator give map context. The model records no
readings for those objects.

```sh
python -m incident_platform.buildings record "$BOPTEST_ADDRESS" \
  "$work_dir/model/signal_map.json" "$work_dir/build" "$work_dir/provision.json" \
  simulation/office_building/fan_changes.json "$work_dir/fan_run"
```

Open the scene in the viewer, then choose **Open run folder**. Pick one
recorded run or the folder that holds several runs. Select a run, move
through the saved times and choose an object to inspect its signals.
**Floor plan** shows each floor from above. Select a room or device to see
its type and dimensions above the drawing. Use the legend to identify
rooms, circulation, doors and exits, sensors and detectors, and other objects.
Hover over a room or object to see its name. Object hover also shows its type
and related room, including when its footprint fills the room. Keyboard focus
shows the same details. Names stay hidden when the pointer leaves the view.
Object footprints use their actual width, depth and rotation; select objects
through their icons. Nearby icons move apart on screen in both map views.
A line connects each moved icon to its actual position. Zooming and resizing
update icon spacing while the object coordinates and footprints stay the same.
**Map key** shows all main symbols below the plan: rooms, circulation,
doors and exits, sensors, other objects, and selection. A single floor fits
the available drawing space without a vertical scrollbar. Scroll over a floor plan to zoom around
the pointer. **Fit** restores the full floor. After zooming in, drag the
drawing to pan, or focus it and use the arrow keys.
Select **Whole building** to see floor plans stacked in elevation order.
Click a floor plan or focus it with the keyboard to enable wheel zoom for
that plan. Hovering another plan scrolls the floor list. Press Escape or
click outside the drawing to release it and scroll the floors again.
The quick floor buttons scroll to that floor while keeping the overview open.
**Open floor** on a floor card or **Show floors** opens a single floor.
Hover over **Show floors**, **Walls**, **Corner** or **Icons** to see the choices.
View mode and workspace size controls sit in the first toolbar row.
Floor selection and room focus sit below it. Walls, corner, icons and **Fit 3D**
are grouped inside the 3D pane. **Icons → On focus** is the default: icons
appear for selected or hovered objects. **Always show** keeps all icons
within the 3D view visible, including icons behind walls. The choice stays
the same when switching floors, maps or view modes during the visit.
On a touch screen, tap to open them. With the keyboard, focus the control
and press an arrow key to open its choices, then Enter to select.
Selecting an object keeps the overview open.
Choose **Split view** to show both views with the same floor and object selection.
The interface uses the navy, blue and orange palette from
[Evotix](https://www.evotix.com/lp-ehs-incident-management-software), with lighter
and darker tones for each theme. Hover uses a warm fill and a dashed outline;
circulation stays grey and selection stays blue. Device symbols also use
different shapes. Selecting an Explorer row changes its background without
changing its size or font weight. The main header stays visible during navigation.
The selected object gets an outline in 2D and a bright frame in 3D, including
objects behind walls.
**Expand map** gives the views the available window space. **Restore workspace**
or Escape returns to the surrounding panels.
With a mouse or keyboard, the selected shape should stay visible and show
its outline in both themes. Choose a floor, or select a room and choose
**Focus room**. Choose **3D view** to turn the view and zoom. **Fit 3D** inside
the 3D pane restores that view. **Top view** under **Corner** shows the top floor when
**Whole building** is selected. Use **Show floors** to see a lower floor.
The extra furniture has no simulator signals.
The viewer checks the design, the signal map checksum and the readings
in the simulator replies. It shows a recorded input and its override
state. It shows an applied value when the simulator returned one.

Use **Open readings file** to view a single `readings.json` file. To see
the controls for a recording made before the recorder saved the signal map,
copy the exact map used for that recording to `simulator/signal_map.json`
inside the run folder. Keep the schedules, signal maps and API replies
in the operator's run folder. Scenario inputs use exported sensor reports.

## Try a building exercise

Open the simulation office scene and choose **Practice**. Choose a case,
start it, then open a report to find its device on the map. Cases with
more than one report let you show them in order. A smoke report marks its
room or corridor and lights the status on the entry fire alarm panel.
The office smoke exercises show text from the door camera and the two
practice guard reports. The camera report points to its position in the
corridor. A guard report points to the place the guard checked. The case
with no heat report leaves that reading out. The other case shows the
heat detector's exercise input and keeps both guard reports visible.
With the practice database connected, SIMS creates an incident for the first
report and adds the later reports to it in order. The viewer shows the incident
ID and the number of saved reports. **Try again** sends the same report if the
viewer could not confirm it. **Reset exercise** clears the map and starts a new
incident when you send the next report. Saved incidents remain in PostgreSQL.
Practice saves reports. Replay and the practice preview stay in the viewer.

Choose **Power reports and weak cooling** for the middle floor panel,
backup unit and air handler. A later report points to the top air handler.
The exercise shows the power reports and their times. The air handler
details show separately labelled BOPTEST readings for the rooms these units
serve. Readings follow the BOPTEST clock. To compare a recorded cooling change,
use `simulation/office_building/middle_floor_cooling.json` as the schedule
in the recording command above, then open its output folder in **Replay**.

Select the ground center, middle east or top west office for room
conditions. Temperature comes from the current or recorded BOPTEST
reading when available. The example temperature is shown as an input
when there is no reading. Relative humidity comes from the room
temperature and an assumed dew point. The light estimate uses floor
area, daylight and a share of the light from the lamps. **Turn room light off**
or **Turn room light on** changes that estimate in the selected room.

Each card shows its source, unit and time. Smoke, power, humidity and
light in these exercises are separate from BOPTEST readings and controls.
The exercises use devices placed in the simulation office. The earlier
experiment reports keep their Building A locations and original evidence.

The map shows smoke in the area named by each report. The animation clears
when you reset or change exercises. A red device marker shows a reported
problem or a reduced fan setting in a recording.

## Use the operator viewer

Build the web viewer from the repository root with `npm ci --prefix apps/web`
and `npm run build --prefix apps/web`. Use the design, scene, signal map
and provision file for the same BOPTEST case.

```sh
python -m incident_platform.buildings serve-simulation "$BOPTEST_ADDRESS" \
  simulation/office_building/building.json "$work_dir/map/building_scene.json" \
  "$work_dir/model/signal_map.json" "$work_dir/build" "$work_dir/provision.json" \
  apps/web/dist
```

Open the operator link printed by the command on the same machine. Keep
the link private. Select a supply fan and use **Turn fan off** or **Turn fan on**.
Each command that changes the input advances the simulation one step.
The inspector shows the fan input and the measured airflow before and
after that step. Only fans with an on and off input and measured outlets
have these buttons. Start a new session if BOPTEST cannot confirm a step.
The viewer keeps the session open while the command runs. Stop the
command to close it.

To save practice reports, apply the [database setup](../architecture/save_incident_history.md#set-up-and-test-postgresql)
to a separate exercise database and use `--practice-database-env DATABASE_URL`.
The option takes the name of the environment variable. The viewer reports
intake progress through the last saved report.

Open **Settings** to switch between **Simulation** and **Replay**. The operator
viewer starts a BOPTEST session and keeps its readings in memory.
Use the recording command for the saved schedules and for comparison inputs.
The fan marker uses the measured airflow in **Simulation** and the saved
fan setting or feedback in **Replay**.

## Collect readings and use them in Practice

Set up the exercise database as above. Add these options to
`serve-simulation` to collect readings and link them to new Practice reports.

```sh
--practice-database-env DATABASE_URL --observation-map "$work_dir/map" \
--collect-every 10 --add-building-context
```

Collection starts with the server and continues with the browser closed.
The interval is the wait between collection rounds in real seconds. Each round
advances one BOPTEST step. Fan commands and collection use the same session.
SIMS saves configured temperatures, airflow, and the fan input and override
reported by BOPTEST. The fan input is a setting. Airflow is a measurement.

A run records its map, model, signal map and simulation clock. Each step
keeps the original simulation second and when its reply arrived. A Practice
report keeps its exercise times and the time it reaches SIMS. SIMS saves
the database read time with the readings available at that point.
It uses checked room and equipment links to select points and keeps up to
12 simulation steps per report. When the reported equipment is outside the
reported rooms, SIMS records the mismatch and keeps the room readings that
do not depend on that equipment. Late readings can appear on later reports.
A report with no matching reading shows unknown.

The viewer shows when saving is delayed or has stopped. After a temporary
storage error, collection saves the same reply before advancing again. A
rejected write stops collection and fan commands for that session.

Leave out `--add-building-context` to collect the same readings with context
off. Routine collection only records observations. Practice still saves
reports in both settings. Replay reads recorded files.

Read the saved context using the incident ID shown by Practice and one of
its evidence IDs.

```sh
python -m incident_platform.buildings read-practice-context "$incident_id" \
  "$evidence_id" --practice-database-env DATABASE_URL
```

Application code can call `review_practice_incident` separately after intake.
It takes an installed inference port, the incident ID, model settings and the
Digital Twin choice. The review uses the saved incident state and reports.
With Digital Twin on, it uses the readings saved with the last report and
checks the source again at review time. SIMS marks the source old if it has
stopped or if its latest reply is older than three collection intervals.
The later check does not change the readings saved with the report.

The review returns those readings as structured values, alongside the exact
request, model result and a draft handoff. SIMS checks each claim's report
reference. The operator verifies the draft wording against the evidence.

## Export case reports

Select reports by reading time and point name in a JSON report selection.
Set `readings_checksum` to the checksum of the exact `readings.json` bytes.
Give each report a separate `event_id`, `evidence_id`, `time_seconds`, `point`,
and `received_offset_ms`. Use `scenario_id` and `scenario_input_id` to name
the new case. The export keeps the source pointer, value, unit and both
times. Any edit to the readings file requires a new selection checksum.

```sh
python -m incident_platform.buildings export-scenario \
  "$work_dir/fan_run/readings.json" "$work_dir/report_selection.json" \
  "$work_dir/office_reports.json"
```

With authored `variants`, the exporter writes a base for
`simulate-runs`. Save it at
`<catalog>/equipment/<scenario_id>/<scenario_input_id>.json`. The B1/B2
scripted command can read this catalog. The reviewed campaign has its
separate case admission and B4 plan approval. Use a separately reviewed case
set to compare new data with B3 and B4.

The design and request checks can also run with scripted HTTP replies.

```sh
python -m pytest -c apps/api/pyproject.toml tests/simulation
```
