# Check the building demo on screen

Use this plan with the [building demo setup](run_building_demo.md). It lists
the actions, the expected screen and the files to save. These are expected
results, not a record of tests already run.

## Set up the check

1. Prepare and load both building models into BOPTEST as described in the
   [simulation guide](check_building_simulation.md). Use a database for this
   test and set up the [scoped log reader](run_sims.md#read-saved-logs-and-agent-responses-in-the-web-app)
   if you need to check the **Logs** page. Use the simulation, not building
   equipment.
2. Start the demo, open the private operator link and go to **Building**.
   With the standard Compose database, run
   `make building-demo BUILDING_WORK_DIR=/absolute/path/to/prepared/models`.
   Use the other steps in the [demo setup](run_building_demo.md) for a
   custom database or Compose project.
   Make a private evidence folder outside the checkout. For each case, record
   the commit, building, scenario and UTC start and end. After **Start**,
   open **Run details** and record the run ID and the incident ID when they
   appear. Use these IDs to match the screenshots, reports and log files.
3. Keep the operator link, tokens and database URLs out of screenshots and
   shared files. Do not change any controls during a scheduled run.
4. Check each case in order. For a failed, blocked, running or unconfirmed case,
   save the error, actual model response and JSON logs; do not take screenshots.
   Fix the cause and retry the same case. After the reviewer checks the final
   response and confirms the case passes, save the final result in the app and
   its matching report details, then continue to the next case. Save at most
   one or two main images for each passed case: the reviewed final answer,
   plus a map or measurement image only if needed. Record the remaining
   checks in notes and JSON logs. Do not capture a partially passed case.
   Keep images from earlier failed or partial attempts outside the final
   evidence set. Image names below describe possible evidence, not a
   requirement to capture every step.

## Check the four demo scenarios per building

Start a new run for each row below. Open **Incident chat** and wait for its
reports; reports can arrive after their observation time. For each row:

1. In **Building**, select the named building and scenario, click **Start**,
   then wait for the map and **Running** status. Record the start time and IDs.
2. Find the named sensor reports in **Incident chat** at **Simulation
   +1800 s**, **+2100 s** and **+5700 s**. Record the point, value, unit,
   simulated time, and observed and received UTC times. Save the JSON reports.
3. On a listed report, click **Show on map** and check its floor and room.
   After the reviewer confirms the final model result passes, save
   `analysis_result.png` and the matching report details with the result IDs.
   Do not save images while waiting or while the case has not passed.

All eight cases report the same three observation times. A fault input
changes after the 1800 s frame and is restored before the 5700 s frame.
The app displays temperature in °C and airflow in kg/s. Temperature does
not have to return to its earlier value as soon as the input is restored.
Use the normal run from the same building for the comparison, not a reading
from another building.

| Building and scenario | Reports and actions | What the images should show |
|---|---|---|
| Ho Chi Minh City public office: **Normal operation** | Find Permit office and Staff office temperature and airflow. Locate the Permit office temperature sensor, then the Staff office airflow sensor on the upper floor. | Normal readings on both floors at all three times. Keep these images to compare with the faults below. |
| Ho Chi Minh City public office: **Weak supply fan** | Find airflow in Permit office and Public waiting, then compare with Staff office. Locate the Permit office airflow sensor. | At 2100 s the two rooms served by the public air handler have lower airflow; Staff office has no matching drop. At 5700 s the affected airflow returns towards its earlier values. |
| Ho Chi Minh City public office: **Reduced cooling** | Find temperature and airflow in Permit office and Public service desk. Locate the Public service desk temperature sensor. | At 2100 s the affected rooms are warmer than the normal run at that time, with no matching fault-related airflow drop. The 5700 s cards show the readings after the cooling input is restored. |
| Ho Chi Minh City public office: **Temperature sensor error** | Find the Permit office temperature sensor and reference sensor, and open both cards for each time. Locate the sensor named in the report. | At 2100 s the main point reads about 4 °C higher than the reference in the same room. The two agree again after the bias is removed. This shows a difference between points, not a confirmed cause from the UI. |
| Da Nang training centre: **Normal operation** | Find temperature and airflow in Training room and Teacher office. Locate the Training room temperature sensor, then the Teacher office airflow sensor on the upper floor. | Normal readings on both floors at all three times. Keep these images to compare with the faults below. |
| Da Nang training centre: **Weak supply fan** | Find Training room and Teacher office airflow. Compare Student help room and Computer room, then locate the Teacher office airflow sensor. | The two rooms served by the training air handler lose airflow at 2100 s even though they are on different floors. The two comparison rooms have no matching drop. The affected airflow returns towards its earlier values at 5700 s. |
| Da Nang training centre: **Reduced cooling** | Find Computer room temperature and airflow, then compare with Teacher office on the same floor. Locate the Computer room temperature sensor. | At 2100 s the Computer room is warmer than in the normal run at that time, with no matching fault-related airflow drop in that room. The Teacher office does not show the same change. Show both at 5700 s after the cooling input is restored. |
| Da Nang training centre: **Temperature sensor error** | Find the Training room temperature sensor and reference sensor, and open both cards for each time. Locate the sensor named in the report. | At 2100 s the main point reads about 4 °C higher than the reference. The two agree again after the bias is removed. |

## Check the four warm afternoon cases per building

Use the existing [evaluation day files](prepare_building_evaluation.md) to
prepare the warm afternoon schedules. Together with the demo table this gives
eight cases per building. The warm afternoon cases are not choices in the
default Building demo. Prepare the matching model and scenario inputs before
running them through B3 on screen.

For each case, use the same building’s normal warm afternoon run and the same
simulated time for comparison. Save the same images and IDs as in the demo
checks, using frames just before the change, during it and after the inputs are
restored. Keep the change times and expected sources out of B3’s input.

| Warm afternoon case | Ho Chi Minh City public office | Da Nang training centre |
|---|---|---|
| No equipment fault | Weather and room use change. Check that the run does not report an equipment fault just because a room warms up or an outlet setting changes. | Weather cools through the afternoon and room use changes. Check that these changes do not become equipment fault reports. |
| Weak supply fan | The public air handler weakens in two steps. Compare airflow in Permit office and Public waiting with Staff office. | The training air handler weakens. Compare airflow in Training room and Teacher office across floors with rooms on other handlers. |
| Reduced cooling | The staff air handler loses cooling. Check Staff office temperature and airflow against the normal run, and compare with a room on the public air handler. | The Computer room coil loses cooling in two steps. Check temperature and airflow against the normal run and compare with Teacher office. |
| Temperature sensor error | The main Permit office sensor reads high in two steps. Compare with the reference sensor and check both after the error is removed. | The main Training room sensor reads high in two steps. Compare with the reference sensor and check both after the error is removed. |

## Check other operator actions

| Check | Actions | Expected screen evidence |
|---|---|---|
| Read earlier reports | In a running case, open **Incident chat** after enough reports arrive to scroll. Scroll up before another group arrives, then click the new report button. | `new_reports.png`: arrival does not move the earlier card out of view. The button jumps to the new reports. |
| Stop a run | In a separate **Normal operation** run, wait for a confirmed frame, click **Stop**, then open **Incident chat**. Wait one collection interval. | `run_stopped.png`: **Stopped**, last confirmed reading and saved reports still available. The simulation time does not advance. |
| Reopen the workspace | Switch between **Building**, **Logs** and **Admin**, then reload the Building page in the same browser tab. Check a narrow and a wide window. | `building_narrow.png` and `building_wide.png`: the map and Incident chat stay accessible, with no horizontal scroll across the page. When a log source is set up, filter by the run or incident ID; keep the export, not a screenshot of Logs. Without a log source, the page reports that logs are unavailable. |
| Analyze with approved sources | When the approved analysis setup is installed, start with B3 and select **Analyze incident** after the reports arrive. Run B4 separately when requested, using a new incident with the same reports. In **Run details**, open the result; then check the saved attempt in **Admin**. | Save `analysis_result.png` only after the reviewer confirms the case passes, with its configuration, outcome and execution ID. Keep JSON responses and logs for every attempt. A stopped or failed attempt must not appear complete. Without the approved setup, mark the analysis test blocked. |

The main branch at the start of this work serves scheduled reports and can
run B3 or B4 with a separately installed, approved analysis setup. Reports
from people and the separate source estimate need
[PR #378](https://github.com/Thien-lee-44/smart-incident-management-system/pull/378).
Skip these two checks if the checkout does not include that change.

| Check | Actions | Expected screen evidence |
|---|---|---|
| Report from a person | In an active run with a saved reading, open **Incident chat**, then **People reports**. Pick a floor, choose a room on that floor, type an observation and send it. Open **System reports** and then return to the saved report. | `person_report.png`: the message is saved under **People reports**, points to the selected room and does not appear under **System reports**. |
| Source estimate | Use an approved reading plan for the same model and run the analysis. Open the result with enough readings, then use a separate approved case with too little evidence. Reopen both saved results. | `source_estimate.png` and `source_not_named.png`: the source estimate is separate from the workflow result and from reports sent by people. It names no source when evidence is too limited. Record the selected readings and rooms shown. |

Do not change the shared B3 or B4 instructions to make these checks pass.
Until approved building tools return the reading time, unit and point ID,
do not claim that the model used those readings. A fan control setting or
a scenario name does not establish the cause.

## Keep the related files, not screenshots of Logs

- Copy the original run selection from `WORK_FOLDER/runs/RUN_ID.json`.
  Keep it with the screenshots, start/end times, run and incident IDs, and
  any analysis run, execution or trace IDs that were shown.
- **Logs** is a view of scoped PostgreSQL events when the reader is set up.
  Use the [original JSON lines export](../architecture/save_incident_history.md#view-logs-in-grafana-or-export-json)
  to keep the events in a file instead of taking an image of that page:

  ```sh
  python -m incident_platform.persistence.log_store --minutes 60 --level DEBUG \
    --run-id "$run_id" --limit 1000 > "$case_folder/building_events.ndjson"
  ```

  Use the analysis run ID or `--sims-trace-id` to save analysis events in a
  separate file when available. Allow the writer to finish before exporting.
  An empty file is not evidence that the run had no errors. Note whether
  the reader or writer was not set up, no event matched, or export failed.
  The configured log backup holds unsent events; it is not an export of
  the full run. Save service output separately if a service could not start.
- Mark each case **Pass**, **Fail**, **Blocked** or **Not run**. For missing
  evidence, state why. Browser images made from test replies may show layout
  checks, but do not count as evidence of a BOPTEST or PostgreSQL run.

For the built-in B3 environment loader, see [Configure building analysis](configure_building_analysis.md).


For room details, report-location recovery, Replay semantics and the separate
fire illustration, use [Inspect rooms and run the fire illustration](inspect_rooms_and_fire_demo.md).
Keep its simulated indicator reports distinct from BOPTEST physical observations.
