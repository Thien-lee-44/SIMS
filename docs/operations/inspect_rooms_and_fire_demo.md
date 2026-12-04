# Inspect rooms and run the fire illustration

Open the private operator viewer started by the existing serve-demo command.
Use a prepared catalog and the demo database described in
[run_building_demo.md](run_building_demo.md). No additional provider or paid
model call is needed for these controls.

## Room details and report locations

Select a room in Explorer or use **View [room] details** from a sensor.
The details show its floor, registered objects, available readings at the
selected simulation time and reports in the selected incident. A saved report
view uses readings from its latest saved observation time; missing points are
not filled in. No reports does not establish normal operation, and this view
does not assert that an incident has been resolved.

**Show on map** on a report selects the registered target, opens its floor,
resets the old pan/zoom and highlights the target. In a saved incident the URL
includes incident and target parameters, so reopening the link restores that
location. A report with no matching object in its checked scene has no map
button. Operational log events without a verified spatial target likewise
do not offer a speculative location.

## Data and files

**Simulation** starts a new BOPTEST run through the existing scenario controls.
**Replay saved data** opens a scene, readings or a run folder and moves through
already recorded frames. Replay does not execute a scenario, generate new
measurements or submit new reports.

## Fire and smoke illustration

Choose **Fire and smoke illustration**, select a building and origin room,
and select which registered access links are open. Start the illustration.
The initial simulation time is 0 s. **Play** defaults to **1×**: one simulation
second is due after one elapsed real second. A monotonic clock keeps that
schedule across request delays. Requests run in sequence, catch up in steps of
at most ten seconds, and never advance ahead of elapsed active time. **Pause**
excludes the paused interval; resuming starts from the last confirmed time.
A slow server can make the display lag. **Advance 10 s** is a manual jump while
paused. Opening or reading a report does not advance time. These controls do
not change BOPTEST collection or Replay timing.

The compartment model first raises smoke to the ceiling, accumulates a layer,
and transfers it through explicitly opened door or stair connections. Closed
links, walls, unregistered connections and floor slabs block transfer.
Smoke entering a space waits until a later simulation step before it can
cross another opening. An open vertical route carries smoke upward by default.
To illustrate downward transport, select **Simulated airflow** from the upper
space to the lower space on that same open route. Smoke does not fall under
gravity. A 3D plume and ceiling volumes, plus floor-plan shading, use simulation
state. Only the origin has a flame drawing; smoke spread does not mean fire
has spread.

This is an **uncalibrated visual approximation**, separate from BOPTEST.
Illustrated production, rise speed, transfer rate, layer cap and indicator
activation are drawing/exercise parameters, not validated smoke concentrations,
fire growth, evacuation times or detector specifications. It does not model
combustion chemistry, pressure, wind, HVAC smoke transport or suppression.
The selected airflow is an exercise direction, not the result of a pressure or
ventilation calculation.

The checked catalog registers vertical illustration routes in each profile's
`smoke_routes` list: `opening_id`, `lower_space_id` and `upper_space_id`.
Each must name an existing stair object, its stairwell and a stairwell on a
higher floor in the same checked building. The two supplied profiles register
their public/student lower stairwell to the corresponding upper stairwell.
Other catalogs may leave the list empty; then no additional vertical route
exists. This registration is for the smoke illustration and does not change
the BOPTEST design, signal map, FMU or prior recorded readings. Cross-floor
paths are never inferred from overlapping shapes.

For each building, use a room-to-hall door, the hall-to-stairs door and the
registered vertical link:

1. **Smoke rising:** choose a lower-floor origin, open those links and keep
   natural rise. The target is the registered upper stairwell.
2. **Smoke carried downward:** choose an upper-floor origin, open its path to
   the stairs and the vertical link, then select airflow from upper to lower.
3. **Closed route:** repeat each setup with the vertical link closed and no
   selected airflow. Smoke must remain on the origin floor.

The API exposes these checked openings with both room and floor IDs at
`GET /simulation/fire/building/{building_id}`. Starting accepts `airflow`
entries with `opening_id`, `from_space_id` and `to_space_id`; it rejects
closed, unregistered, repeated or mismatched directions. Reports save the
origin, observed floor, open links, vertical registration and selected airflow
beside the actual simulation second and UTC intake times.

Run the two entry paths independently:

1. **System first:** start a new illustration, leave People reports empty,
   then advance. The illustrated smoke indicator saves the first sensor report
   when the modeled ceiling layer reaches its illustration activation depth.
2. **Person first:** start another illustration and submit a room observation
   in People reports at 0 s before advancing. The first stored report is a
   field report. Advancing can then add the system's independent report.

Both paths use the existing incident evidence intake and demo database.
The same request ID is idempotent; two different observations remain separate
evidence in one incident. This does not claim to correlate different exercises
or to verify an operational fire response. No LLM is called by this page.
Reports remain in the database; the active illustration clock is held by
the viewer process and is not resumed after that process restarts.

## Verification record

Focused Python checks cover both supported designs, closed/open access,
registered upward/downward routes, closed controls, equal layer stability, first-report order,
idempotent delivery and recovery after a lost storage response. The production
web build passes. Through the real local API and demo PostgreSQL, four separate
runs confirmed system-first and person-first intake in both buildings, with
two evidence records per incident after an exact report retry. Additional
600-second runs checked open-door spread without crossing other closed links
or floors. Additional API checks use separate incidents for rising smoke,
downward airflow and their closed-route controls in each building, retaining
the first-report modality, exact report time, origin/target floors and every
ten-second layer record. Manual API advances do not measure real-time Play.

The clock tests use an injected monotonic clock to check no early step,
request-delay catch-up, the ten-second cap, pause/resume and manual jumps.
Run them with Node.js 22 or later:
`node --experimental-strip-types --test apps/web/tests/fire_clock.test.mjs`.

IAB checks confirmed saved-room readings/reports, upper/ground floor targeting,
selected-object highlight and recovery from a panned viewport. No screenshots
were taken. Fire-page interaction in IAB still needs its isolated operator
session to be signed in; the API and database checks are not presented as a
completed browser check or a physical validation.

The equipment catalog already contains weak-supply, reduced-cooling and
temperature-sensor cases and scheduled physical sensor reports. The operator
report route is implemented and tested. Scheduled sensor delivery is not by
itself an autonomous anomaly detector, and the earlier 16 B3 runs do not prove
that every equipment case was independently exercised system-first and
person-first. The new fire checks establish those two entry orders only for
the clearly labeled illustration.
