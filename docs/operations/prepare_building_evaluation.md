# Prepare building runs for evaluation

Use the eight [building demo cases](vietnam_building_profiles.md) to check the
demo. Use the six days here for a separate evaluation of incident detection
and diagnosis. Each day has one normal run and three fault runs. The four
runs share the same starting room temperatures, weather, room heat and
outlet settings.

## Where the numbers come from

- **Outdoor temperature:** observed at a weather station, not at the building.
  The files store the five observed values in kelvin. Add 273.15 to convert
  degrees Celsius to kelvin. Read the dates in Vietnam time (UTC+07:00).
- **Room heat and outlet settings:** proposed schedules for room use, not
  observations. The room values use 75 W per person and up to 6 W/m² for
  lighting, plus a share of the equipment load in the building profile.
  Class changes, breaks and changes in public traffic are represented by
  changes in room heat. One outlet per day closes partway and opens again
  during normal operation. Other outlets can stay steady.
- **Faults:** proposed changes in fan strength, cooling strength or
  temperature sensor error. The schedules vary the start, length and
  strength. Some change in one step; others change in stages. Each ends
  with a return to the normal setting. None is an observed incident.
- **Readings:** BOPTEST calculates room temperature and outlet airflow.
  The sensor error affects one reading, not room temperature. Supply air
  temperature changes inside the model when cooling strength changes; it
  is not exported as a sensor reading. There are no new humidity, light,
  smoke or power readings.

### Weather selection

Use [NOAA GHCNh](https://www.ncei.noaa.gov/products/global-historical-climatology-network-hourly).
Select Monday to Friday in April 2025 for the public office and May 2025 for
the training centre. These dates are outside the 2009–2023 window used to set
the fixed temperatures for the demo. Read 06:00, 07:00, 08:00, 09:00 and
10:00 UTC (13:00–17:00 in Vietnam) for each day. Keep station observations
with a temperature quality code of 1. For an hour with both reports, use
FM15 (airport weather) before FM12 (surface weather). Require all five
hours and at least two distinct temperatures.

Sort the eligible days by mean temperature, then by date. Use the indices
obtained by rounding down 25%, 50% and 75% of the last index, counting from
zero. The rule uses no incident results. It yields 22 eligible days for
the office and 21 for the training centre.

| Building | File name | Date | Temperature at 13:00, 14:00, 15:00, 16:00, 17:00 (°C) |
|---|---|---|---|
| Public office | `cool_afternoon.json` | 2025-04-08 | 34, 34, 34, 33, 32 |
| Public office | `typical_afternoon.json` | 2025-04-11 | 34, 34, 35, 34, 33 |
| Public office | `warm_afternoon.json` | 2025-04-04 | 35, 35, 35, 35, 33 |
| Training centre | `cool_afternoon.json` | 2025-05-09 | 33.6, 32, 31, 31.4, 28 |
| Training centre | `typical_afternoon.json` | 2025-05-05 | 33, 32, 32, 31.8, 29 |
| Training centre | `warm_afternoon.json` | 2025-05-29 | 34.2, 33, 32, 32, 28 |

Source files and checksums:

- [Tan Son Nhat, VMI0000VVTS][office]: `a97959d21ace4b094827389ace9aaaf7bf63e6fb1611ed76a32677a5521186e2`. Source station ICAO-VVTS. All selected hours use FM15.
- [Da Nang, VMW00041003][training]: `7771fbebc9e811dee6757b8bbb1d04572f2dab6375040a31be3d8091087035a6`. Source station ICAO-VVDN. The first and fourth hours use FM12; the others use FM15.

## Generate a model and four schedules

Run from the repository root. Set `work_dir` to a new folder for this building.
Replace the building and day names to run other groups.

```bash
building=ho_chi_minh_city_public_office
day=cool_afternoon
python -m incident_platform.buildings generate \
  "simulation/$building/building.json" "$work_dir/model" --use-operating-inputs
python -m incident_platform.buildings prepare-runs \
  "$work_dir/model/signal_map.json" \
  "simulation/building_evaluation/$building/$day.json" \
  "$work_dir/$day" --duration-seconds 14400
```

The default step is five simulated minutes. The schedule uses straight-line
interpolation between the hourly station readings. At each step, BOPTEST
receives that step's starting outdoor temperature and holds it for the step.
The last hourly reading closes the interpolation window; there is no advance
after the end. Room and fault changes are applied at the start of the step.
The initial frame, before the first advance, comes from the design settings.

Build and provision the generated model using the
[building simulation guide](check_building_simulation.md). Use `record` once
per schedule and keep each run in its own folder. Repeat from the declared
initial state. Generate the model once per building, not once per day. A
model generated without the option still uses the fixed design inputs and
can run the original demo schedules.

## Compare runs

Keep the day files, control schedules and answer labels with the evaluator.
SIMS receives recorded measurements with their source, unit and time. For
each decision, it receives only the readings available by that time.

- Keep all four runs for a building and day in the same evaluation group.
  Use other data to change rules or thresholds. Do not move these six
  groups into the tuning set after reading the results.
- Compare the current and proposed decision logic using the same saved
  measurements, time budget and diagnosis rules. Count missed faults,
  false alerts in the normal runs, correct room and equipment matches, and
  time to first alert. For staged faults, use the first scheduled change as
  onset; count no alert as a miss, not as zero delay.
- Report counts by day and fault type. These 24 runs share six weather
  windows and cover two designs, so they cannot establish performance for
  other buildings or for all operating conditions.

[office]: https://www.ncei.noaa.gov/oa/global-historical-climatology-network/hourly/access/by-year/2025/psv/GHCNh_VMI0000VVTS_2025.psv
[training]: https://www.ncei.noaa.gov/oa/global-historical-climatology-network/hourly/access/by-year/2025/psv/GHCNh_VMW00041003_2025.psv

## Automatic B3 benchmark from the viewer

Set `BUILDING_BENCHMARK_CONFIG` to the checked configuration for the
building. Keep benchmark inputs, recorded runs and keys outside the checkout.
Install B3 through the building analysis environment settings.

In the signed-in Building page, choose a building and scenario, then select
**Prepare** and **Start**. The simulator applies the selected changes and
publishes readings. The detector uses available readings and controller
context, not the scenario name, scheduled onset or answer. An alert is saved
through incident intake and queues B3 automatically. Do not click **Analyze**
or call the model directly for this check.

Review the saved incident, source assessment and final operator report.
Record the actual collection, alert and analysis times separately from
simulator time. Keep controlled scenario inputs separate from reported
evidence. A normal variation should not open an incident; repeated deviations
can update the evidence for an existing incident without queuing a duplicate.
Report the observed outcome rather than treating a successful request as an
end-to-end pass.

The fire exercise has its own safety intake. CO in the exercise is estimated
by its model, not provided by BOPTEST or read from a physical detector.
