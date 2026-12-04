# Prepare a building catalog

The demo reads `simulation/building_catalog.json`. Each profile names one building design and its cases. A case names a control schedule and the readings or written reports to send. The catalog contains choices for the operator, not values measured by BOPTEST.

## Add a building and a case

1. Add a design and one or more schedules under a clearly named folder in `simulation/`. Set the catalog profile `id` to the design's `building_id`.
2. Add the design path and its file checksum to `design`. Add each schedule path and checksum to `schedule`. Paths start from `simulation/`. Use a clear case `id` and `name`.
3. For sensor reports, set `source_type` to `sensor`, list sensor IDs in `reading_ids`, and add `report_times` with `observed_second` and `send_second`. A reading time must match a saved simulation step. Send it later in that step. The system reads the value from BOPTEST; do not put a measured value in the catalog.
4. For a written report, add an `authored_reports` entry with `source_id`, `entity_ids`, `text`, `observed_second` and `send_second`. The entity IDs must exist in the selected design. Set the observation to the start of a saved step and send the report before the next step. Keep a report from a person or other source distinct from a sensor reading.
5. Use `focus_ids` only for objects the operator should find quickly on the building plan. These IDs are not incident evidence.

Find the checksum of a design or schedule file with the project's current hash choice:

```sh
python - simulation/ho_chi_minh_city_public_office/building.json <<'PY'
from pathlib import Path
from sys import argv
from incident_platform.common.content_hash import hash_file

with Path(argv[1]).open('rb') as file:
    print(hash_file(file))
PY
```

Use the same command for a schedule. When its bytes change, update its checksum. Keep generated map, scene, model, build, provision and run files outside Git. For a selected profile, use one work folder with `map/building_scene.json`, `model/signal_map.json`, `build/` and `provision.json`. The demo checks these against the selected design, schedule and building map before it starts.

The current catalog includes the public office and training centre designs. Their case settings come from [the Vietnam building profiles](vietnam_building_profiles.md). The separate `apps/web/public/buildings/office_practice.json` holds the earlier office map exercises; its written smoke and power reports are not BOPTEST sensor values.


For smoke illustration routes between floors, the optional profile field
`smoke_routes` names checked stair objects and their lower/upper spaces.
It does not alter the BOPTEST model. See
[the fire illustration guide](inspect_rooms_and_fire_demo.md) for the fields,
airflow controls and closed-route checks.
