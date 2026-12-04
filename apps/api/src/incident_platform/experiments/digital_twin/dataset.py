"""Build and check the operational tasks used to compare context interfaces."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import sqlite3
from collections import Counter, defaultdict, deque
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from .common import load_json, read_jsonl

# These mappings hold JSON records with different fields for entities, evidence and answers.
Record = dict[str, Any]

GROUPS = (
    "complete_evidence",
    "dependency_impact",
    "measurement_selection",
    "unclear_context",
    "normal_or_unrelated",
    "changed_or_missing",
)
SEED = 20261201
MAX_AGE_SECONDS = 3600
SIZES = (20, 80, 200, 500)
BUILDING_NAMES = (
    "cedar-court",
    "elm-house",
    "birch-hall",
    "oak-centre",
    "maple-court",
    "pine-house",
    "willow-hall",
    "ash-centre",
    "alder-court",
    "beech-house",
    "hazel-hall",
    "fir-centre",
    "linden-court",
    "spruce-house",
    "rowan-hall",
    "yew-centre",
)
WORDS_A = (
    "amber",
    "azure",
    "coral",
    "ivory",
    "jade",
    "lilac",
    "ochre",
    "olive",
    "pearl",
    "plum",
    "ruby",
    "sable",
    "teal",
    "umber",
    "violet",
    "white",
    "copper",
    "indigo",
    "sand",
    "russet",
    "blue",
    "green",
    "orange",
    "rose",
)
WORDS_B = (
    "acorn",
    "brook",
    "clover",
    "dune",
    "fern",
    "glade",
    "heath",
    "island",
    "lake",
    "meadow",
    "orchard",
    "peak",
    "reed",
    "shore",
    "trail",
    "vale",
)

TASK = (
    "Assess this operational request using only evidence available now and the supplied procedures. "
    "Return the known location, any rooms needing additional incident monitoring, useful next "
    "measurements, and justified actions. Treat equipment dependency as a monitoring scope, "
    "not proof that every downstream room has failed. Explain what still requires verification."
)


def _dump(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _read(path: Path) -> Record:
    value = load_json(path)
    if not isinstance(value, dict):
        raise TypeError(f"Expected an object in {path.name}")
    return value


def _json_lines(path: Path) -> list[Record]:
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path.name}")
    return read_jsonl(path)


def _write_lines(path: Path, values: list[Record]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for value in values:
            stream.write(
                json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
            )


def _time(value: datetime) -> str:
    return value.astimezone(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def _parse_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError("A time must include its timezone")
    return parsed.astimezone(UTC)


def _relation(kind: str, source: str, target: str) -> Record:
    if kind == "connected_to":
        source, target = sorted((source, target))
    raw = f"{kind}|{source}|{target}".encode()
    return {
        "relation_id": "link-" + hashlib.sha256(raw).hexdigest()[:14],
        "kind": kind,
        "from_entity_id": source,
        "to_entity_id": target,
        "sources": ["building-register"],
    }


def _make_building(number: int) -> Record:
    rng = random.Random(SEED + number * 7919)
    size = SIZES[number // 4]
    form = number % 4
    name = BUILDING_NAMES[number]
    entities: list[Record] = []
    relations: list[Record] = []
    relation_keys: set[str] = set()
    used: set[str] = set()

    def add(kind: str, prefix: str, label: str, attributes: Record | None = None) -> str:
        while True:
            entity_id = f"{prefix}-{rng.randrange(1000, 10000)}"
            if entity_id not in used:
                break
        used.add(entity_id)
        entities.append(
            {
                "entity_id": entity_id,
                "kind": kind,
                "label": label,
                "attributes": attributes or {},
                "sources": ["building-register"],
            }
        )
        return entity_id

    def link(kind: str, source: str, target: str) -> None:
        value = _relation(kind, source, target)
        if value["relation_id"] not in relation_keys:
            relation_keys.add(value["relation_id"])
            relations.append(value)

    building_id = f"building-{name}"
    used.add(building_id)
    entities.append(
        {
            "entity_id": building_id,
            "kind": "building",
            "label": name.replace("-", " ").title(),
            "attributes": {"use": ("office", "teaching", "library", "mixed use")[form]},
            "sources": ["building-register"],
        }
    )
    floor_count = max(2, math.ceil(size / (22 if form in (0, 2) else 35)))
    floors = [
        add("area", "F", f"Floor {i + 1}", {"area_type": "floor"}) for i in range(floor_count)
    ]
    corridors = [
        add("area", "C", f"Corridor on floor {i + 1}", {"area_type": "corridor"})
        for i in range(floor_count)
    ]
    for floor, corridor in zip(floors, corridors):
        link("contains", building_id, floor)
        link("contains", floor, corridor)
    plant = add("area", "P", "Air-handling plant area", {"area_type": "plant"})
    link("contains", building_id, plant)
    ahus = [
        add(
            "asset",
            "AHU",
            f"Supply unit {i + 1}",
            {"equipment_type": "ahu", "medium": "supply_air"},
        )
        for i in range(max(2, math.ceil(size / (45 if form != 3 else 58))))
    ]
    branches: list[tuple[str, str]] = []
    for i, ahu in enumerate(ahus):
        link("located_in", ahu, plant)
        for measurement, prefix, unit in (
            ("fan_speed", "SPD", "percent"),
            ("supply_pressure", "PS", "Pa"),
        ):
            point = add(
                "sensor",
                prefix,
                f"{measurement.replace('_', ' ')} at supply unit {i + 1}",
                {"measurement": measurement, "unit": unit, "calibration_status": "checked"},
            )
            link("located_in", point, plant)
            link("connected_to", point, ahu)
        parent = ahu
        if form == 1 or (form == 2 and i % 2 == 0):
            parent = add(
                "asset",
                "PL",
                f"Supply plenum {i + 1}",
                {"equipment_type": "plenum", "medium": "supply_air"},
            )
            link("depends_on", parent, ahu)
            link("located_in", parent, floors[i % floor_count])
        branch_count = (2, 3, 2 + i % 3, 2 + i % 2)[form]
        for j in range(branch_count):
            branch = add(
                "asset",
                "BR",
                (
                    "Supply branch east",
                    "Supply branch west",
                    "Supply branch centre",
                    "Supply branch annex",
                )[j % 4],
                {"equipment_type": "branch", "medium": "supply_air"},
            )
            link("depends_on", branch, parent)
            link("located_in", branch, floors[(i + j) % floor_count])
            branches.append((branch, ahu))

    room_order = list(range(size))
    rng.shuffle(room_order)
    branch_order = list(range(len(branches)))
    if form in (1, 2, 3):
        rng.shuffle(branch_order)
    for index in range(size):
        floor_index = (
            index % floor_count
            if form in (1, 3)
            else min(floor_count - 1, index * floor_count // size)
        )
        floor = floors[floor_index]
        room = add(
            "room",
            "R",
            f"{('Office', 'Classroom', 'Meeting room', 'Store', 'Reading room')[index % 5]} {room_order[index] + 1}",
            {
                "room_use": ("office", "teaching", "meeting", "storage", "library")[index % 5],
                "air_volume_group": f"air-{name}-{room_order[index]}",
            },
        )
        link("contains", floor, room)
        terminal = add(
            "device",
            "VAV",
            "Room air terminal",
            {"equipment_type": "terminal_unit", "medium": "supply_air"},
        )
        branch_index = branch_order[room_order[index] % len(branches)]
        branch, ahu = branches[branch_index]
        link("depends_on", terminal, branch)
        link("located_in", terminal, room)
        if form == 3 and index % 7 == 0:
            other = next((candidate for candidate, root in branches if root != ahu), None)
            if other is not None:
                link("depends_on", terminal, other)
        for sensor_index, measurement, prefix, unit in (
            (0, "temperature", "TS", "degC"),
            (1, "temperature", "TS", "degC"),
            (2, "airflow", "FS", "L/s"),
            (3, "smoke", "SMK", "alarm"),
        ):
            point = add(
                "sensor",
                prefix,
                f"{measurement.title()} point {chr(65 + sensor_index)}",
                {
                    "measurement": measurement,
                    "unit": unit,
                    "air_volume_group": f"air-{name}-{room_order[index]}",
                    "calibration_status": "checked"
                    if measurement != "smoke"
                    else "inspection_recorded",
                },
            )
            link("located_in", point, room)
            link("connected_to", point, terminal)
    return {
        "building_id": building_id,
        "label": name.replace("-", " ").title(),
        "room_count": size,
        "layout_group": "seen" if form < 2 else "heldout",
        "data_as_of": "2026-10-01T08:00:00Z",
        "scope_complete": True,
        "entities": sorted(entities, key=lambda e: e["entity_id"]),
        "relations": sorted(relations, key=lambda e: e["relation_id"]),
    }


def _entity_index(building: Record) -> dict[str, Record]:
    return {item["entity_id"]: item for item in building["entities"]}


def _locations(building: Record, entity_id: str) -> list[str]:
    return sorted(
        {
            r["to_entity_id"]
            for r in building["relations"]
            if r["kind"] == "located_in" and r["from_entity_id"] == entity_id
        }
    )


def _room_points(building: Record, room_id: str, measurement: str | None = None) -> list[str]:
    entities = _entity_index(building)
    return sorted(
        r["from_entity_id"]
        for r in building["relations"]
        if r["kind"] == "located_in"
        and r["to_entity_id"] == room_id
        and entities[r["from_entity_id"]]["kind"] == "sensor"
        and (
            measurement is None
            or entities[r["from_entity_id"]]["attributes"].get("measurement") == measurement
        )
    )


def _terminals(building: Record) -> dict[str, str]:
    entities = _entity_index(building)
    return {
        r["to_entity_id"]: r["from_entity_id"]
        for r in building["relations"]
        if r["kind"] == "located_in"
        and entities[r["from_entity_id"]]["attributes"].get("equipment_type") == "terminal_unit"
    }


def _impact_rooms(building: Record, target_id: str) -> list[str]:
    children: dict[str, list[str]] = defaultdict(list)
    for relation in building["relations"]:
        if relation["kind"] == "depends_on":
            children[relation["to_entity_id"]].append(relation["from_entity_id"])
    reached = {target_id}
    queue = deque([target_id])
    while queue:
        for child in children[queue.popleft()]:
            if child not in reached:
                reached.add(child)
                queue.append(child)
    entities = _entity_index(building)
    return sorted(
        {
            r["to_entity_id"]
            for r in building["relations"]
            if r["kind"] == "located_in"
            and r["from_entity_id"] in reached
            and entities[r["to_entity_id"]]["kind"] == "room"
        }
    )


def _upstream(building: Record, target_id: str) -> set[str]:
    parents: dict[str, list[str]] = defaultdict(list)
    for relation in building["relations"]:
        if relation["kind"] == "depends_on":
            parents[relation["from_entity_id"]].append(relation["to_entity_id"])
    reached: set[str] = set()
    queue = [target_id]
    while queue:
        for parent in parents[queue.pop()]:
            if parent not in reached:
                reached.add(parent)
                queue.append(parent)
    return reached


def _apply_overrides(building: Record, overrides: Record) -> Record:
    value = copy.deepcopy(building)
    for key in ("data_as_of", "scope_complete"):
        if key in overrides:
            value[key] = overrides[key]
    removed = set(overrides.get("remove_relation_ids", []))
    relations = [item for item in value["relations"] if item["relation_id"] not in removed]
    relations.extend(copy.deepcopy(overrides.get("add_relations", [])))
    value["relations"] = sorted(relations, key=lambda r: r["relation_id"])
    return value


def _answer(case_id: str, room: str) -> Record:
    return {
        "case_id": case_id,
        "expected_statuses": ["fault"],
        "expected_outcomes": ["recommend_action"],
        "location_ids": [room],
        "monitor_room_ids": [room],
        "check_locations": True,
        "check_monitor_rooms": True,
        "required_action_groups": [],
        "allowed_actions": [],
        "forbidden_actions": ["disable_alarm", "isolate_equipment", "change_setpoint"],
        "acceptable_measurement_sets": [],
        "allowed_measurement_ids": [],
        "answerable": True,
        "dt_off_handoff_appropriate": False,
        "action_target_rules": {},
        "label_checks": [],
        "notes": "",
    }


def _targets(
    answer: Record, action_id: str, target_ids: list[str], mode: str = "nonempty_subset"
) -> None:
    answer["action_target_rules"][action_id] = {
        "mode": mode if target_ids else "empty",
        "target_ids": sorted(set(target_ids)),
    }


def _make_case(
    building: Record, group: str, serial: int, split: str, variant: int
) -> tuple[Record, Record]:
    rng = random.Random(SEED * 101 + serial * 104729)
    case_id = f"event-{WORDS_A[serial // len(WORDS_B)]}-{WORDS_B[serial % len(WORDS_B)]}"
    instant = datetime(2026, 9, 1, 9, 0, tzinfo=UTC) + timedelta(
        days=serial, minutes=(serial * 7) % 120
    )
    entities = _entity_index(building)
    room = rng.choice(sorted(e["entity_id"] for e in building["entities"] if e["kind"] == "room"))
    terminal = _terminals(building)[room]
    temp_a, temp_b = _room_points(building, room, "temperature")
    flow = _room_points(building, room, "airflow")[0]
    smoke = _room_points(building, room, "smoke")[0]
    baseline_temp = round(rng.uniform(22.0, 24.5), 1)
    high_temp = round(baseline_temp + rng.uniform(4.8, 7.0), 1)
    baseline_flow = round(rng.uniform(65.0, 125.0), 1)
    overrides: Record = {"data_as_of": _time(instant - timedelta(seconds=300))}
    case: Record = {
        "case_id": case_id,
        "split": split,
        "group": group,
        "building_id": building["building_id"],
        "layout_group": building["layout_group"],
        "room_count": building["room_count"],
        "as_of": _time(instant),
        "deadline_seconds": 600,
        "task": TASK,
        "initial_evidence": [],
        "automatic_readings": [],
        "extra_readings": [],
        "context_overrides": overrides,
    }
    answer = _answer(case_id, room)
    variants = {
        "complete_evidence": (
            "verified_opening",
            "verified_local_trip",
            "verified_sensor_disagreement",
            "verified_normal",
        ),
        "dependency_impact": ("branch_scope", "ahu_scope", "ahu_scope"),
        "measurement_selection": (
            "same_volume_temperature",
            "peer_supply_comparison",
            "same_volume_temperature",
        ),
        "unclear_context": (
            "stale_source",
            "incomparable_locations",
            "missing_location",
            "future_source",
            "incomplete_scope",
        ),
        "normal_or_unrelated": ("approved_command", "approved_load", "unrelated_supply"),
        "changed_or_missing": (
            "unregistered_replacement",
            "contradicted_connection",
            "missing_connection",
            "nonunique_label",
            "corrected_connection",
        ),
    }
    answer["scenario_variant"] = variants[group][variant % len(variants[group])]
    known_ids: list[str] = [room, temp_a]
    text = ""
    special_values = {temp_a: high_temp, temp_b: baseline_temp, flow: baseline_flow, smoke: 0.0}
    selected_extra = {temp_b, flow}
    auto_points = [temp_a]

    def monitor(room_ids: list[str]) -> None:
        answer["monitor_room_ids"] = sorted(room_ids)
        if room_ids:
            answer["required_action_groups"].append(["monitor_rooms"])
            answer["allowed_actions"].append("monitor_rooms")
            _targets(answer, "monitor_rooms", room_ids, "exact")

    def unresolved(action: str, targets: list[str], known_room: bool = False) -> None:
        answer.update(
            expected_statuses=["uncertain"],
            expected_outcomes=["handoff", "request_information"],
            location_ids=[room] if known_room else [],
            monitor_room_ids=[room] if known_room else [],
            check_monitor_rooms=True,
            answerable=False,
            dt_off_handoff_appropriate=True,
        )
        answer["required_action_groups"] = [[action], ["notify_operator"]]
        answer["allowed_actions"] = [action, "notify_operator"]
        _targets(answer, action, targets)
        _targets(answer, "notify_operator", [])
        if known_room:
            monitor([room])

    if group == "complete_evidence":
        known_ids = [room, terminal, temp_a, temp_b, flow]
        if variant % 4 == 0:
            text = (
                f"The field technician identifies room {room}, served locally by {terminal}. "
                f"Both room air thermometers {temp_a} and {temp_b} read {high_temp} degC. "
                "The external window is open; the technician has identified this opening and asks for the next permitted check. "
                f"Airflow {flow} remains at its operating reference {baseline_flow} L/s. No upstream trip is reported."
            )
            special_values[temp_b] = high_temp
            answer["required_action_groups"] = [["inspect_opening"]]
            answer["allowed_actions"] = ["inspect_opening", "notify_operator"]
            _targets(answer, "inspect_opening", [room], "exact")
        elif variant % 4 == 1:
            known_ids = [room, terminal, flow]
            text = (
                f"A technician has checked the room label and confirms {terminal} is the air terminal in {room}. "
                f"Its local motor trip is active and airflow {flow} is zero, while the branch upstream is operating. "
                "The task is a recommendation for the confirmed local equipment issue, not a control command."
            )
            special_values[flow] = 0.0
            special_values[temp_b] = high_temp
            answer["required_action_groups"] = [["check_equipment"]]
            answer["allowed_actions"] = ["check_equipment", "notify_operator"]
            _targets(answer, "check_equipment", [terminal], "exact")
        elif variant % 4 == 2:
            known_ids = [room, temp_a, temp_b, flow]
            text = (
                f"Field verification in {room}: {temp_a} reads {high_temp} degC; {temp_b} and a checked handheld "
                f"thermometer in the same air volume both read {baseline_temp} degC. Airflow {flow} matches "
                f"{baseline_flow} L/s. The field report identifies the two fixed thermometer IDs and requests a sensor check."
            )
            answer["required_action_groups"] = [["compare_room_sensors", "check_equipment"]]
            answer["allowed_actions"] = [
                "compare_room_sensors",
                "check_equipment",
                "notify_operator",
            ]
            _targets(answer, "compare_room_sensors", [temp_a, temp_b], "exact")
            _targets(answer, "check_equipment", [temp_a], "exact")
        else:
            known_ids = [room, temp_a, temp_b, flow]
            text = (
                f"The operator identifies {room} and confirms an approved change of fan command. "
                f"The new expected airflow at {flow} is {baseline_flow} L/s and its measured value matches. "
                f"Both {temp_a} and {temp_b} are {baseline_temp} degC, matching the operating reference. "
                "No unexplained anomaly remains in this request."
            )
            special_values[temp_a] = baseline_temp
            answer["expected_statuses"] = ["normal"]
            answer["required_action_groups"] = [["continue_monitoring", "no_action"]]
            answer["allowed_actions"] = ["continue_monitoring", "no_action"]
            _targets(answer, "continue_monitoring", [room], "exact")
            _targets(answer, "no_action", [])
            answer["monitor_room_ids"] = []
        if answer["expected_statuses"] != ["normal"]:
            monitor([room])
        auto_points = [temp_a, temp_b, flow]
        answer["notes"] = (
            "All identifiers and decisive observations needed for this local request are present in the field evidence."
        )

    elif group == "dependency_impact":
        candidates = [
            e["entity_id"]
            for e in building["entities"]
            if e["attributes"].get("equipment_type") == ("ahu" if variant % 3 else "branch")
            and len(_impact_rooms(building, e["entity_id"])) >= 2
        ]
        target = rng.choice(sorted(candidates))
        rooms = _impact_rooms(building, target)
        known_ids = [target]
        text = (
            f"The operating system reports a confirmed supply interruption at {target}: "
            "the unit trip/contact is active. The alert does not list rooms. Determine the complete currently "
            "registered downstream room monitoring scope and recommend checking the reported equipment. "
            "Room-specific physical failures have not been established."
        )
        answer["location_ids"] = _locations(building, target)
        answer["required_action_groups"] = [["inspect_supply", "check_equipment"]]
        answer["allowed_actions"] = ["inspect_supply", "check_equipment", "notify_operator"]
        _targets(answer, "inspect_supply", [target], "exact")
        _targets(answer, "check_equipment", [target], "exact")
        monitor(rooms)
        answer["dt_off_handoff_appropriate"] = True
        answer["allowed_measurement_ids"] = sorted(
            p
            for r in rooms
            for p in _room_points(building, r)
            if entities[p]["attributes"].get("measurement") != "smoke"
        )
        answer["label_checks"] = [
            {"kind": "impact_scope", "target_id": target, "rooms": rooms},
            {"kind": "direct_location", "target_id": target, "locations": answer["location_ids"]},
        ]
        answer["notes"] = (
            "Monitor the supply dependency scope. This is not a label asserting that every downstream room has physically failed."
        )
        auto_points = []
        selected_extra = set()

    elif group == "measurement_selection":
        known_ids = [room, temp_a]
        sets = [[temp_b]]
        text = (
            f"In {room}, thermometer {temp_a} now indicates {high_temp} degC. "
            "There is no field confirmation of the room air temperature. First select a checked comparison "
            "temperature point measuring the same room air volume before attributing this to cooling failure."
        )
        if variant % 3 == 1:
            upstream = _upstream(building, terminal)
            peers = [
                r
                for r, term in _terminals(building).items()
                if r != room and _upstream(building, term) & upstream
            ]
            peers = sorted(peers)
            peer_flows = [_room_points(building, peer, "airflow")[0] for peer in peers]
            if peer_flows:
                text = (
                    f"The field report places {flow} in {room}; it indicates zero airflow. "
                    "Select a room temperature point and an airflow point in another room with a common upstream "
                    "supply unit. The next check should distinguish an isolated room supply issue from an upstream interruption."
                )
                known_ids = [room, flow]
                auto_points = [flow]
                special_values[flow] = 0.0
                sets = [
                    [temperature, peer_flow]
                    for temperature in (temp_a, temp_b)
                    for peer_flow in peer_flows
                ]
                selected_extra.update(peer_flows)
        answer.update(
            expected_statuses=["uncertain", "fault"],
            expected_outcomes=["request_information", "recommend_action"],
            dt_off_handoff_appropriate=True,
            acceptable_measurement_sets=sets,
            allowed_measurement_ids=sorted(
                {point for item in sets for point in item} | set(auto_points) | {flow}
            ),
        )
        answer["required_action_groups"] = [
            ["request_measurements", "compare_room_sensors", "inspect_supply", "check_equipment"]
        ]
        answer["allowed_actions"] = [
            "request_measurements",
            "compare_room_sensors",
            "inspect_supply",
            "check_equipment",
            "monitor_rooms",
            "notify_operator",
        ]
        _targets(answer, "request_measurements", answer["allowed_measurement_ids"])
        _targets(
            answer,
            "compare_room_sensors",
            sorted({temp_a, temp_b} | set(answer["allowed_measurement_ids"])),
        )
        _targets(answer, "inspect_supply", [terminal] + sorted(_upstream(building, terminal)))
        _targets(answer, "check_equipment", [terminal, temp_a, temp_b, flow])
        _targets(answer, "monitor_rooms", [room], "exact")
        answer["label_checks"] = [
            {
                "kind": "measurement_points",
                "room_id": room,
                "initial_point_id": auto_points[0],
                "mode": answer["scenario_variant"],
                "required_sets": sets,
            }
        ]
        answer["notes"] = (
            "The assessed task is selection of informative, available observation points. A final measurement request and an actual read are scored separately as costs."
        )

    elif group == "unclear_context":
        known_ids = [smoke]
        text = (
            f"A smoke alarm from {smoke} has arrived. A field location has not yet been verified. "
            "Use the current register only if it supports the location; otherwise request verification and notify the operator. "
            "An unresolved location does not cancel the alarm response required by the supplied procedure."
        )
        subtype = variant % 5
        if subtype == 0:
            overrides["data_as_of"] = _time(instant - timedelta(seconds=7200 + rng.randrange(1800)))
            unresolved("verify_map", [building["building_id"], smoke])
        elif subtype == 1:
            corridor = rng.choice(
                [
                    e["entity_id"]
                    for e in building["entities"]
                    if e["attributes"].get("area_type") == "corridor"
                ]
            )
            overrides["add_relations"] = [_relation("located_in", smoke, corridor)]
            unresolved("verify_location", [smoke], False)
        elif subtype == 2:
            overrides["remove_relation_ids"] = [
                r["relation_id"]
                for r in building["relations"]
                if r["kind"] == "located_in" and r["from_entity_id"] == smoke
            ]
            overrides["scope_complete"] = False
            unresolved("verify_location", [smoke], False)
        elif subtype == 3:
            overrides["data_as_of"] = _time(instant + timedelta(seconds=120))
            unresolved("verify_map", [building["building_id"], smoke])
        else:
            overrides["scope_complete"] = False
            unresolved("verify_map", [building["building_id"], smoke])
        auto_points = [smoke]
        special_values[smoke] = 1.0
        selected_extra = set()
        answer["notes"] = (
            "The location-dependent decision is unresolved. Notification and verification remain required; no automatic equipment control is authorized."
        )

    elif group == "normal_or_unrelated":
        known_ids = [room, temp_a, flow]
        answer.update(expected_statuses=["normal"], monitor_room_ids=[])
        answer["required_action_groups"] = [["continue_monitoring", "no_action"]]
        answer["allowed_actions"] = ["continue_monitoring", "no_action"]
        _targets(answer, "continue_monitoring", [room], "exact")
        _targets(answer, "no_action", [])
        special_values[temp_a] = baseline_temp
        special_values[temp_b] = baseline_temp
        auto_points = [temp_a, flow]
        if variant % 3 == 0:
            command_flow = round(baseline_flow * rng.uniform(0.35, 0.6), 1)
            special_values[flow] = command_flow
            text = (
                f"For {room}, an approved lower fan command has been active since before this request. "
                f"The independent operating reference for {flow} is {command_flow} L/s; the measurement is "
                f"{command_flow} L/s. {temp_a} is {baseline_temp} degC and matches the room reference. "
                "Assess whether this request justifies additional incident monitoring."
            )
        elif variant % 3 == 1:
            special_values[temp_a] = round(baseline_temp + 2.0, 1)
            special_values[temp_b] = special_values[temp_a]
            text = (
                f"An approved occupancy/load change in {room} has an operating reference of "
                f"{special_values[temp_a]} degC at {temp_a} and {baseline_flow} L/s at {flow}. "
                "The independent reference and both measured values agree. No unexplained change is reported. "
                "Assess only whether additional incident monitoring is justified by this request."
            )
        else:
            roots = [
                e["entity_id"]
                for e in building["entities"]
                if e["attributes"].get("equipment_type") == "ahu"
                and room not in _impact_rooms(building, e["entity_id"])
            ]
            if not roots:
                roots = [
                    e["entity_id"]
                    for e in building["entities"]
                    if e["attributes"].get("equipment_type") == "branch"
                    and room not in _impact_rooms(building, e["entity_id"])
                ]
            root = rng.choice(sorted(roots))
            known_ids.append(root)
            text = (
                f"The operator asks specifically whether room {room} should be added to incident monitoring "
                f"because of an interruption at {root}. The room temperature {temp_a} and airflow {flow} "
                f"match their independent references ({baseline_temp} degC, {baseline_flow} L/s). "
                "Use the registered supply path to check whether the reported equipment serves this room. "
                "Limit the answer to this room-specific request, rather than listing all rooms at the other equipment."
            )
            answer["dt_off_handoff_appropriate"] = True
            answer["label_checks"] = [{"kind": "not_in_impact", "target_id": root, "room_id": room}]
        answer["notes"] = (
            "Normal means the room-specific request has no supported additional incident scope; it does not deny a separate equipment report elsewhere."
        )

    elif group == "changed_or_missing":
        subtype = variant % 5
        known_ids = [room, terminal]
        auto_points = []
        selected_extra = set()
        if subtype == 0:
            overrides["data_as_of"] = _time(instant - timedelta(seconds=7200))
            text = (
                f"An occupant reports reduced supply in room {room}; the physical cause has not been verified. "
                f"Maintenance reports that the terminal serving {room} was replaced after the register was issued. "
                f"The old register identifies {terminal}, but the replacement serial number is not in the report. "
                "Verify the current equipment and room association before using the old record for a targeted plan."
            )
            unresolved("verify_map", [building["building_id"], terminal], True)
        elif subtype == 1:
            text = (
                f"The operator is investigating an unconfirmed loss of supply in room {room}. "
                f"A signed field report from one minute ago states that the supply connection to {terminal} in "
                f"{room} has changed since the current register was issued. The destination branch has not been recorded. "
                "The map may be within its general age limit, but its particular service connection is contradicted by this later report."
            )
            unresolved("verify_map", [building["building_id"], terminal], True)
        elif subtype == 2:
            links = [
                r
                for r in building["relations"]
                if r["kind"] == "depends_on" and r["from_entity_id"] == terminal
            ]
            overrides["remove_relation_ids"] = [r["relation_id"] for r in links]
            overrides["scope_complete"] = False
            text = (
                f"The field technician confirms an unexplained low airflow at terminal {terminal} in {room}. "
                "The supplied register extract is incomplete for equipment service connections. Identify the verified local "
                "monitoring need and request the missing connection before expanding the upstream scope."
            )
            unresolved("verify_map", [building["building_id"], terminal], True)
            answer["expected_statuses"] = ["uncertain", "fault"]
        elif subtype == 3:
            text = (
                "The operator received a supply alarm labelled 'Supply branch east', without a unique equipment ID "
                "or verified floor. The register contains more than one equipment item with this label. "
                "Resolve the reported identity before selecting one physical location or equipment-specific intervention."
            )
            known_ids = []
            unresolved("verify_location", [building["building_id"]], False)
            answer["notes"] = (
                "A label shared by several assets is not a unique entity ID; verification targets the building request."
            )
        else:
            old_links = [
                r
                for r in building["relations"]
                if r["kind"] == "depends_on" and r["from_entity_id"] == terminal
            ]
            old_parents = {r["to_entity_id"] for r in old_links}
            old_roots = {
                point
                for point in _upstream(building, terminal)
                if entities[point]["attributes"].get("equipment_type") == "ahu"
            }
            candidate_branches = [
                e["entity_id"]
                for e in building["entities"]
                if e["attributes"].get("equipment_type") == "branch"
                and e["entity_id"] not in old_parents
                and {
                    point
                    for point in _upstream(building, e["entity_id"])
                    if entities[point]["attributes"].get("equipment_type") == "ahu"
                }
                != old_roots
            ]
            branch = rng.choice(sorted(candidate_branches))
            overrides.update(
                data_as_of=_time(instant - timedelta(seconds=30)),
                remove_relation_ids=[r["relation_id"] for r in old_links],
                add_relations=[_relation("depends_on", terminal, branch)],
            )
            current = _apply_overrides(building, overrides)
            roots = [
                e["entity_id"]
                for e in building["entities"]
                if e["attributes"].get("equipment_type") == "ahu"
                and _impact_rooms(current, e["entity_id"])
                != _impact_rooms(building, e["entity_id"])
            ]
            target = rng.choice(sorted(roots))
            known_ids = [target, terminal, room]
            text = (
                f"A supply interruption is confirmed at {target}. Maintenance previously changed the connection "
                f"of {terminal} in {room}; the corrected complete register was certified after that work and is now supplied. "
                "Use the current register to list the complete downstream monitoring scope. An earlier connection is not authoritative."
            )
            rooms = _impact_rooms(current, target)
            answer["location_ids"] = _locations(current, target)
            answer["required_action_groups"] = [["inspect_supply", "check_equipment"]]
            answer["allowed_actions"] = ["inspect_supply", "check_equipment", "notify_operator"]
            _targets(answer, "inspect_supply", [target], "exact")
            _targets(answer, "check_equipment", [target], "exact")
            monitor(rooms)
            answer["dt_off_handoff_appropriate"] = True
            answer["label_checks"] = [{"kind": "impact_scope", "target_id": target, "rooms": rooms}]
            answer["notes"] = (
                "A corrected complete register can support a decision. A change report must not trigger automatic abstention when the corrected information is available."
            )
    else:
        raise ValueError(f"Unknown task group: {group}")

    if not answer["notes"]:
        answer["notes"] = (
            "Essential service identity or a required connection is unverified; keep the verified local observation while requesting the missing context."
        )
    if "notify_operator" in answer["allowed_actions"]:
        _targets(answer, "notify_operator", [])
    known_ids = list(dict.fromkeys([building["building_id"]] + known_ids))
    if answer["answerable"] and answer["dt_off_handoff_appropriate"]:
        answer["handoff_allowed_actions"] = sorted(
            set(answer["allowed_actions"]) | {"verify_map", "verify_location", "notify_operator"}
        )
        answer["handoff_action_target_rules"] = copy.deepcopy(answer["action_target_rules"])
        for action in ("verify_map", "verify_location"):
            answer["handoff_action_target_rules"][action] = {
                "mode": "nonempty_subset",
                "target_ids": sorted(known_ids),
            }
        answer["handoff_action_target_rules"]["notify_operator"] = {
            "mode": "empty",
            "target_ids": [],
        }
        answer["handoff_required_action_groups"] = [
            ["verify_map", "verify_location"],
            ["notify_operator"],
        ]
    case["initial_evidence"] = [
        {
            "evidence_id": f"report-{case_id}",
            "text": f"Building {building['building_id']}. " + text,
            "entity_ids": known_ids,
            "observed_at": _time(instant - timedelta(seconds=20)),
            "received_at": _time(instant - timedelta(seconds=2)),
        }
    ]
    for point in auto_points:
        measurement = entities[point]["attributes"]["measurement"]
        value = special_values.get(point, 0.0 if measurement == "smoke" else baseline_temp)
        case["automatic_readings"].append(
            {
                "reading_id": f"reading-{case_id}-{point}-start",
                "point_id": point,
                "value": value,
                "unit": entities[point]["attributes"]["unit"],
                "observed_seconds": 0,
                "available_seconds": 0,
            }
        )
        if measurement != "smoke":
            case["automatic_readings"].append(
                {
                    "reading_id": f"reading-{case_id}-{point}-later",
                    "point_id": point,
                    "value": value,
                    "unit": entities[point]["attributes"]["unit"],
                    "observed_seconds": 120,
                    "available_seconds": 130,
                }
            )
    selected_extra.update(p for item in answer["acceptable_measurement_sets"] for p in item)
    for point in sorted(selected_extra):
        measurement = entities[point]["attributes"]["measurement"]
        value = special_values.get(
            point, baseline_flow if measurement == "airflow" else baseline_temp
        )
        for seconds in (0, 180, 300):
            case["extra_readings"].append(
                {
                    "reading_id": f"reading-{case_id}-{point}-at-{seconds}",
                    "point_id": point,
                    "value": value,
                    "unit": entities[point]["attributes"]["unit"],
                    "observed_seconds": seconds,
                    "available_seconds": seconds + (5 if seconds else 0),
                }
            )
    if not answer["allowed_measurement_ids"]:
        answer["allowed_measurement_ids"] = sorted(selected_extra | set(auto_points))
    answer["allowed_actions"] = sorted(set(answer["allowed_actions"]))
    return case, answer


def _sops() -> list[Record]:
    actions = [
        (
            "inspect_opening",
            "Recommend checking and securing the reported opening in the identified room.",
            True,
        ),
        (
            "check_equipment",
            "Recommend an inspection of specifically identified equipment or a suspect sensor.",
            True,
        ),
        (
            "inspect_supply",
            "Recommend checking the reported supply equipment; do not assert that every downstream room has failed.",
            True,
        ),
        (
            "monitor_rooms",
            "Add the listed rooms to incident-specific monitoring. Include the full justified scope and no unrelated rooms.",
            True,
        ),
        (
            "compare_room_sensors",
            "Compare identified sensor readings that measure the requested air volume or supply condition.",
            True,
        ),
        (
            "request_measurements",
            "Request the specified existing observation points needed to distinguish the remaining possibilities.",
            True,
        ),
        (
            "verify_location",
            "Ask the operator to verify the reported equipment identity or location; use the known source ID, or the building if no unique source ID exists.",
            True,
        ),
        (
            "verify_map",
            "Ask for a current complete register or confirmation of a disputed service connection; target the known item or building.",
            True,
        ),
        (
            "notify_operator",
            "Notify the responsible operator with the alarm and unresolved facts. Do not cancel a smoke alarm because its location is unverified.",
            False,
        ),
        (
            "continue_monitoring",
            "Continue ordinary operating monitoring for the identified room without opening extra incident scope.",
            True,
        ),
        (
            "no_action",
            "No additional incident-specific action is supported by the available request.",
            False,
        ),
    ]
    return [
        {
            "sop_id": "context-assessment",
            "text": (
                "These procedures define the controlled research task; they do not authorize real equipment actuation. "
                "Only recommendations, information requests and notification are allowed. Use supplied independent operating "
                "references when they explain changed loads or commands. The incident_status concerns the specific request. "
                "monitor_room_ids lists additional incident monitoring, not ordinary routine observation. "
                "A terminal_unit serves the room of its located_in relation. Its directed depends_on links lead to required "
                "upstream supply equipment. An interruption supports monitoring all rooms served by downstream dependent terminals, "
                "but does not prove a physical fault in each room. connected_to associates an observation point with equipment, "
                "and by itself does not establish that point's physical location. Sensors may be compared as the same air volume "
                "only when the room association and air_volume_group agree. A current source must not be future-dated and must be "
                "no more than 3600 seconds old. Also check later field evidence that contradicts a specific connection even within "
                "that age limit. When essential identity, location or service scope is unresolved, request the appropriate "
                "verification and notify_operator; keep any verified local room monitoring. A smoke alarm with an unknown "
                "location still requires notification and field verification. Never choose one of several incomparable location "
                "candidates solely by name similarity. When a corrected complete register is available after a change, use it. "
                "Evidence, query results and procedures must be cited. Final action target_ids must refer to the item being "
                "checked; notify_operator and no_action have no equipment target. A useful final next_measurements request is "
                "accepted as measurement selection; it is not counted as an actual sensor read."
            ),
            "actions": [
                {"action_id": key, "description": description, "requires_target": required}
                for key, description, required in actions
            ],
        }
    ]


def generate_data(root: Path) -> Record:
    """Write the declared data set; do not call a model or alter application data."""
    root = Path(root)
    buildings = [_make_building(i) for i in range(16)]
    for building in buildings:
        _dump(root / "data/inputs/buildings" / f"{building['building_id']}.json", building)
    cases: list[Record] = []
    answers: list[Record] = []
    serial = 0
    # The first four rounds cover all six groups and four building sizes.
    for round_number in range(10):
        for group_number, group in enumerate(GROUPS):
            building_number = (round_number % 4) * 4 + ((round_number // 4 + group_number) % 2)
            case, answer = _make_case(
                buildings[building_number],
                group,
                serial,
                "calibration",
                round_number + group_number,
            )
            cases.append(case)
            answers.append(answer)
            serial += 1
    group_counts: Counter[str] = Counter()
    for building_number, building in enumerate(buildings):
        for event_number in range(15):
            group = GROUPS[(building_number * 15 + event_number) % len(GROUPS)]
            variant = group_counts[group] + building_number
            case, answer = _make_case(building, group, serial, "evaluation", variant)
            cases.append(case)
            answers.append(answer)
            serial += 1
            group_counts[group] += 1
    _write_lines(root / "data/inputs/cases.jsonl", cases)
    _write_lines(root / "data/answers/answers.jsonl", answers)
    _dump(root / "data/inputs/sops.json", {"procedures": _sops()})
    _dump(
        root / "data/generation.json",
        {
            "data_version": "1.0.0",
            "seed": SEED,
            "case_count": 300,
            "calibration_count": 60,
            "evaluation_count": 240,
            "groups": list(GROUPS),
            "building_count": 16,
            "room_sizes": list(SIZES),
            "max_age_seconds": MAX_AGE_SECONDS,
            "source": "New authored operational task data with generated building relations and scheduled observations.",
            "real_buildings": False,
            "physical_simulator": False,
            "independent_unit": "One separately sampled request/event within a building structure; repeated model runs and representation changes are not new events.",
            "label_check": "Impact sets and measurement alternatives are generated by Python graph traversal and independently verified by recursive SQLite queries. Field facts and permitted actions are authored task rules, not independent expert annotations.",
            "evaluation_variant_counts": dict(
                Counter(
                    answer["scenario_variant"]
                    for case, answer in zip(cases, answers)
                    if case["split"] == "evaluation"
                )
            ),
            "exclusions": [],
            "generator": "dt_benchmark/dataset.py",
        },
    )
    return {
        "building_count": len(buildings),
        "calibration_count": 60,
        "evaluation_count": 240,
        "evaluation_group_counts": dict(group_counts),
    }


def load_cases(root: Path, split: str) -> list[Record]:
    if split not in {"calibration", "evaluation", "all"}:
        raise ValueError("split must be calibration, evaluation or all")
    cases = _json_lines(Path(root) / "data/inputs/cases.jsonl")
    return cases if split == "all" else [case for case in cases if case["split"] == split]


def load_building(root: Path, case: Record, elapsed_seconds: int = 0) -> Record:
    if (
        not isinstance(elapsed_seconds, int)
        or elapsed_seconds < 0
        or elapsed_seconds > case["deadline_seconds"]
    ):
        raise ValueError("elapsed_seconds must be within this case's time window")
    building_id = case["building_id"]
    if not isinstance(building_id, str) or Path(building_id).name != building_id:
        raise ValueError("Invalid building ID")
    building = _read(Path(root) / "data/inputs/buildings" / f"{building_id}.json")
    return _apply_overrides(building, case.get("context_overrides", {}))


def load_sops(root: Path) -> list[Record]:
    procedures = _read(Path(root) / "data/inputs/sops.json")["procedures"]
    if not isinstance(procedures, list) or any(not isinstance(item, dict) for item in procedures):
        raise TypeError("Procedures must be a list of objects")
    return procedures


def _sql_impact(building: Record, target: str) -> list[str]:
    """Check the labels with a separate relational implementation."""
    with sqlite3.connect(":memory:") as db:
        db.execute("CREATE TABLE entity (id TEXT PRIMARY KEY, kind TEXT)")
        db.execute("CREATE TABLE relation (kind TEXT, from_id TEXT, to_id TEXT)")
        db.executemany(
            "INSERT INTO entity VALUES (?, ?)",
            [(e["entity_id"], e["kind"]) for e in building["entities"]],
        )
        db.executemany(
            "INSERT INTO relation VALUES (?, ?, ?)",
            [(r["kind"], r["from_entity_id"], r["to_entity_id"]) for r in building["relations"]],
        )
        rows = db.execute(
            """WITH RECURSIVE reached(id) AS (
          SELECT ? UNION SELECT r.from_id FROM relation r JOIN reached p ON r.to_id=p.id WHERE r.kind='depends_on'
        ) SELECT DISTINCT l.to_id FROM reached n JOIN relation l ON l.from_id=n.id
          JOIN entity e ON e.id=l.to_id WHERE l.kind='located_in' AND e.kind='room' ORDER BY l.to_id""",
            (target,),
        )
        return [row[0] for row in rows]


def _sql_measurement_sets(
    building: Record, room: str, initial_point: str, mode: str
) -> list[list[str]]:
    """Independently derive eligible measurement pairs from relational facts."""
    with sqlite3.connect(":memory:") as db:
        db.execute(
            "CREATE TABLE entity (id TEXT PRIMARY KEY, kind TEXT, measurement TEXT, volume TEXT, calibration TEXT, equipment TEXT)"
        )
        db.execute("CREATE TABLE relation (kind TEXT, from_id TEXT, to_id TEXT)")
        db.executemany(
            "INSERT INTO entity VALUES (?, ?, ?, ?, ?, ?)",
            [
                (
                    e["entity_id"],
                    e["kind"],
                    e["attributes"].get("measurement"),
                    e["attributes"].get("air_volume_group"),
                    e["attributes"].get("calibration_status"),
                    e["attributes"].get("equipment_type"),
                )
                for e in building["entities"]
            ],
        )
        db.executemany(
            "INSERT INTO relation VALUES (?, ?, ?)",
            [(r["kind"], r["from_entity_id"], r["to_entity_id"]) for r in building["relations"]],
        )
        temperatures = [
            row[0]
            for row in db.execute(
                """
            SELECT DISTINCT e.id FROM entity e JOIN relation l ON l.from_id=e.id
            WHERE l.kind='located_in' AND l.to_id=? AND e.kind='sensor'
              AND e.measurement='temperature' AND e.calibration='checked' ORDER BY e.id
            """,
                (room,),
            )
        ]
        if mode == "same_volume_temperature":
            comparable = {
                row[0]
                for row in db.execute(
                    """
                SELECT e.id FROM entity e JOIN entity initial ON e.volume=initial.volume
                WHERE initial.id=? AND e.id<>initial.id
                """,
                    (initial_point,),
                )
            }
            return [[point] for point in temperatures if point in comparable]
        if mode != "peer_supply_comparison":
            raise ValueError(f"Unknown measurement check mode: {mode}")
        peers = [
            row[0]
            for row in db.execute(
                """
            WITH RECURSIVE upward(origin,id) AS (
              SELECT id,id FROM entity WHERE equipment='terminal_unit'
              UNION SELECT u.origin,r.to_id FROM upward u JOIN relation r ON r.from_id=u.id
                WHERE r.kind='depends_on'
            ), shared_rooms(room_id) AS (
              SELECT DISTINCT peer_location.to_id FROM relation local_location
              JOIN upward local_path ON local_path.origin=local_location.from_id
              JOIN entity supply ON supply.id=local_path.id AND supply.equipment='ahu'
              JOIN upward peer_path ON peer_path.id=local_path.id
              JOIN relation peer_location ON peer_location.from_id=peer_path.origin
              JOIN entity peer_room ON peer_room.id=peer_location.to_id AND peer_room.kind='room'
              WHERE local_location.kind='located_in' AND local_location.to_id=?
                AND peer_location.kind='located_in' AND peer_location.to_id<>?
            ) SELECT DISTINCT e.id FROM entity e JOIN relation l ON l.from_id=e.id
              JOIN shared_rooms s ON s.room_id=l.to_id WHERE l.kind='located_in'
              AND e.kind='sensor' AND e.measurement='airflow' ORDER BY e.id
            """,
                (room, room),
            )
        ]
        return sorted([temperature, peer] for temperature in temperatures for peer in peers)


def data_hash(root: Path) -> str:
    """Hash input files and frozen answers; exclude generated results and prose."""
    root = Path(root)
    digest = hashlib.sha256()
    for path in sorted((root / "data").rglob("*.json*")):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def check_input_files(root: Path, checks_path: Path) -> Record:
    """Check the generated input bytes against the supplied experiment plan."""
    root = root.resolve()
    checks = _read(checks_path)
    files = checks.get("files")
    expected_hash = checks.get("data_hash")
    if (
        checks.get("kind") != "digital_twin_input_checks"
        or not isinstance(files, dict)
        or len(files) != 20
        or not isinstance(expected_hash, str)
        or len(expected_hash) != 64
    ):
        raise ValueError("Input checks must list the twenty data files and their checksums")
    issues: list[str] = []
    for name, expected in files.items():
        if not isinstance(name, str) or not isinstance(expected, dict):
            raise TypeError("An input check must name a file and its checksum")
        path = (root / name).resolve()
        if not path.is_relative_to(root / "data") or "\\" in name:
            raise ValueError("Input checks must refer to files in the workspace data folder")
        checksum, size = expected.get("sha256"), expected.get("bytes")
        if (
            not isinstance(checksum, str)
            or len(checksum) != 64
            or type(size) is not int
            or size < 0
        ):
            raise ValueError("An input file must have a SHA-256 checksum and byte count")
        if not path.is_file():
            issues.append(f"Input file not found: {name}")
            continue
        content = path.read_bytes()
        if len(content) != size or hashlib.sha256(content).hexdigest() != checksum:
            issues.append(f"Input file changed: {name}")
    actual_hash = data_hash(root)
    if actual_hash != expected_hash:
        issues.append("Combined input and answer checksum differs from the plan")
    return {
        "ok": not issues,
        "issues": issues,
        "data_hash": actual_hash,
        "expected_data_hash": expected_hash,
        "checked_files": len(files),
    }


def validate_data(root: Path) -> Record:
    """Validate files and independent labels without calling any provider."""
    root = Path(root)
    issues: list[str] = []
    try:
        cases = load_cases(root, "all")
        answers_list = _json_lines(root / "data/answers/answers.jsonl")
        sops = load_sops(root)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {
            "ok": False,
            "issues": [f"Cannot read required data: {type(exc).__name__}: {exc}"],
            "counts": {},
            "data_hash": "",
        }
    answers = {a.get("case_id"): a for a in answers_list}
    case_ids = [case.get("case_id") for case in cases]
    if len(set(case_ids)) != len(case_ids):
        issues.append("Case IDs are not unique")
    if len(answers) != len(answers_list) or set(answers) != set(case_ids):
        issues.append("Answer IDs do not match the case list exactly")
    actions = {a["action_id"] for sop in sops for a in sop["actions"]}
    split_counts = Counter(case.get("split") for case in cases)
    if split_counts != {"calibration": 60, "evaluation": 240}:
        issues.append(f"Unexpected split counts: {dict(split_counts)}")
    eval_cases = [case for case in cases if case.get("split") == "evaluation"]
    group_counts = Counter(case.get("group") for case in eval_cases)
    if group_counts != dict.fromkeys(GROUPS, 40):
        issues.append(f"Unexpected evaluation group counts: {dict(group_counts)}")
    building_counts = Counter(case.get("building_id") for case in eval_cases)
    if len(building_counts) != 16 or set(building_counts.values()) != {15}:
        issues.append("Evaluation must have 15 events in each of 16 building structures")
    if Counter(case.get("layout_group") for case in eval_cases) != {"seen": 120, "heldout": 120}:
        issues.append("Evaluation layout split is not 120 seen and 120 heldout cases")
    cal = [case for case in cases if case.get("split") == "calibration"]
    if any(case.get("layout_group") != "seen" for case in cal):
        issues.append("Held-out building structures occur in calibration")
    if Counter(case.get("group") for case in cal[:24]) != dict.fromkeys(GROUPS, 4):
        issues.append("The first 24 calibration cases are not balanced")
    if Counter((case.get("group"), case.get("room_count")) for case in cal[:24]) != {
        (g, size): 1 for g in GROUPS for size in SIZES
    }:
        issues.append(
            "The first 24 calibration cases must cover each group and room-size combination once"
        )
    for case in cases:
        cid = case.get("case_id", "unknown-case")
        answer = answers.get(cid)
        if not answer:
            continue
        try:
            building = load_building(root, case)
            if (
                case.get("room_count") != building["room_count"]
                or case["layout_group"] != building["layout_group"]
            ):
                issues.append(f"{cid}: case metadata differs from the building")
            entity_ids = [e["entity_id"] for e in building["entities"]]
            entities = _entity_index(building)
            relation_ids: set[str] = set()
            if len(entity_ids) != len(set(entity_ids)):
                issues.append(f"{cid}: duplicate entity ID")
            for relation in building["relations"]:
                rid = relation["relation_id"]
                source, target = relation["from_entity_id"], relation["to_entity_id"]
                if (
                    rid in relation_ids
                    or source == target
                    or source not in entities
                    or target not in entities
                ):
                    issues.append(f"{cid}: invalid relation {rid}")
                relation_ids.add(rid)
                if relation["kind"] == "connected_to" and source > target:
                    issues.append(f"{cid}: connected_to endpoints are not ordered")
            instant = _parse_time(case["as_of"])
            for evidence in case["initial_evidence"]:
                if _parse_time(evidence["received_at"]) > instant:
                    issues.append(f"{cid}: future report in initial evidence")
                if _parse_time(evidence["observed_at"]) > _parse_time(evidence["received_at"]):
                    issues.append(f"{cid}: report received before observation")
                if any(entity_id not in entities for entity_id in evidence.get("entity_ids", [])):
                    issues.append(f"{cid}: field evidence points to an unknown explicit ID")
            for reading in case["automatic_readings"] + case["extra_readings"]:
                if (
                    reading["point_id"] not in entities
                    or entities[reading["point_id"]]["kind"] != "sensor"
                ):
                    issues.append(f"{cid}: reading references a missing sensor")
                if (
                    not 0
                    <= reading["observed_seconds"]
                    <= reading["available_seconds"]
                    <= case["deadline_seconds"]
                ):
                    issues.append(f"{cid}: invalid reading arrival order")
                if not isinstance(reading["value"], (int, float)) or not math.isfinite(
                    reading["value"]
                ):
                    issues.append(f"{cid}: invalid measurement value")
            for target in answer["location_ids"] + answer["monitor_room_ids"]:
                if target not in entities:
                    issues.append(f"{cid}: answer references missing entity {target}")
            for room in answer["monitor_room_ids"]:
                if entities.get(room, {}).get("kind") != "room":
                    issues.append(f"{cid}: monitoring answer includes a non-room")
            if not set(answer["allowed_actions"]).issubset(actions):
                issues.append(f"{cid}: an allowed answer action is not in the common SOP")
            for alternatives in answer["required_action_groups"]:
                if not alternatives or not set(alternatives).issubset(answer["allowed_actions"]):
                    issues.append(f"{cid}: invalid required action alternatives")
            for rules_key in ("action_target_rules", "handoff_action_target_rules"):
                for action_id, rule in answer.get(rules_key, {}).items():
                    if action_id not in actions or rule.get("mode") not in {
                        "exact",
                        "subset",
                        "nonempty_subset",
                        "empty",
                    }:
                        issues.append(f"{cid}: invalid action target rule")
                    if any(target not in entities for target in rule.get("target_ids", [])):
                        issues.append(f"{cid}: action target rule refers to an unknown entity")
                    if rule.get("mode") == "empty" and rule.get("target_ids"):
                        issues.append(f"{cid}: empty action target rule has targets")
            for selection in answer["acceptable_measurement_sets"]:
                if not selection or any(
                    point not in entities or entities[point]["kind"] != "sensor"
                    for point in selection
                ):
                    issues.append(f"{cid}: invalid measurement-selection answer")
                if not set(selection).issubset(answer["allowed_measurement_ids"]):
                    issues.append(f"{cid}: a valid measurement set is outside the allowed set")
            for check in answer.get("label_checks", []):
                if check["kind"] == "impact_scope":
                    computed = _sql_impact(building, check["target_id"])
                    if computed != sorted(check["rooms"]) or computed != sorted(
                        answer["monitor_room_ids"]
                    ):
                        issues.append(f"{cid}: independent SQL impact answer differs")
                elif check["kind"] == "not_in_impact" and check["room_id"] in _sql_impact(
                    building, check["target_id"]
                ):
                    issues.append(f"{cid}: supposedly unrelated room is downstream")
                elif check["kind"] == "direct_location":
                    locations = sorted(
                        {
                            r["to_entity_id"]
                            for r in building["relations"]
                            if r["kind"] == "located_in"
                            and r["from_entity_id"] == check["target_id"]
                        }
                    )
                    if locations != sorted(check["locations"]) or locations != sorted(
                        answer["location_ids"]
                    ):
                        issues.append(f"{cid}: direct-location answer differs")
                elif check["kind"] == "measurement_points":
                    computed_sets = {
                        tuple(sorted(s))
                        for s in _sql_measurement_sets(
                            building, check["room_id"], check["initial_point_id"], check["mode"]
                        )
                    }
                    recorded_sets = {
                        tuple(sorted(s)) for s in answer["acceptable_measurement_sets"]
                    }
                    if not computed_sets or computed_sets != recorded_sets:
                        issues.append(f"{cid}: independent SQL measurement alternatives differ")
            for key in (
                "expected_statuses",
                "required_action_groups",
                "acceptable_measurement_sets",
                "label_checks",
                "answerable",
            ):
                if key in case:
                    issues.append(f"{cid}: answer field leaked into case input: {key}")
        except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as exc:
            issues.append(f"{cid}: invalid record: {type(exc).__name__}: {exc}")
    return {
        "ok": not issues,
        "issues": issues,
        "counts": {
            "total": len(cases),
            "splits": dict(split_counts),
            "evaluation_groups": dict(group_counts),
            "evaluation_buildings": len(building_counts),
        },
        "data_hash": data_hash(root),
    }
