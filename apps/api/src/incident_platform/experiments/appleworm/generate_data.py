"""Generate the same physical cases and observations used in the AppleWorm report."""

from __future__ import annotations

import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import NDArray

from . import physical_model as physics
from .files import Record, file_hash, read_object, utc_now, write_json
from .physical_model import FloatArray, OfficeModel

FRAME_COUNT = 24
STEP = 300
ALERT_SECOND = 2700
FEATURE_FRAMES = (7, 8, 9, 10)
FEATURE_TIMES = (-300, 0, 300, 600)
RHO_LEVELS = (0.1, 0.8)
NORMAL_SEED = 2026120300
TEST_SEED = 2026120500
SIGNATURE_PER_KIND = 90
NORMAL_COUNT = 160
PER_MECHANISM = 4
WORLDS = {
    "baseline": {"rho": 0.1, "point_missing_probability": 0.11, "persistent_loss_probability": 0.0},
    "correlation_only": {
        "rho": 0.8,
        "point_missing_probability": 0.11,
        "persistent_loss_probability": 0.0,
    },
    "missing": {"rho": 0.1, "point_missing_probability": 0.23, "persistent_loss_probability": 0.32},
    "both": {"rho": 0.8, "point_missing_probability": 0.23, "persistent_loss_probability": 0.32},
}
NORMAL_REGIMES = ("steady", "known_fan_command_step", "known_heat_load_step", "both_known_steps")
DESIGN_ROLES = (
    ("furnished_office", 1, "original_reference_layout"),
    ("da_nang_training_centre", 0, "original_reference_layout"),
    ("simulated_holdout", 2, "new_structural_stress_layout"),
)


def make_seed(base: int, *parts: str | int) -> int:
    # The published study's seed text is part of its input identity.
    text = "|".join(map(str, ("sims-multiaxis-v2", base, *parts)))
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")


def check_protocol(path: Path) -> Record:
    protocol = read_object(path)
    seeds, cohort = protocol["seeds"], protocol["cohort"]
    if seeds["test_cli_base"] != TEST_SEED or seeds["normal_calibration_cli_base"] != NORMAL_SEED:
        raise ValueError("Use the published test and normal-calibration seed bases.")
    if cohort["whole_episodes_per_mechanism_per_handler"] != PER_MECHANISM:
        raise ValueError("Use four whole episodes per mechanism and air unit.")
    if cohort["layouts"] != [item[0] for item in DESIGN_ROLES]:
        raise ValueError("Use the three study layouts in the published order.")
    return protocol


def copy_designs(designs_path: Path, output: Path, protocol: Record) -> Path:
    source_entries = protocol.get("designs", protocol.get("provenance", {}).get("designs"))
    if not isinstance(source_entries, list):
        raise TypeError("The protocol must list each design and its SHA-256.")
    expected = {item["name"]: item for item in source_entries}
    if set(expected) != {item[0] for item in DESIGN_ROLES}:
        raise ValueError("The protocol must list exactly the three study designs.")
    records = []
    for name, index, role in DESIGN_ROLES:
        source = designs_path / f"{name}.json"
        if file_hash(source) != expected[name]["sha256"]:
            raise ValueError(f"The study design bytes changed: {name}")
        target = output / "designs" / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        records.append(
            {
                "name": name,
                "model_index": index,
                "role": role,
                "path": f"designs/{name}.json",
                "sha256": file_hash(target),
            }
        )
    manifest = output / "design_manifest.json"
    write_json(
        manifest,
        {
            "created_at_utc": utc_now(),
            "designs": records,
            "source_hashes": {
                "physical_model.py": file_hash(Path(physics.__file__)),
                "generate_data.py": file_hash(Path(__file__)),
            },
        },
    )
    return manifest


def load_designs(manifest_path: Path) -> tuple[Record, list[tuple[Record, OfficeModel]]]:
    manifest = read_object(manifest_path)
    loaded = []
    for entry in manifest["designs"]:
        if entry["name"] not in {item[0] for item in DESIGN_ROLES}:
            raise ValueError("The design is not in the study cohort.")
        path = manifest_path.parent / entry["path"]
        if file_hash(path) != entry["sha256"]:
            raise ValueError("The study design checksum does not match.")
        model = OfficeModel(path)
        if len(model.handlers) != 3:
            raise ValueError("Each study layout must have three air units.")
        loaded.append((entry, model))
    return manifest, loaded


def healthy_path(
    model: OfficeModel,
    parameters: Record,
    plan: Record,
    *,
    step_seconds: int = STEP,
    frame_count: int = FRAME_COUNT,
) -> tuple[FloatArray, FloatArray]:
    outside = parameters["outside"]
    load, initial = np.array(parameters["load"]), np.array(parameters["initial"])
    physical, seen = model.make_path(
        physics.NORMAL,
        plan["handler"],
        1.0,
        0,
        0,
        outside,
        load,
        initial,
        step_seconds=step_seconds,
        frame_count=frame_count,
    )
    if plan["regime"] == "steady":
        return physical, seen
    switch = plan["step_seconds"] // step_seconds
    changed_load = load + np.array(plan["load_increment_w"])
    changed_initial = physical[switch - 1, : len(model.rooms)].copy()
    kind = physics.SCHEDULE if plan["fan_factor"] != 1.0 else physics.NORMAL
    after_physical, after_seen = model.make_path(
        kind,
        plan["handler"],
        plan["fan_factor"],
        0,
        frame_count,
        outside,
        changed_load,
        changed_initial,
        step_seconds=step_seconds,
        frame_count=frame_count,
    )
    take = frame_count - switch
    return (
        np.concatenate((physical[:switch], after_physical[:take])),
        np.concatenate((seen[:switch], after_seen[:take])),
    )


def physical_paths(
    model: OfficeModel,
    parameters: Record,
    plan: Record,
    *,
    step_seconds: int = STEP,
    frame_count: int = FRAME_COUNT,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    clean, nominal = healthy_path(
        model, parameters, plan, step_seconds=step_seconds, frame_count=frame_count
    )
    if parameters["kind"] == physics.NORMAL:
        return clean.copy(), nominal.copy(), clean, nominal
    if plan["regime"] != "steady":
        raise ValueError("Combined faults and command changes are outside this study cohort.")
    scale = STEP // step_seconds
    physical, seen = model.make_path(
        parameters["kind"],
        parameters["location"],
        parameters["strength"],
        parameters["start_frame"] * scale,
        parameters["end_frame"] * scale,
        parameters["outside"],
        np.array(parameters["load"]),
        np.array(parameters["initial"]),
        step_seconds=step_seconds,
        frame_count=frame_count,
    )
    return physical, seen, clean, nominal


def fine_paths(
    model: OfficeModel,
    parameters: Record,
    plan: Record,
    coarse_physical: FloatArray,
    coarse_clean: FloatArray,
) -> tuple[FloatArray, FloatArray, float]:
    physical, _, clean, _ = physical_paths(
        model, parameters, plan, step_seconds=60, frame_count=120
    )
    maximum = max(
        float(np.max(np.abs(physical[4::5] - coarse_physical))),
        float(np.max(np.abs(clean[4::5] - coarse_clean))),
    )
    if maximum >= 1e-8:
        raise ValueError("The two sampling steps disagree on physical temperatures or flows.")
    return physical, clean, maximum


def group_name(design: str, handler: int) -> str:
    return f"{design}__h{handler}"


def kinds() -> tuple[str, ...]:
    return (
        physics.NORMAL,
        physics.FAN,
        physics.ALL_OUTLETS,
        physics.OUTLET,
        physics.COOLING,
        physics.SENSOR,
    )


def source_class(kind: str, room_count: int) -> str:
    # A single-outlet unit cannot distinguish unit loss from its only outlet loss.
    names = {
        physics.NORMAL: "normal",
        physics.FAN: "common_airflow_loss",
        physics.ALL_OUTLETS: "common_airflow_loss",
        physics.OUTLET: "one_outlet_loses_airflow",
        physics.COOLING: "weak_cooling",
        physics.SENSOR: "sensor_bias",
    }
    if kind == physics.OUTLET and room_count == 1:
        return names[physics.FAN]
    return names[kind]


def draw_parameters(
    model: OfficeModel, handler: int, kind: str, rng: np.random.Generator
) -> Record:
    """Use the published physical distributions and random draw order."""
    rooms = np.flatnonzero(model.room_handler == handler)
    temperatures = np.flatnonzero(np.isin(model.temp_room, rooms))
    site = int(
        rng.choice(rooms)
        if kind == physics.OUTLET
        else rng.choice(temperatures)
        if kind == physics.SENSOR
        else handler
    )
    outside = model.outside + rng.uniform(-2.5, 2.5)
    load = model.load * rng.uniform(0.65, 1.35, len(model.rooms))
    initial = model.initial + rng.uniform(-0.7, 0.7, len(model.rooms))
    start, duration = int(rng.integers(4, 9)), int(rng.integers(4, 9))
    strength = (
        float(rng.uniform(0.35, 3.1) * rng.choice([-1, 1]))
        if kind == physics.SENSOR
        else float(rng.uniform(0.32, 0.9))
    )
    return {
        "kind": kind,
        "location": site,
        "strength": strength,
        "start_frame": start,
        "end_frame": start + duration,
        "outside": float(outside),
        "load": load.tolist(),
        "initial": initial.tolist(),
        "handler_index": handler,
    }


def operating_plan(model: OfficeModel, handler: int, regime: str) -> Record:
    rooms = np.flatnonzero(model.room_handler == handler)
    fan = 0.7 if regime in ("known_fan_command_step", "both_known_steps") else 1.0
    delta = np.zeros(len(model.rooms))
    if regime in ("known_heat_load_step", "both_known_steps"):
        delta[rooms] = 150.0
    commands = []
    if fan != 1.0:
        commands.append(
            {
                "entity_id": model.handlers[handler],
                "quantity": "known_fan_command_factor",
                "value": fan,
                "available_at_seconds": 2400,
                "effective_at_seconds": 2400,
            }
        )
    for index in rooms:
        if delta[index]:
            commands.append(
                {
                    "entity_id": model.rooms[index],
                    "quantity": "known_heat_load_increment_w",
                    "value": float(delta[index]),
                    "available_at_seconds": 2400,
                    "effective_at_seconds": 2400,
                }
            )
    return {
        "regime": regime,
        "handler": handler,
        "step_seconds": 2400,
        "fan_factor": fan,
        "load_increment_w": delta.tolist(),
        "commands": commands,
    }


def features(model: OfficeModel, handler: int) -> tuple[list[Record], list[bool], list[int]]:
    choices: list[Record] = []
    for second in FEATURE_TIMES:
        for index, point in enumerate(model.names):
            choices.append(
                {
                    "name": f"{point}_at_{second}_seconds",
                    "second": second,
                    "points": [point],
                    "cuts": [-0.45, 0.45] if index < len(model.temp_names) else [-0.04, 0.04],
                }
            )
    served = set(np.flatnonzero(model.room_handler == handler).tolist())
    allowed_points = {
        model.temp_names[i] for i, room in enumerate(model.temp_room) if int(room) in served
    }
    allowed_points.update(model.names[len(model.temp_names) + room] for room in served)
    candidate = [
        choice["second"] >= 0 and choice["points"][0] in allowed_points for choice in choices
    ]
    automatic = [i for i, choice in enumerate(choices) if choice["second"] == -300]
    return choices, candidate, automatic


def flattened[Scalar: np.generic](array: NDArray[Scalar]) -> NDArray[Scalar]:
    return cast(NDArray[Scalar], array[np.array(FEATURE_FRAMES)].reshape(-1))


def impact_rows(model: OfficeModel, physical: FloatArray, clean: FloatArray) -> list[list[str]]:
    return [sorted(row) for row in physics.physical_impact(model, (physical - clean)[8:11])]


def signature_rows(model: OfficeModel, handler: int, model_index: int, count: int) -> list[Record]:
    rng = np.random.default_rng(510032 + model_index * 100 + handler)
    result: list[Record] = []
    for kind in kinds():
        if kind == physics.ALL_OUTLETS:
            continue
        for _ in range(count):
            parameters = draw_parameters(model, handler, kind, rng)
            plan = operating_plan(model, handler, "steady")
            physical, seen, clean, nominal = physical_paths(model, parameters, plan)
            result.append(
                {
                    "source": source_class(kind, int((model.room_handler == handler).sum())),
                    "readings": flattened(seen - nominal).tolist(),
                    "history": np.zeros(len(FEATURE_FRAMES) * len(model.names)).tolist(),
                    "rooms_by_step": impact_rows(model, physical, clean),
                }
            )
    return result


def observation_components(
    model: OfficeModel, parameters: Record, plan: Record, seeds: dict[str, int]
) -> Record:
    rng = np.random.default_rng(seeds["forecast"])
    predicted_parameters = dict(parameters)
    predicted_parameters["load"] = (
        np.array(parameters["load"]) * rng.uniform(0.78, 1.23, len(model.rooms))
    ).tolist()
    predicted_parameters["outside"] = parameters["outside"] + float(rng.normal(0, 1.1))
    # Only known operating inputs enter the healthy prediction, never fault controls.
    _, expected = healthy_path(model, predicted_parameters, plan)
    noise = np.random.default_rng(seeds["noise"])
    common = float(noise.normal())
    independent_temperature = noise.normal(size=(FRAME_COUNT, len(model.temp_names)))
    independent_flow = noise.normal(size=(FRAME_COUNT, len(model.rooms)))
    missing = np.random.default_rng(seeds["missing"])
    uniforms = missing.random((FRAME_COUNT, len(model.names)))
    persistent_draw = float(missing.random())
    persistent_point = int(missing.integers(len(model.names)))
    return {
        "expected": expected,
        "forecast_parameters": predicted_parameters,
        "common_temperature_factor": common,
        "independent_temperature": independent_temperature,
        "independent_flow": independent_flow,
        "missing_uniforms": uniforms,
        "persistent_draw": persistent_draw,
        "persistent_point": persistent_point,
    }


def observed_row(
    model: OfficeModel,
    seen: FloatArray,
    components: Record,
    rho: float,
    point_missing_probability: float = 0.0,
    persistent_loss_probability: float = 0.0,
) -> tuple[Record, Record]:
    count = len(model.temp_names)
    noise = np.empty_like(seen)
    noise[:, :count] = 0.12 * (
        np.sqrt(rho) * components["common_temperature_factor"]
        + np.sqrt(1 - rho) * components["independent_temperature"]
    )
    noise[:, count:] = 0.012 * components["independent_flow"]
    observed = seen + noise
    residual = observed - components["expected"]
    # The same episode factor is present in history, passive evidence and queries.
    # No special subtraction hides the past; the original fitted forecast uses it.
    history_by_point = residual[:4].mean(axis=0)
    history = np.tile(history_by_point, len(FEATURE_FRAMES))
    ready = components["missing_uniforms"] >= point_missing_probability
    persistent = (
        persistent_loss_probability > 0
        and components["persistent_draw"] < persistent_loss_probability
    )
    if persistent:
        ready[7:11, components["persistent_point"]] = False
    # Healthy history frames are an always-recorded calibration prefix, as in the
    # original study. The evaluation missingness law applies to passive/query data.
    ready[:4] = True
    values, available = flattened(residual), flattened(ready)
    row = {
        "readings": [
            float(value) if keep else None for value, keep in zip(values, available, strict=True)
        ],
        "history": history.tolist(),
    }
    observation_checks = {
        "raw_temperature_noise": noise[:, :count],
        "noise": noise,
        "observed": observed,
        "residual": residual,
        "available": ready,
        "persistent_loss": bool(persistent),
        "persistent_point": model.names[components["persistent_point"]] if persistent else None,
    }
    return row, observation_checks


def seed_set(
    base: int, phase: str, design: str, handler: int, kind: str, repetition: int
) -> dict[str, int]:
    return {
        part: make_seed(base, phase, design, handler, kind, repetition, part)
        for part in ("physical", "forecast", "noise", "missing")
    }


def generate_training(
    manifest_path: Path,
    output: Path,
    normal_seed: int = NORMAL_SEED,
    signature_per_kind: int = SIGNATURE_PER_KIND,
    normal_count: int = NORMAL_COUNT,
) -> list[Record]:
    manifest, loaded = load_designs(manifest_path)
    output = Path(output)
    index = []
    for entry, model in loaded:
        for handler, handler_name in enumerate(model.handlers):
            group = group_name(entry["name"], handler)
            choices, candidate, automatic = features(model, handler)
            signatures = signature_rows(model, handler, entry["model_index"], signature_per_kind)
            normal_by_rho: dict[str, list[Record]] = {str(rho): [] for rho in RHO_LEVELS}
            normal_noise: dict[str, list[list[float]]] = {str(rho): [] for rho in RHO_LEVELS}
            normal_metadata = []
            for repeat in range(normal_count):
                seeds = seed_set(
                    normal_seed,
                    "normal_calibration",
                    entry["name"],
                    handler,
                    physics.NORMAL,
                    repeat,
                )
                parameters = draw_parameters(
                    model, handler, physics.NORMAL, np.random.default_rng(seeds["physical"])
                )
                # Use the same balanced ordering for normal operating conditions.
                # Every calibration row enters the shared covariance fit.
                regime = NORMAL_REGIMES[(repeat // 2) % len(NORMAL_REGIMES)]
                plan = operating_plan(model, handler, regime)
                _, seen, _, _ = physical_paths(model, parameters, plan)
                components = observation_components(model, parameters, plan, seeds)
                for rho in RHO_LEVELS:
                    row, diag = observed_row(model, seen, components, rho)
                    row.update(
                        source="normal",
                        normal_case_id=f"cal-{group}-{repeat:03d}",
                        rooms_by_step=[[], [], []],
                        context={"commands": plan["commands"]},
                    )
                    normal_by_rho[str(rho)].append(row)
                    normal_noise[str(rho)].append(flattened(diag["noise"]).tolist())
                normal_metadata.append(
                    {
                        "normal_case_id": f"cal-{group}-{repeat:03d}",
                        "regime": regime,
                        "seeds": {name: str(value) for name, value in seeds.items()},
                    }
                )
            path = output / "training" / f"{group}.json"
            document = {
                "group": group,
                "design": entry["name"],
                "design_role": entry["role"],
                "design_sha256": entry["sha256"],
                "handler_index": handler,
                "handler": handler_name,
                "point_names": model.names,
                "room_names": model.rooms,
                "served_rooms": [
                    model.rooms[i] for i in np.flatnonzero(model.room_handler == handler)
                ],
                "choices": choices,
                "candidate_mask": candidate,
                "automatic_indexes": automatic,
                "candidate_indexes": [i for i, allow in enumerate(candidate) if allow],
                "candidate_index_map": {
                    choices[i]["name"]: i for i, allow in enumerate(candidate) if allow
                },
                "feature_frames": list(FEATURE_FRAMES),
                "feature_times_seconds": list(FEATURE_TIMES),
                "signature_rows": signatures,
                "normal_calibration_rows": normal_by_rho,
                "normal_metadata": normal_metadata,
                "normal_calibration_seed": normal_seed,
                "signature_seed": 510032 + entry["model_index"] * 100 + handler,
                "signature_source_counts": dict(Counter(row["source"] for row in signatures)),
                "normal_count_per_rho": normal_count,
                "normal_independent_physical_cases": normal_count,
                "normal_regime_counts": dict(Counter(row["regime"] for row in normal_metadata)),
                "calibration_split": "No split or fitted history regression. Subtract history once with fixed unit gain, then fit covariance/shared factor on all160 independent normal episodes perrho; identical calibration for every policy.",
                "point_noise": dict(zip(model.names, model.noise.tolist(), strict=True)),
                "feature_noise_scales": np.tile(model.noise, len(FEATURE_FRAMES)).tolist(),
                "sensor_error_scale": dict(zip(model.names, model.noise.tolist(), strict=True)),
                "preprocessing": "readings are raw observed minus healthy forecast; history is the healthy four-frame residual mean repeated over feature times. Apply corrected=readings-history exactly once with unit gain for normal calibration and test. Do not fit or apply an additional history regression. Signatures have zero history.",
                "source_files_sha256": manifest["source_hashes"],
                "adaptations": [
                    "full single-point feature interface including passive frame7",
                    "matched calibration perrho with persistent episode sensor factor",
                    "normal known-operation regimes",
                ],
                "uses_test_fault_labels_or_results": False,
            }
            write_json(path, document)
            noise_file = output / "training" / f"{group}_noise_observation_checks.npz"
            np.savez_compressed(
                noise_file,
                allow_pickle=True,
                **{
                    f"rho_{str(rho).replace('.', '_')}": np.asarray(normal_noise[str(rho)])
                    for rho in RHO_LEVELS
                },
            )
            index.append(
                {
                    "group": group,
                    "path": str(path.relative_to(output)),
                    "sha256": file_hash(path),
                    "signature_count": len(signatures),
                    "normal_count_per_rho": normal_count,
                    "noise_observation_checks": str(noise_file.relative_to(output)),
                }
            )
            print(
                json.dumps(
                    {
                        "event": "training_written",
                        "group": group,
                        "signatures": len(signatures),
                        "normal_per_rho": normal_count,
                        "features": len(choices),
                        "query_actions": sum(candidate),
                    }
                ),
                flush=True,
            )
    write_json(
        output / "training_manifest.json",
        {
            "created_at_utc": utc_now(),
            "design_manifest_sha256": file_hash(manifest_path),
            "data_script_sha256": file_hash(Path(__file__)),
            "groups": index,
            "test_generation_performed": False,
            "worlds": WORLDS,
            "persistent_temperature_factor_includes_history": True,
            "forecast_error_law_fixed_all_worlds": {
                "room_load_factor": [0.78, 1.23],
                "outdoor_sd_k": 1.1,
            },
            "normal_known_steps": {
                "at_seconds": 2400,
                "fan_factor": 0.7,
                "heat_load_increment_w_per_served_room": 150.0,
            },
        },
    )
    return index


def generate_test(
    manifest_path: Path,
    output: Path,
    protocol_path: Path,
    test_seed: int = TEST_SEED,
    per_mechanism: int = PER_MECHANISM,
) -> list[Record]:
    check_protocol(protocol_path)
    if per_mechanism != PER_MECHANISM:
        raise ValueError("The report cohort uses four whole episodes per mechanism and air unit.")
    _, loaded = load_designs(manifest_path)
    output = Path(output)
    case_count = fault_count = 0
    group_index = []
    for entry, model in loaded:
        for handler, handler_name in enumerate(model.handlers):
            group = group_name(entry["name"], handler)
            observations: list[Record] = []
            truths: list[Record] = []
            arrays: dict[str, list[object]] = {
                key: []
                for key in (
                    "physical_300s",
                    "clean_physical_300s",
                    "reports_300s",
                    "nominal_reports_300s",
                    "physical_60s",
                    "clean_physical_60s",
                    "forecast_reports_300s",
                    "observed_by_world_300s",
                    "available_by_world_300s",
                )
            }
            for kind in kinds():
                for repeat in range(per_mechanism):
                    seeds = seed_set(test_seed, "test", entry["name"], handler, kind, repeat)
                    parameters = draw_parameters(
                        model, handler, kind, np.random.default_rng(seeds["physical"])
                    )
                    regime = NORMAL_REGIMES[repeat] if kind == physics.NORMAL else "steady"
                    plan = operating_plan(model, handler, regime)
                    physical, seen, clean, nominal = physical_paths(model, parameters, plan)
                    fine, fine_clean, maximum = fine_paths(model, parameters, plan, physical, clean)
                    components = observation_components(model, parameters, plan, seeds)
                    opaque = hashlib.sha256(
                        f"{test_seed}|{group}|{kind}|{repeat}".encode()
                    ).hexdigest()[:20]
                    case_id = f"mx2-{opaque}"
                    source = source_class(kind, int((model.room_handler == handler).sum()))
                    rooms = impact_rows(model, physical, clean)
                    impact = []
                    for right_offset in range(60, 601, 60):
                        fine_index = (ALERT_SECOND + right_offset) // 60 - 1
                        actual_rooms = physics.physical_impact(
                            model, (fine - fine_clean)[fine_index : fine_index + 1]
                        )[0]
                        impact.append(
                            {
                                "start_offset_seconds": right_offset - 60,
                                "duration_seconds": 60,
                                "sample_offset_seconds": right_offset,
                                "rooms": sorted(actual_rooms),
                            }
                        )
                    if kind == physics.NORMAL:
                        assert all(not part["rooms"] for part in impact) and not any(rooms)
                    world_observation_checks = {}
                    world_observed, world_available = [], []
                    for world, settings in WORLDS.items():
                        row, diag = observed_row(model, seen, components, **settings)
                        observations.append(
                            {
                                "case_id": case_id,
                                "world": world,
                                "values": row["readings"],
                                "history": row["history"],
                                "context": {
                                    "commands": plan["commands"],
                                    "commands_known_before_query": True,
                                },
                                "group": group,
                            }
                        )
                        world_observation_checks[world] = {
                            "rho": settings["rho"],
                            "persistent_loss": diag["persistent_loss"],
                            "persistent_point": diag["persistent_point"],
                            "missing_features": sum(v is None for v in row["readings"]),
                        }
                        world_observed.append(diag["observed"])
                        world_available.append(diag["available"])
                    arrays["physical_300s"].append(physical)
                    arrays["clean_physical_300s"].append(clean)
                    arrays["reports_300s"].append(seen)
                    arrays["nominal_reports_300s"].append(nominal)
                    arrays["physical_60s"].append(fine)
                    arrays["clean_physical_60s"].append(fine_clean)
                    arrays["forecast_reports_300s"].append(components["expected"])
                    arrays["observed_by_world_300s"].append(world_observed)
                    arrays["available_by_world_300s"].append(world_available)
                    truths.append(
                        {
                            "case_id": case_id,
                            "group": group,
                            "design": entry["name"],
                            "design_role": entry["role"],
                            "handler": handler_name,
                            "handler_index": handler,
                            "mechanism": kind,
                            "source": source,
                            "is_fault": kind != physics.NORMAL,
                            "normal_regime": regime if kind == physics.NORMAL else None,
                            "parameters": parameters,
                            "seeds": {name: str(value) for name, value in seeds.items()},
                            "operating_plan": plan,
                            "forecast_parameters": components["forecast_parameters"],
                            "rooms_by_step": rooms,
                            "impact_60s": impact,
                            "onset_seconds": parameters["start_frame"] * STEP
                            if kind != physics.NORMAL
                            else None,
                            "end_seconds": parameters["end_frame"] * STEP
                            if kind != physics.NORMAL
                            else None,
                            "common_query_start_seconds": ALERT_SECOND,
                            "fault_applied_to_query_start_sample": (
                                parameters["start_frame"] <= 8 < parameters["end_frame"]
                            )
                            if kind != physics.NORMAL
                            else None,
                            "fault_control_active_after_query_start": (
                                parameters["start_frame"] * STEP
                                <= ALERT_SECOND
                                < parameters["end_frame"] * STEP
                            )
                            if kind != physics.NORMAL
                            else None,
                            "noiseless_no_source_signal_in_passive_query_window": bool(
                                np.max(np.abs((seen - nominal)[7:11])) <= 1e-12
                            ),
                            "sensor_bias_unobservable_in_query_window": bool(
                                kind == physics.SENSOR
                                and np.max(np.abs((seen - nominal)[8:11])) <= 1e-12
                            ),
                            "sensor_bias_unobservable_in_passive_and_query_window": bool(
                                kind == physics.SENSOR
                                and np.max(np.abs((seen - nominal)[7:11])) <= 1e-12
                            ),
                            "fine_coarse_max_absolute_difference": maximum,
                            "physical_npz": f"physical/{group}.npz",
                            "physical_record_index": len(truths),
                            "world_observation_checks": world_observation_checks,
                            "excluded": False,
                        }
                    )
                    case_count += 1
                    fault_count += kind != physics.NORMAL
            assert len(truths) == 24 and len(observations) == 96
            write_json(output / "cases" / f"{group}.json", observations)
            write_json(output / "truth" / f"{group}.json", truths)
            physical_path = output / "physical" / f"{group}.npz"
            physical_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                physical_path,
                allow_pickle=True,
                **{name: np.asarray(value) for name, value in arrays.items()},
                world_names=np.asarray(list(WORLDS)),
                point_names=np.asarray(model.names),
                room_names=np.asarray(model.rooms),
                times_300s=np.arange(1, 25) * 300,
                times_60s=np.arange(1, 121) * 60,
            )
            group_index.append(
                {
                    "group": group,
                    "cases": f"cases/{group}.json",
                    "truth": f"truth/{group}.json",
                    "physical": f"physical/{group}.npz",
                    "independent_episodes": len(truths),
                    "repeated_world_rows": len(observations),
                    "cases_sha256": file_hash(output / "cases" / f"{group}.json"),
                    "truth_sha256": file_hash(output / "truth" / f"{group}.json"),
                    "physical_sha256": file_hash(physical_path),
                }
            )
            print(
                json.dumps(
                    {
                        "event": "test_group_written",
                        "group": group,
                        "episodes": len(truths),
                        "world_rows": len(observations),
                    }
                ),
                flush=True,
            )
    assert case_count == 216 and fault_count == 180
    write_json(
        output / "test_manifest.json",
        {
            "generated_at_utc": utc_now(),
            "protocol_sha256": file_hash(protocol_path),
            "design_manifest_sha256": file_hash(manifest_path),
            "data_script_sha256": file_hash(Path(__file__)),
            "independent_physical_episodes": case_count,
            "fault_episodes": fault_count,
            "normal_episodes": case_count - fault_count,
            "worlds": WORLDS,
            "groups": group_index,
            "test_seed": test_seed,
            "same_physical_episode_reused_across_worlds_and_budgets": True,
            "normal_regimes": list(NORMAL_REGIMES),
            "passive_frame": {
                "absolute_seconds": 2400,
                "offset_seconds": -300,
                "all_physical_points": True,
                "free": True,
            },
            "causality": "Only passive frame is supplied initially; later observations must be released by availability time. Labels/parameters/full physical arrays reside separately from policy case rows.",
            "room_minutes": "Right-endpoint60s quadrature on ten intervals over [2700,3300); original solver at60s checked against unchanged300s endpoints. Numeric approximation, not exact crossing integral.",
            "normal_plan_semantics": "Known fan/load changes at2400 are applied to both actual healthy and forecast dynamics; normal actual equals its clean planned-operation reference, hence no fault impact rooms.",
            "limitations": [
                "shared RC equation family",
                "synthetic faults and supplied Digital Twins",
                "matched healthy covariance perrho",
                "persistent dropout is an observation-model stress not learned from field data",
                "no HCMC layout/service cases",
                "no detector intersection filtering",
            ],
        },
    )
    return group_index


def generate_inputs(designs_path: Path, output: Path, protocol_path: Path) -> None:
    """Write separate training, observations and scoring answers for the fixed study."""
    protocol = check_protocol(protocol_path)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose a new or empty output directory.")
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = copy_designs(designs_path, output, protocol)
    generate_training(manifest_path, output)
    generate_test(manifest_path, output, protocol_path)
