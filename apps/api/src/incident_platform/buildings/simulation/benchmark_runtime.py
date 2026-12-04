"""Prepare checked benchmark inputs before the operator starts the timed run."""

import os
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from secrets import randbits

from incident_platform.buildings.analysis.adaptive_observation import Settings
from incident_platform.buildings.analysis.analysis_sources import SourceFile, read_source_file
from incident_platform.buildings.design.components import DesignRecord
from incident_platform.buildings.simulation.demo_catalog import CheckedFile, SelectedDemo
from incident_platform.buildings.simulation.recording import RunSchedule
from incident_platform.buildings.simulation.stochastic_controls import (
    OperatingExperiment,
    StochasticControls,
)
from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_model_json, write_stable_json
from incident_platform.contracts.strict_json import strict_json_loads


def write_benchmark_record(path: Path, data: bytes) -> None:
    if path.parent.stat().st_uid != os.getuid() or path.parent.stat().st_mode & 0o077:
        raise ValueError("Use a private benchmark evidence folder.")
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())



class BenchmarkConfiguration(DesignRecord):
    step_seconds: int
    duration_seconds: int
    experiments: dict[str, OperatingExperiment]


@dataclass(frozen=True)
class PreparedBenchmark:
    choice: SelectedDemo
    evidence_folder: Path
    controls: StochasticControls


class BenchmarkSetup:
    def __init__(self, path: Path) -> None:
        self.root = path.resolve().parent
        self.configuration = BenchmarkConfiguration.model_validate(strict_json_loads(read_source_file(path)))
        value = self.configuration
        if value.step_seconds <= 0 or value.duration_seconds <= 0 or value.duration_seconds % value.step_seconds:
            raise ValueError("Use a positive duration with whole communication steps.")

    def prepare(self, choice: SelectedDemo, run_id: str, work_folder: Path) -> PreparedBenchmark:
        config = self.configuration
        seed = randbits(63)
        experiment = config.experiments.get(choice.scenario.id)
        if experiment is None:
            raise ValueError("The chosen scenario has no checked simulation generator.")
        step = experiment.step_seconds if experiment.step_seconds is not None else config.step_seconds
        duration = experiment.duration_seconds if experiment.duration_seconds is not None else config.duration_seconds
        if step <= 0 or duration <= 0 or duration % step:
            raise ValueError("Use a positive duration with whole communication steps.")
        controls = StochasticControls(choice.signals, experiment, seed=seed, step_seconds=step)
        schedule = RunSchedule(step_seconds=step, duration_seconds=duration)
        folder = work_folder / "benchmark" / run_id
        folder.mkdir(mode=0o700, parents=True)

        def save(name: str, data: bytes) -> SourceFile:
            path = folder / name
            write_benchmark_record(path, data)
            return SourceFile(path=str(path), checksum=hash_bytes(data))

        current_schedule = save("schedule.json", write_model_json(schedule))
        save("settings.json", write_stable_json({
            "run_id": run_id, "building_id": choice.profile.id,
            "design_checksum": choice.profile.design.checksum,
            "model_checksum": choice.provision.fmu_checksum, "signal_map_checksum": choice.signal_checksum,
            "schedule_checksum": current_schedule.checksum, "step_seconds": step,
            "duration_seconds": duration,
        }))
        save("execution-settings.json", write_stable_json({
            "seed": str(seed), "generator": experiment.model_dump(mode="json"),
            "event_rule": "Draw at each simulator tick; no preassigned event times. Realized events are recorded after advance.",
            "criterion": "Adaptive observation: command-conditioned healthy and fault trajectories, correlated likelihood and decision risk; research assumptions, not SOP thresholds.",
            "observation_settings": asdict(Settings(step=step)),
            "input_rule": "Published telemetry and controller context only. No per-case reference, future commands, scenario identity or onset window enters the detector.",
        }))
        selected = replace(choice, schedule=schedule, schedule_file=Path(current_schedule.path),
            scenario=choice.scenario.model_copy(update={"schedule": CheckedFile(
                path=current_schedule.path, checksum=current_schedule.checksum,
            )}))
        return PreparedBenchmark(selected, folder, controls)
