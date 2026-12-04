"""Check a building design and prepare a simulation."""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

import httpx
from pydantic import JsonValue

from incident_platform.buildings.design.modelica import DEFAULT_STEP_SECONDS, generate_model
from incident_platform.buildings.design.spec import (
    BuildingSpec,
    building_spec_hash,
    load_building_spec,
)
from incident_platform.buildings.design.static_map import build_static_artifacts
from incident_platform.buildings.simulation.boptest import (
    SimulationOutcomeUnknown,
    loopback_url,
    open_test,
)
from incident_platform.buildings.simulation.boptest_check import check_boptest
from incident_platform.buildings.simulation.operating_conditions import (
    OperatingDay,
    prepare_schedules,
)
from incident_platform.buildings.simulation.recording import (
    ProvisionedCase,
    RunSchedule,
    check_build,
    record_run,
    schedule_inputs,
)
from incident_platform.buildings.simulation.signal_map import SIGNAL_MAP_FILE, SignalMap
from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.environment import (
    load_environment_file,
    read_environment,
    read_process_secret,
)
from incident_platform.common.files import write_new_file
from incident_platform.common.json_bytes import write_model_json, write_stable_json
from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.contracts.strict_json import strict_json_loads

if TYPE_CHECKING:
    from incident_platform.buildings.analysis.building_analysis import BuildingAnalysisInstallation


def _load_analysis_setup(module_name: str, database_url: str) -> BuildingAnalysisInstallation:
    from incident_platform.buildings.analysis.building_analysis import BuildingAnalysisInstallation

    if not all(part.isidentifier() for part in module_name.split(".")):
        raise ValueError("Give the Python module name for the analysis setup.")
    try:
        setup = import_module(module_name)
    except ImportError as error:
        raise ValueError("The analysis setup module could not be loaded.") from error
    build = getattr(setup, "build_analysis_installation", None)
    if not callable(build):
        raise TypeError("Add build_analysis_installation(database_url) to the setup module.")
    installation = build(database_url=database_url)
    if not isinstance(installation, BuildingAnalysisInstallation) or not installation.runners:
        raise ValueError("The analysis setup must register at least one workflow.")
    return installation


def _write_files(directory: Path, files: dict[str, bytes]) -> None:
    directory.mkdir(parents=True)
    for name, data in files.items():
        path = directory / name
        path.parent.mkdir(exist_ok=True)
        write_new_file(path, data)


def _record(
    address: str, signals: Path, build: Path, provision_file: Path, schedule_file: Path, output: Path
) -> None:
    signal_data = signals.read_bytes()
    signal_map = SignalMap.model_validate(strict_json_loads(signal_data))
    case = ProvisionedCase.model_validate(strict_json_loads(provision_file.read_bytes()))
    schedule = RunSchedule.model_validate(strict_json_loads(schedule_file.read_bytes()))
    check_build(build, signal_data, signal_map, case)
    controls = schedule_inputs(schedule, signal_map)
    url = loopback_url(address)
    output.mkdir(mode=0o700, parents=True)
    simulator_files = output / "simulator"
    simulator_files.mkdir(mode=0o700)
    write_new_file(simulator_files / SIGNAL_MAP_FILE, signal_data)
    write_new_file(simulator_files / "schedule.json", write_model_json(schedule))
    received: list[dict[str, JsonValue]] = []
    try:
        with (
            httpx.Client(base_url=url, timeout=45, trust_env=False) as client,
            open_test(client, case.testcase) as simulation,
        ):
            result = record_run(
                simulation, signal_map, schedule, controls=controls, case=case,
                signal_checksum=hash_bytes(signal_data), run_id=uuid4().hex, received=received,
            )
    except (httpx.HTTPError, ValueError, TypeError) as issue:
        outcome = "step_unconfirmed" if isinstance(issue, SimulationOutcomeUnknown) else "failed"
        try:
            write_new_file(simulator_files / "replies.json", write_stable_json(received))
            write_new_file(simulator_files / "result.json", write_stable_json({"outcome": outcome}))
        except OSError:
            issue.add_note("The simulator replies could not be written.")
        raise
    write_new_file(simulator_files / "replies.json", write_stable_json(received))
    write_new_file(output / "readings.json", write_model_json(result))


async def _read_context(database_url: str, incident_id: str, evidence_id: str) -> bytes:
    from incident_platform.buildings.reports.incident_context import ReportBuildingContext
    from incident_platform.persistence import PostgresStore
    from incident_platform.persistence.building_observations import BuildingObservationStore

    store = PostgresStore.from_url(database_url)
    try:
        document = await BuildingObservationStore(store.engine).read_context(incident_id, evidence_id)
        if document is None:
            raise ValueError("This report has no saved building context.")
        return write_model_json(ReportBuildingContext.model_validate(document))
    finally:
        await store.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("schema", help="Print the JSON Schema.")
    validate = commands.add_parser("check", help="Read the design and print its content hash.")
    validate.add_argument("design", type=Path)
    generate = commands.add_parser("generate", help="Write Modelica and inputs for the building.")
    generate.add_argument("design", type=Path)
    generate.add_argument("output", type=Path)
    generate.add_argument("--step-seconds", type=int, default=DEFAULT_STEP_SECONDS)
    generate.add_argument("--use-operating-inputs", action="store_true", help="Allow weather and room heat to change.")
    prepare = commands.add_parser("prepare-runs", help="Write matched normal and fault schedules.")
    prepare.add_argument("signal_map", type=Path)
    prepare.add_argument("day", type=Path)
    prepare.add_argument("output", type=Path)
    prepare.add_argument("--step-seconds", type=int, default=DEFAULT_STEP_SECONDS)
    prepare.add_argument("--duration-seconds", type=int, required=True)
    map_files = commands.add_parser("generate-map", help="Write the map, scene and relationships.")
    map_files.add_argument("design", type=Path)
    map_files.add_argument("output", type=Path)
    map_files.add_argument("--data-as-of", required=True, help="Time for the map source.")
    runtime_check = commands.add_parser("check-runtime", help="Check the simulator.")
    runtime_check.add_argument("address")
    runtime_check.add_argument("testcase")
    runtime_check.add_argument("signal_map", type=Path)
    record = commands.add_parser("record", help="Save sensor readings from a simulation.")
    record.add_argument("address")
    record.add_argument("signal_map", type=Path)
    record.add_argument("build", type=Path)
    record.add_argument("provision_file", type=Path)
    record.add_argument("schedule", type=Path)
    record.add_argument("output", type=Path)
    view = commands.add_parser("serve-simulation", help="Open the operator viewer.")
    view.add_argument("address")
    view.add_argument("design", type=Path)
    view.add_argument("scene", type=Path)
    view.add_argument("signal_map", type=Path)
    view.add_argument("build", type=Path)
    view.add_argument("provision_file", type=Path)
    view.add_argument("web", type=Path)
    view.add_argument("--port", type=int, default=4174)
    view.add_argument("--practice-database-env", help="Name of the environment variable for the exercise database URL.")
    view.add_argument("--collect-every", type=int, metavar="SECONDS", help="Seconds to wait between simulation steps.")
    view.add_argument("--observation-map", type=Path, help="Folder with the generated map and relationships.")
    view.add_argument("--add-building-context", action="store_true", help="Save matching readings with exercise reports.")
    demo = commands.add_parser("serve-demo", help="Open the building demo and select a scenario.")
    demo.add_argument("catalog", type=Path)
    demo.add_argument("work", type=Path)
    demo.add_argument("web", type=Path)
    demo.add_argument("--address", required=True, help="HTTP address of an existing BOPTEST service.")
    demo.add_argument("--database-env", required=True, help="Environment name for the exercise database URL.")
    demo.add_argument("--collect-every", type=int, required=True, metavar="SECONDS")
    demo.add_argument("--port", type=int, default=4174)
    demo.add_argument("--env-file", type=Path, help="Read settings from this dotenv file; process settings take priority.")
    demo.add_argument("--analysis-setup", metavar="MODULE", help="Load the approved Python setup for analysis.")
    context = commands.add_parser("read-practice-context", help="Read building context saved with an exercise report.")
    context.add_argument("incident_id")
    context.add_argument("evidence_id")
    context.add_argument("--practice-database-env", required=True, help="Name of the environment variable for the exercise database URL.")
    export = commands.add_parser("export-scenario", help="Write scenario reports from saved readings.")
    export.add_argument("readings", type=Path)
    export.add_argument("policy", type=Path)
    export.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "schema":
            sys.stdout.buffer.write(write_stable_json(BuildingSpec.model_json_schema()) + b"\n")
            return 0
        if args.command == "check-runtime":
            signal_map = SignalMap.model_validate(strict_json_loads(args.signal_map.read_bytes()))
            with httpx.Client(
                base_url=loopback_url(args.address), timeout=45, trust_env=False,
            ) as client:
                report = check_boptest(client, args.testcase, signal_map)
            sys.stdout.buffer.write(write_stable_json(report) + b"\n")
            return 0
        if args.command == "prepare-runs":
            signals = SignalMap.model_validate(strict_json_loads(args.signal_map.read_bytes()))
            day = OperatingDay.model_validate(strict_json_loads(args.day.read_bytes()))
            schedules = prepare_schedules(day, signals, args.step_seconds, args.duration_seconds)
            _write_files(args.output, {f"{name}.json": write_model_json(schedule) for name, schedule in schedules.items()})
            return 0
        if args.command == "record":
            _record(
                args.address, args.signal_map, args.build, args.provision_file, args.schedule, args.output
            )
            return 0
        if args.command == "serve-demo":
            from incident_platform.buildings.simulation.demo_view import serve_demo
            env_file = args.env_file or Path(".env")
            if args.env_file is not None or env_file.is_file():
                for name, value in load_environment_file(env_file).items():
                    os.environ.setdefault(name, value)
            database_url = read_process_secret(args.database_env).get_secret_value()
            enabled = read_environment("BUILDING_ANALYSIS_ENABLED", "false")
            if enabled not in ("true", "false", ""):
                raise ValueError("Set BUILDING_ANALYSIS_ENABLED to true or false.")
            installation = None
            if args.analysis_setup is not None:
                installation = _load_analysis_setup(args.analysis_setup, database_url)
            elif enabled == "true":
                from incident_platform.buildings.analysis.environment_setup import (
                    build_analysis_installation,
                )
                installation = build_analysis_installation(database_url=database_url)
            serve_demo(
                catalog_file=args.catalog, work=args.work, address=args.address,
                database_url=database_url, web=args.web, port=args.port,
                collect_every_seconds=args.collect_every, installation=installation,
                benchmark_config=Path(value) if (value := read_environment("BUILDING_BENCHMARK_CONFIG", "")) else None,
                bind_address=read_environment("SIMS_BIND_ADDRESS", "127.0.0.1"),
                operator_client=read_environment("SIMS_OPERATOR_CLIENT_ADDRESS", "") or None,
                simulator_host=read_environment("SIMS_SIMULATOR_HOST", "") or None,
                operator_key_file=Path(value) if (value := read_environment("SIMS_OPERATOR_KEY_FILE", "")) else None,
            )
            return 0
        if args.command == "serve-simulation":
            from incident_platform.buildings.simulation.simulation_view import (
                ObservationSettings,
                serve_simulation,
            )

            observations = None
            if args.collect_every is not None or args.observation_map is not None or args.add_building_context:
                if args.observation_map is None or args.collect_every is None:
                    parser.error("Set --collect-every and --observation-map to collect readings.")
                observations = ObservationSettings(args.observation_map, args.collect_every, args.add_building_context)

            serve_simulation(
                address=args.address, design_file=args.design, scene_file=args.scene,
                signal_file=args.signal_map, build=args.build, provision_file=args.provision_file,
                web=args.web, port=args.port,
                practice_database=(
                    read_process_secret(args.practice_database_env).get_secret_value()
                    if args.practice_database_env else None
                ),
                observations=observations,
            )
            return 0
        if args.command == "read-practice-context":
            sys.stdout.buffer.write(asyncio.run(_read_context(
                read_process_secret(args.practice_database_env).get_secret_value(),
                args.incident_id, args.evidence_id,
            )) + b"\n")
            return 0
        if args.command == "export-scenario":
            from incident_platform.buildings.simulation.scenario_export import (
                ScenarioExportPolicy,
                export_scenario,
            )

            try:
                policy = ScenarioExportPolicy.model_validate(
                    strict_json_loads(args.policy.read_bytes())
                )
            except (ArtifactRejectedError, ValueError) as error:
                raise ValueError(
                    "The report selection needs a readings checksum and valid reports."
                ) from error
            write_new_file(args.output, export_scenario(args.readings.read_bytes(), policy))
            return 0
        spec = load_building_spec(args.design.read_bytes())
        if args.command == "check":
            print(building_spec_hash(spec))
        elif args.command == "generate-map":
            _write_files(args.output, build_static_artifacts(spec, data_as_of=args.data_as_of))
        else:
            _write_files(args.output, generate_model(
                spec, step_seconds=args.step_seconds, use_operating_inputs=args.use_operating_inputs,
            ))
    except (OSError, TypeError, ValueError, ArtifactRejectedError, httpx.HTTPError) as error:
        parser.exit(2, str(error) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
