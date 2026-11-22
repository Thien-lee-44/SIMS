"""Programmatic DEV30 B4 hooks over the original native owners.

This is scheduling/composition, not campaign authorization. The operator must
review B1/B2/B3 failures before admitting B4, and install actual case-bound source
owners for the new B4 incident. In particular the legacy two-case SOP1 installer
cannot establish DEV30 SOP2 readiness. No provider/profile or routing gate is
relaxed here. Separate private operational checkpoints schedule these hooks without
changing the accepted native archive records.
"""

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from pydantic import TypeAdapter

from incident_platform.agents.router import RoutingDeriver
from incident_platform.contracts.fields import StableId
from incident_platform.experiments.adaptive_bridge import B4OwnedWorkflowBridge
from incident_platform.experiments.b4_comparability import inspect_b3_b4_comparability
from incident_platform.experiments.b4_native_archive import (
    B4ArchiveManifestV7,
    verify_b4_native_archive,
    write_b4_native_archive,
)
from incident_platform.experiments.b4_native_records import (
    B4NativeConfigV7,
    freeze_b4_native_config,
)
from incident_platform.experiments.b4_native_runner import (
    B4NativeAttempt,
    inspect_unresolved_b4_native_attempt,
    recover_b4_native_attempt,
)
from incident_platform.experiments.b4_native_scenario import run_b4_native_scenario
from incident_platform.experiments.b4_workflow_installation import b4_bridge_factory
from incident_platform.experiments.benchmark_archive import SourceLoader, inspect_benchmark
from incident_platform.experiments.benchmark_artifacts import check_attempt_join
from incident_platform.experiments.benchmark_config import ExperimentConfigV6
from incident_platform.experiments.benchmark_plan import FrozenBenchmarkPlan
from incident_platform.experiments.benchmark_runner import BenchmarkEnvironment, benchmark_source
from incident_platform.experiments.dev30_catalog import Dev30Case, load_dev30_catalog
from incident_platform.experiments.dev30_source_binding import Dev30SourceBinding, bind_dev30_sources
from incident_platform.experiments.identities import hash_event_sequence
from incident_platform.experiments.role_replay import typed_bytes
from incident_platform.persistence.adaptive_workflow import OwnedAdaptiveWorkflowProfile

DtCondition = Literal["on", "off"]
_stable_id = TypeAdapter(StableId)


@dataclass(frozen=True)
class Dev30B4Cell:
    condition: DtCondition
    case: Dev30Case
    config: B4NativeConfigV7

    def __post_init__(self) -> None:
        if self.condition not in ("on", "off"):
            raise ValueError("unknown DEV30 DT condition")
        checked = B4NativeConfigV7.model_validate(self.config)
        reference = checked.reference_b3
        scenario = self.case.scenario
        for name in ("scenario_id", "scenario_version", "scenario_instance_id", "evidence_variant"):
            if getattr(reference.scenario, name) != getattr(scenario, name):
                raise ValueError("B4 reference differs from selected DEV30 case")
        if reference.scenario.event_sequence_identity != hash_event_sequence(scenario):
            raise ValueError("B4 reference differs from original DEV30 events")
        selected_dt = bool(reference.common_factors.resources.source_profile.digital_twin)
        if selected_dt != (self.condition == "on"):
            raise ValueError("B4 reference differs from selected DT condition")
        if checked.workflow_profile.sources.dt_owner != (
            "installed" if self.condition == "on" else "absent"
        ):
            raise ValueError("B4 source owner binding differs from selected DT condition")
        if inspect_b3_b4_comparability(reference, checked).status != "resources_comparable":
            raise ValueError("B4 resources differ from original B3 reference")


@dataclass(frozen=True)
class Dev30B4Batch:
    condition: DtCondition
    batch_id: str
    repetitions: tuple[int, ...]
    cells: tuple[Dev30B4Cell, ...]


def freeze_dev30_b4_batch(
    repository_root: Path,
    *,
    condition: DtCondition,
    batch_id: str,
    repetitions: tuple[int, ...],
    references: tuple[ExperimentConfigV6, ...],
    workflow_profile_for: Callable[[ExperimentConfigV6], OwnedAdaptiveWorkflowProfile],
    config_id_for: Callable[[ExperimentConfigV6], str],
) -> Dev30B4Batch:
    """Freeze all 30 cases per repetition from one actual B3 condition batch.

    Caller-provided profiles remain subject to native role/resource parity. This
    never derives routing facts, source permissions or model settings attestations.
    """
    _stable_id.validate_python(batch_id)
    if (not repetitions or any(type(value) is not int or value < 1 for value in repetitions)
            or len(set(repetitions)) != len(repetitions)):
        raise ValueError("DEV30 requires distinct positive repetitions")
    cases = load_dev30_catalog(repository_root)
    expected = {(case.case_id, repetition) for case in cases for repetition in repetitions}
    indexed: dict[tuple[str, int], ExperimentConfigV6] = {}
    for value in references:
        reference = ExperimentConfigV6.model_validate(value)
        key = (reference.scenario.scenario_instance_id, reference.repetition_index)
        if reference.configuration != "B3" or reference.batch_id != batch_id:
            raise ValueError("DEV30 B4 requires B3 references from the same condition batch")
        if key in indexed:
            raise ValueError("duplicate DEV30 B3 case/repetition reference")
        indexed[key] = reference
    if set(indexed) != expected:
        raise ValueError("DEV30 B4 requires all 30 original cases in every repetition")
    if len({reference.suite_id for reference in indexed.values()}) != 1:
        raise ValueError("DEV30 B4 references must belong to one suite")
    if len({reference.config_id for reference in indexed.values()}) != len(indexed):
        raise ValueError("DEV30 B3 configuration identities must be distinct")
    cells = tuple(
        Dev30B4Cell(condition, case, freeze_b4_native_config(
            config_id=config_id_for(reference), reference_b3=reference,
            workflow_profile=workflow_profile_for(reference),
        ))
        for repetition in repetitions
        for case in cases
        for reference in (indexed[(case.case_id, repetition)],)
    )
    if len({cell.config.config_id for cell in cells}) != len(cells):
        raise ValueError("DEV30 B4 configuration identities must be distinct")
    return Dev30B4Batch(condition, batch_id, repetitions, cells)


@dataclass(frozen=True)
class Dev30B4AttemptIds:
    """Explicit original owner IDs; a retry is a separate retained attempt."""

    run_id: str
    incident_id: str
    trace_id: str
    ingestion_trace_id: str
    workflow_id: str
    reference_b3_incident_id: str
    retry_of_run_id: str | None = None

    def __post_init__(self) -> None:
        for value in (self.run_id, self.incident_id, self.trace_id, self.ingestion_trace_id,
                      self.workflow_id, self.reference_b3_incident_id):
            _stable_id.validate_python(value)
        if self.retry_of_run_id is not None:
            _stable_id.validate_python(self.retry_of_run_id)
            if self.retry_of_run_id == self.run_id:
                raise ValueError("B4 retry requires its own run identity")
        if self.incident_id == self.reference_b3_incident_id:
            raise ValueError("B4 must not reuse the B3 incident State")
        if self.trace_id == self.ingestion_trace_id:
            raise ValueError("B4 ingestion and parent traces must differ")


async def bind_dev30_b4_attempt_ids(
    cell: Dev30B4Cell, *, b3_directory: Path, expected_b3_plan: FrozenBenchmarkPlan,
    source: SourceLoader, b3_run_id: str, run_id: str, incident_id: str, trace_id: str,
    ingestion_trace_id: str, workflow_id: str, retry_of_run_id: str | None = None,
) -> Dev30B4AttemptIds:
    """Derive the B3 incident from independently reverified original observations.

    A caller-supplied incident string or imported run alone cannot bind a pair.
    The explicit selected run must be the latest retained original B3 attempt;
    an outstanding retry or uncertain State cannot be hidden by choosing an older
    success. Known failed B3 attempts remain valid evidence, not quality-filtered.
    This identity helper neither approves B4 routing nor installs source authority.
    """
    Dev30B4Cell(cell.condition, cell.case, cell.config)
    expected = cell.config.reference_b3
    original = next((config for config in expected_b3_plan.configs
                     if config.config_id == expected.config_id), None)
    if original is None or typed_bytes(original) != typed_bytes(expected):
        raise ValueError("B4 reference differs from independently selected B3 plan")
    inspected = await inspect_benchmark(
        b3_directory, expected_plan=expected_b3_plan, source=source,
    )
    pending = inspected.manifest.in_flight
    if pending is not None and pending.reservation.config_id == expected.config_id:
        raise ValueError("B4 reference B3 attempt still has an outstanding reservation")
    attempts = tuple(attempt for attempt in inspected.attempts
                     if attempt.record.config_id == expected.config_id)
    if not attempts or attempts[-1].record.run_id != b3_run_id:
        raise ValueError("B4 reference must select the latest original retained B3 attempt")
    selected = attempts[-1]
    check_attempt_join(selected, expected)
    if selected.record.configuration != "B3" or selected.planned_scenario != cell.case.scenario:
        raise ValueError("B4 reference differs from the original B3 scenario or arm")
    if selected.record.state_commit_status == "unresolved":
        raise ValueError("B4 reference B3 State outcome remains unresolved")
    return Dev30B4AttemptIds(
        run_id, incident_id, trace_id, ingestion_trace_id, workflow_id,
        reference_b3_incident_id=selected.record.incident_id,
        retry_of_run_id=retry_of_run_id,
    )


async def execute_dev30_b4_cell(
    cell: Dev30B4Cell,
    installed: BenchmarkEnvironment,
    *,
    ids: Dev30B4AttemptIds,
    sources: Dev30SourceBinding,
    deriver: RoutingDeriver,
) -> B4NativeAttempt:
    """Compose a source-compatible installation after the operator approval gate.

    The current SOP2 compatibility guard rejects before any ingestion or provider
    access. A future reviewed source owner must bind ids.incident_id to this exact
    case; a frozen selector alone cannot establish that installation. Native
    State/receipt/transport admission remains authoritative and unchanged.
    """
    Dev30B4Cell(cell.condition, cell.case, cell.config)
    if (sources.case_id, sources.scenario_id, sources.scenario_version, sources.dt_mode) != (
        cell.case.case_id, cell.case.scenario_id, cell.case.scenario_version, cell.condition,
    ):
        raise ValueError("B4 source binding differs from original DEV30 case or DT condition")
    if sources != bind_dev30_sources(sources.root, cell.case.case_id, cell.condition):
        raise ValueError("B4 source binding differs from independently installed DEV30 originals")
    sources.require_native_source_compatibility()
    if benchmark_source(cell.config.reference_b3, installed.common) != cell.case.scenario:
        raise ValueError("B4 installed scenario differs from original DEV30 case")
    factory = b4_bridge_factory(cell.config, installed, deriver=deriver)
    return await run_b4_native_scenario(
        cell.config, installed.common, factory,
        run_id=ids.run_id, incident_id=ids.incident_id, trace_id=ids.trace_id,
        ingestion_trace_id=ids.ingestion_trace_id, workflow_id=ids.workflow_id,
        retry_of_run_id=ids.retry_of_run_id,
    )


async def recover_dev30_b4_cell(
    cell: Dev30B4Cell, bridge: B4OwnedWorkflowBridge, *, original: B4NativeAttempt,
) -> B4NativeAttempt:
    """Reconcile an existing owner without ingestion replay or model redispatch.

    Ingestion-only outcomes have no workflow to recover here. Uncertain workflows
    use the original inspect-only path. Original scenario/ingestion/parent traces
    are retained; this helper does not synthesize missing trace events or a batch
    checkpoint. Publication still checks every supplied original artifact.
    """
    Dev30B4Cell(cell.condition, cell.case, cell.config)
    record = original.record
    if record.config_id != cell.config.config_id or record.config_hash != cell.config.config_hash:
        raise ValueError("B4 recovery differs from original configuration")
    if original.planned_scenario != cell.case.scenario:
        raise ValueError("B4 recovery requires the original scenario artifact")
    if record.workflow_id is None:
        raise ValueError("B4 ingestion-only outcome requires original ingestion reconciliation")
    recover = (inspect_unresolved_b4_native_attempt if record.workflow_disposition == "unresolved"
               else recover_b4_native_attempt)
    recovered = await recover(
        cell.config, bridge, workflow_id=record.workflow_id, retry_of_run_id=record.retry_of_run_id,
    )
    if (recovered.record.run_id, recovered.record.incident_id, recovered.record.trace_id) != (
        record.run_id, record.incident_id, record.trace_id,
    ):
        raise ValueError("B4 recovery differs from original run identities")
    return replace(recovered, ingestion_trace=original.ingestion_trace,
                   parent_trace=original.parent_trace, planned_scenario=original.planned_scenario)


def publish_dev30_b4_cell(
    directory: Path, cell: Dev30B4Cell, *, planned_run_ids: tuple[str, ...],
    attempts: tuple[B4NativeAttempt, ...],
) -> B4ArchiveManifestV7:
    """Publish original config7 artifacts, preserving missing/unexecuted runs."""
    Dev30B4Cell(cell.condition, cell.case, cell.config)
    if any(attempt.planned_scenario != cell.case.scenario for attempt in attempts):
        raise ValueError("B4 publication requires original DEV30 scenario artifacts")
    manifest = write_b4_native_archive(
        directory, cell.config, planned_run_ids=planned_run_ids, attempts=attempts,
    )
    if verify_b4_native_archive(directory) != manifest:
        raise ValueError("B4 published archive differs from original manifest")
    return manifest
