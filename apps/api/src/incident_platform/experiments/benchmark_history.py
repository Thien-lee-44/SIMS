"""Read-only joins to original benchmark owners, not a metric/export authorizer.

The installed checkpoint chain owns the original observations. SQL owners resolve
actual historical receipts; registered source bytes alone confer no authority.
No semantic rerun, current-permission renewal, reservation, or reconciliation write
is performed. Raw B1's ephemeral source ownership is deliberately unsupported.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import NoReturn

from incident_platform.contracts.artifact_references import DtSnapshotRef
from incident_platform.contracts.source_snapshot import source_snapshot
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.digital_twin.context_model import DtContext
from incident_platform.evidence.loader import parse_evidence
from incident_platform.experiments.benchmark_archive import InspectedBenchmark, inspect_benchmark
from incident_platform.experiments.benchmark_artifacts import BenchmarkAttempt
from incident_platform.experiments.benchmark_checkpoint import BenchmarkCheckpointStore
from incident_platform.experiments.benchmark_config import (
    ExperimentConfigV6,
    FixedRoleConfigurationV6,
)
from incident_platform.experiments.benchmark_plan import FrozenBenchmarkPlan
from incident_platform.experiments.benchmark_roles import role_execution_record
from incident_platform.experiments.benchmark_state_history import capture_active_history
from incident_platform.experiments.common_terminal import CommonTerminalStore
from incident_platform.experiments.role_replay import typed_bytes
from incident_platform.experiments.source_tool_model import SourceToolObservation
from incident_platform.experiments.terminal_action import CommonTerminalRequest
from incident_platform.experiments.tool_state import recover_tool_history
from incident_platform.persistence.associations import artifact_identity, registered_source
from incident_platform.persistence.errors import PersistenceError
from incident_platform.persistence.five_role_terminal import (
    NeutralRoleTerminalRequest,
    NeutralRoleTerminalStore,
)
from incident_platform.persistence.neutral_role_producer import OwnedNeutralRoleProducer
from incident_platform.persistence.observations import SourceObservationStore
from incident_platform.persistence.role_tool_records import (
    SourceRefreshObserved,
    SourceToolObserved,
    SourceToolReserved,
)
from incident_platform.persistence.store import PostgresStore
from incident_platform.persistence.transaction import read_transaction
from incident_platform.sop.evaluation_model import SopEvaluation
from incident_platform.sop.evaluation_sources import SopSourceRef
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.snapshot import load_state_snapshot_json
from incident_platform.state.transition import apply_state_delta


class BenchmarkHistoryUnavailable(ValueError):
    """A required original owner is absent; structural imports cannot replace it."""


@dataclass(frozen=True)
class OwnedBenchmarkHistory:
    """This operation's historical consistency result; never reusable authority.

    Pending work is retained exactly, checked only against its original checkpoint
    chain, and is not in ``checked_attempt_ids``. No permission to finish or resume
    it is implied. This result intentionally has no serializer or scoring API.
    """

    inspected: InspectedBenchmark
    checked_attempt_ids: tuple[str, ...]
    pending_run_id: str | None
    offline_assessments: int = 0


def _reject(message: str) -> NoReturn:
    raise PersistenceError("BENCHMARK_HISTORY_MISMATCH", message)


async def _state_history(attempt: BenchmarkAttempt, config: ExperimentConfigV6,
                         store: PostgresStore, guard: Callable[[], None]) -> None:
    recovery, active = attempt.recovery, attempt.active_history
    if active is None or recovery.initial_snapshot_id is None:
        raise BenchmarkHistoryUnavailable("original active State history is unavailable")
    actual = await capture_active_history(store, recovery.initial_snapshot_id, active.target)
    guard()
    if typed_bytes(actual) != typed_bytes(active):
        _reject("retained active State differs from its original owner")
    initial = load_state_snapshot_json(actual.snapshot_json).state
    declarations = config.configuration_specific.initial_state_declarations
    if declarations is None or typed_bytes(initial) != typed_bytes(declarations.build(
        run_id=attempt.record.run_id, incident_id=attempt.record.incident_id
    )):
        _reject("original initial State differs from frozen declarations")
    if len(recovery.state_receipt_ids) != len(actual.deltas):
        _reject("original State receipt inventory is incomplete")
    previous = initial
    for identity, delta in zip(recovery.state_receipt_ids, actual.deltas, strict=True):
        receipt = await store.receipt(identity)
        guard()
        following = apply_state_delta(previous, delta)
        if (receipt is None or receipt.receipt_id != identity or typed_bytes(receipt.delta) != typed_bytes(delta)
            or receipt.before != bind_incident_state(previous) or receipt.after != bind_incident_state(following)):
            _reject("original State receipt differs from the actual delta")
        previous = following
    evidence_keys = [(attempt.record.run_id, parse_evidence(document).evidence_id)
                     for document in recovery.canonical_evidence]
    if len(set(evidence_keys)) != len(evidence_keys) or set(evidence_keys) != {
        (ref.run_id, ref.evidence_id) for ref in previous.evidence_refs
    }:
        _reject("retained canonical evidence inventory differs from original active State")
    for document in recovery.canonical_evidence:
        evidence = parse_evidence(document)
        owned = await store.evidence(attempt.record.run_id, evidence.evidence_id)
        guard()
        if owned is None or typed_bytes(owned.record) != typed_bytes(evidence):
            _reject("original evidence document differs from canonical ownership")
    if config.configuration == "B2":
        # This owner checks actual compound source-command/audit associations,
        # not generic commits that merely resemble source-tool transitions.
        await recover_tool_history(store, snapshot_id=recovery.initial_snapshot_id,
            target=active.target, receipt_ids=recovery.state_receipt_ids)


async def _source_history(attempt: BenchmarkAttempt, sources: SourceObservationStore, store: PostgresStore, guard: Callable[[], None]) -> None:
    receipts = []
    for identity in attempt.recovery.observation_receipt_ids:
        receipt = await sources.receipt(identity)
        guard()
        if receipt is None or receipt.receipt_id != identity or (
            receipt.basis.run_id, receipt.basis.incident_id
        ) != (attempt.record.run_id, attempt.record.incident_id):
            _reject("original source production receipt is absent or foreign")
        _, reference, basis = artifact_identity(receipt.artifact)
        if receipt.reference != reference or receipt.basis != basis:
            _reject("owned production payload differs from its recorded reference/basis")
        receipts.append(receipt)
    # Every retained tool/refresh artifact must resolve to genuine production,
    # including observations that never changed State. No artifact installs an owner.
    observations = []
    for tool in attempt.execution.tools:
        if tool.result_ref is not None:
            key = tool.result_ref.input_id + ":" + tool.result_ref.representation
            observations.append(SourceToolObservation.model_validate(
                strict_json_loads(attempt.inputs[key])))
    observations.extend(update.refresh for update in attempt.execution.tool_updates
                        if update.refresh is not None)
    for observation in observations:
        if not isinstance(observation.artifact, SopEvaluation | DtContext):
            _reject("raw observations cannot substitute for State source ownership")
        raw, reference, basis = artifact_identity(observation.artifact)
        if not any(receipt.basis == basis and receipt.reference == reference
                   and artifact_identity(receipt.artifact)[0] == raw for receipt in receipts):
            _reject("retained source artifact has no exact original production")
    by_id = {receipt.receipt_id: receipt for receipt in receipts}
    if attempt.record.configuration == "B2":
        expected_ids = []
        by_action = {tool.action_id: tool for tool in attempt.execution.tools}
        for update in attempt.execution.tool_updates:
            expected_ids.append(update.original_receipt_id)
            original = by_id.get(update.original_receipt_id)
            selected_tool = by_action.get(update.action_id)
            if original is None or original.basis != update.before or selected_tool is None or selected_tool.result_ref is None:
                _reject("compound source update lacks its original exact tool/receipt")
            retained_tool = SourceToolObservation.model_validate(strict_json_loads(attempt.inputs[
                selected_tool.result_ref.input_id + ":" + selected_tool.result_ref.representation]))
            if not isinstance(retained_tool.artifact, SopEvaluation | DtContext) or artifact_identity(retained_tool.artifact)[0] != artifact_identity(original.artifact)[0]:
                _reject("compound source update substituted its production receipt")
            if update.after is not None:
                proof = await store.resolve_owned_tool_commit(update.command_receipt_id)
                guard()
                if proof.production.receipt_id != original.receipt_id or proof.receipt.before != update.before or proof.receipt.after != update.after:
                    _reject("compound source update differs from actual owned command")
            if update.refresh_receipt_id is not None:
                expected_ids.append(update.refresh_receipt_id)
                refreshed = by_id.get(update.refresh_receipt_id)
                if refreshed is None or update.refresh is None or refreshed.basis != update.after or not isinstance(update.refresh.artifact, SopEvaluation | DtContext) or artifact_identity(refreshed.artifact)[0] != artifact_identity(update.refresh.artifact)[0]:
                    _reject("refresh differs from its distinct original production")
        if tuple(expected_ids) != attempt.recovery.observation_receipt_ids:
            _reject("source receipt inventory differs from original compound operations")
    else:
        expected_ids = []
        reserved = None
        for event in attempt.execution.role_events:
            event_observation = event.observation
            if isinstance(event_observation, SourceToolReserved):
                reserved = event_observation.observation_receipt_id
            elif isinstance(event_observation, SourceToolObserved) and event_observation.result is not None:
                if reserved is None:
                    _reject("original tool observation lacks source reservation")
                expected_ids.append(reserved)
                reserved = None
            elif isinstance(event_observation, SourceRefreshObserved):
                expected_ids.append(event_observation.receipt_id)
        if tuple(expected_ids) != attempt.recovery.observation_receipt_ids:
            _reject("source receipt inventory differs from original role journal")
    # This is a byte join only. It does not recompute approval or renew permissions.
    async with read_transaction(sources.engine) as connection:
        for material in attempt.recovery.source_material:
            document = strict_json_loads(material.selector_json)
            family: str
            if material.family == "sop_definition":
                sop = SopSourceRef.model_validate(document)
                family, identity, version = sop.schema_id, sop.sop_id, sop.sop_data_version
            else:
                snapshot = DtSnapshotRef.model_validate(document)
                family, identity, version = "dt_snapshot", snapshot.dt_snapshot_id, snapshot.dt_snapshot_version
            retained = await registered_source(connection, family, identity, version)
            guard()
            if retained is None or retained.document != material.document.encode():
                _reject("retained source bytes differ from the original registered source")


async def _role_history(attempt: BenchmarkAttempt, config: ExperimentConfigV6,
                        producer: OwnedNeutralRoleProducer, sources: SourceObservationStore, guard: Callable[[], None]) -> None:
    if not isinstance(config.configuration_specific, FixedRoleConfigurationV6):
        _reject("role owner cannot be used for a single-agent attempt")
    producer._check()
    if producer._store.sources is not sources or typed_bytes(producer._store.profile) != typed_bytes(config.configuration_specific.profile):
        _reject("role producer differs from independently installed sources/profile")
    async with read_transaction(sources.engine) as connection:
        history = await producer._store.load(connection, attempt.record.run_id, lock=False)
        guard()
    if typed_bytes(role_execution_record(history, attempt.execution.scenario_run)) != typed_bytes(attempt.execution):
        _reject("retained execution differs from original owned role journal")
    producer._check()


async def verify_owned_benchmark_history(
    directory: Path, *, expected_plan: FrozenBenchmarkPlan,
    checkpoints: BenchmarkCheckpointStore, state: PostgresStore,
    sources: SourceObservationStore, owner_id: str,
    roles: Mapping[str, OwnedNeutralRoleProducer],
) -> OwnedBenchmarkHistory:
    """Verify the latest installed checkpoint's completed-attempt historical joins.

    Callers install owners independently of the bundle. This deliberately does not
    accept an ``InspectedBenchmark``/serialized proof. B1 fails before any SQL read;
    its historical source-owner retention is a separate missing boundary. Pending
    work remains pending even if a late receipt exists. Only exact original owner
    methods are used; neither live inference nor fresh acceptance is reachable.

    This is not source-authorized metric export, semantic reapproval, current
    permission, or proof of present source freshness. Acceptance remains bound to
    its original State n, not the terminal State n+1. Historical SQL reads use
    existing owner receipt/journal validation, never ``load_verified_view`` (which
    would renew permissions). Registered source bytes only check byte identity.
    Failed attempts lacking a complete owned active history are explicitly
    unavailable; in-flight work is checkpoint-only and never marked checked.
    Cancellation and owner errors propagate, without a partial success result.
    Filesystem checkpoint verification can scan the retained chain twice; callers
    should not interpret this read-only API as a constant-cost structural inspect.
    """
    plan = FrozenBenchmarkPlan.model_validate(source_snapshot(expected_plan))
    if any(config.configuration == "B1" for config in plan.configs):
        raise BenchmarkHistoryUnavailable("B1 historical raw source ownership is not installed by this adapter")
    installed_roles = dict(roles)
    engine, source_engine, loader = state.engine, sources.engine, checkpoints.source
    pinned = typed_bytes(plan)
    checkpoint_root = checkpoints._root
    plan_encoder, archive_reader = checkpoints._plan_bytes, checkpoints._verify
    metadata_reader, progression = checkpoints._metadata, checkpoints._progress
    role_stores = {run: producer._store for run, producer in installed_roles.items()}
    role_states = {run: store._state for run, store in role_stores.items()}
    role_ids = {run: store.owner_id for run, store in role_stores.items()}
    role_profiles = {run: typed_bytes(store.profile) for run, store in role_stores.items()}

    def guard() -> None:
        if (state.engine is not engine or sources.engine is not source_engine or engine is not source_engine or checkpoints.source is not loader or typed_bytes(plan) != pinned
            or checkpoints._root != checkpoint_root or checkpoints._plan_bytes is not plan_encoder
            or checkpoints._verify is not archive_reader or checkpoints._metadata is not metadata_reader
            or checkpoints._progress is not progression):
            _reject("installed historical owners or expected plan changed")
        for run, producer in installed_roles.items():
            store = role_stores[run]
            if (producer._store is not store or store.sources is not sources
                or store._state is not role_states[run] or store._state.engine is not engine
                or store.owner_id != role_ids[run] or typed_bytes(store.profile) != role_profiles[run]):
                _reject("installed original role owner changed")

    guard()
    before = await checkpoints.latest(plan)
    guard()
    if before is None:
        raise BenchmarkHistoryUnavailable("original checkpoint authority is unavailable")
    inspected = await inspect_benchmark(directory, source=loader, expected_plan=plan)
    if inspected.content != before.verified.content:
        _reject("bundle is not the latest independently owned checkpoint")
    guard()
    configs = {config.config_id: config for config in plan.configs}
    for attempt in inspected.attempts:
        if attempt.recovery.pending_state_receipt or attempt.recovery.pending_observation_receipt:
            raise BenchmarkHistoryUnavailable("uncertain State/source work remains inspection-only")
        await _state_history(attempt, configs[attempt.record.config_id], state, guard)
        guard()
        await _source_history(attempt, sources, state, guard)
        guard()
        producer = installed_roles.get(attempt.record.run_id)
        if attempt.record.configuration == "B3":
            if producer is None:
                raise BenchmarkHistoryUnavailable("original role producer is unavailable")
            await _role_history(attempt, configs[attempt.record.config_id], producer, sources, guard)
            guard()
        for action in attempt.terminal_actions:
            if action.outcome is None:
                continue
            if isinstance(action.selector, CommonTerminalRequest):
                if attempt.record.configuration != "B2":
                    _reject("single-agent terminal owner differs from actual configuration")
                terminal = CommonTerminalStore(checkpoints, plan, sources, owner_id=owner_id,
                    clock=lambda: "unused-historical-read")
                recovered = await terminal.outcome(action.selector)
                if recovered is None or action.request is None or typed_bytes(recovered.request) != typed_bytes(action.request) or typed_bytes(recovered.outcome) != typed_bytes(action.outcome):
                    _reject("terminal companion differs from original command/outcome")
            else:
                if producer is None or not isinstance(action.selector, NeutralRoleTerminalRequest):
                    raise BenchmarkHistoryUnavailable("original neutral terminal owner is unavailable")
                result = await NeutralRoleTerminalStore(producer, clock=lambda: "unused-historical-read").outcome(action.selector)
                if result is None or typed_bytes(result) != typed_bytes(action.outcome):
                    _reject("terminal companion differs from original role completion")
            guard()
    after = await checkpoints.latest(plan)
    guard()
    if after is None or after.manifest_sha256 != before.manifest_sha256 or after.verified.content != inspected.content:
        _reject("original checkpoint changed during historical verification")
    pending = inspected.manifest.in_flight
    return OwnedBenchmarkHistory(inspected, tuple(a.record.run_id for a in inspected.attempts),
        None if pending is None else pending.reservation.run_id)
