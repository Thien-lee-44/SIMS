"""Compare saved runs with the original records in the database."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import NoReturn

from incident_platform.contracts.artifact_references import MapReference
from incident_platform.contracts.baselines import B1, B2, B3
from incident_platform.contracts.source_copy import copy_source_values
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.digital_twin.context_model import DtContext
from incident_platform.evidence.loader import parse_evidence
from incident_platform.experiments.inputs.benchmark_plan import BenchmarkPlan
from incident_platform.experiments.inputs.benchmark_settings import (
    FiveRoleBenchmarkSettings,
    ModelBenchmarkRunSettings,
)
from incident_platform.experiments.runs.finish_case import CheckpointFinishRequest
from incident_platform.experiments.runs.finish_tool_run import CommonFinishStore
from incident_platform.experiments.storage.benchmark_archive import (
    InspectedBenchmark,
    inspect_benchmark,
)
from incident_platform.experiments.storage.benchmark_checkpoints import BenchmarkCheckpointStore
from incident_platform.experiments.storage.benchmark_results import BenchmarkAttempt
from incident_platform.experiments.storage.benchmark_role_history import role_execution_record
from incident_platform.experiments.storage.benchmark_state_history import read_active_state_history
from incident_platform.experiments.storage.replay_roles import typed_bytes
from incident_platform.persistence.associations import artifact_identity, registered_source
from incident_platform.persistence.errors import PersistenceError
from incident_platform.persistence.observations import SourceObservationStore
from incident_platform.persistence.roles.finish_fixed_role_run import (
    NeutralRoleFinishStore,
    RoleHistoryReader,
    SeparateVerifierFinishRequest,
)
from incident_platform.persistence.roles.role_tool_records import (
    SourceRefreshObserved,
    SourceToolObserved,
    SourceToolReserved,
)
from incident_platform.persistence.state_store import PostgresStore
from incident_platform.persistence.transaction import read_transaction
from incident_platform.sop.evaluation_model import SopEvaluation
from incident_platform.sop.evaluation_sources import SopSourceRef
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.saved_state import load_saved_state_json
from incident_platform.state.transition import apply_state_delta
from incident_platform.tools.source_contracts import SourceToolObservation
from incident_platform.tools.tool_state import recover_tool_history


class BenchmarkHistoryUnavailable(ValueError):
    """A required original reader is unavailable."""


@dataclass(frozen=True)
class BenchmarkRunHistory:
    """This operation's historical consistency result; never reusable authority.

    Unfinished work keeps its recorded values and is checked against its checkpoint
    chain, and is not in ``checked_attempt_ids``. No permission to finish or resume
    it is implied. This result intentionally has no serializer or scoring API.
    """

    inspected: InspectedBenchmark
    checked_attempt_ids: tuple[str, ...]
    unfinished_run_id: str | None
    output_reviews_during_check: int = 0


def _reject(message: str) -> NoReturn:
    raise PersistenceError("BENCHMARK_HISTORY_MISMATCH", message)


async def _state_history(attempt: BenchmarkAttempt, config: ModelBenchmarkRunSettings,
                         store: PostgresStore, guard: Callable[[], None]) -> None:
    recovery, active = attempt.recovery, attempt.active_history
    if active is None or recovery.initial_saved_state_id is None:
        raise BenchmarkHistoryUnavailable("original active State history is unavailable")
    actual = await read_active_state_history(store, recovery.initial_saved_state_id, active.target)
    guard()
    if typed_bytes(actual) != typed_bytes(active):
        _reject("The saved active state differs from the original state store.")
    initial = load_saved_state_json(actual.saved_state_bytes).state
    declarations = config.configuration_specific.initial_state_declarations
    if declarations is None or typed_bytes(initial) != typed_bytes(declarations.build(
        run_id=attempt.record.run_id, incident_id=attempt.record.incident_id
    )):
        _reject("original initial State differs from saved declarations")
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
                     for document in recovery.stored_evidence]
    if len(set(evidence_keys)) != len(evidence_keys) or set(evidence_keys) != {
        (ref.run_id, ref.evidence_id) for ref in previous.evidence_refs
    }:
        _reject("saved accepted evidence inventory differs from original active State")
    for document in recovery.stored_evidence:
        evidence = parse_evidence(document)
        saved_evidence = await store.evidence(attempt.record.run_id, evidence.evidence_id)
        guard()
        if saved_evidence is None or typed_bytes(saved_evidence.record) != typed_bytes(evidence):
            _reject("The evidence file differs from the original evidence entry.")
    if config.configuration == B2:
        # This store checks saved links between source commands and audit records,
        # not generic commits that merely resemble source-tool transitions.
        await recover_tool_history(store, saved_state_id=recovery.initial_saved_state_id,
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
            _reject("The source result differs from its saved reference or state.")
        receipts.append(receipt)
    # Every saved tool/refresh artifact must resolve to genuine production,
    # including observations that never changed State. Saved files do not set up a trusted reader.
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
            _reject("This run requires source reads checked against the incident state.")
        raw, reference, basis = artifact_identity(observation.artifact)
        if not any(receipt.basis == basis and receipt.reference == reference
                   and artifact_identity(receipt.artifact)[0] == raw for receipt in receipts):
            _reject("saved source artifact has no exact original production")
    by_id = {receipt.receipt_id: receipt for receipt in receipts}
    if attempt.record.configuration == B2:
        expected_ids = []
        by_action = {tool.action_id: tool for tool in attempt.execution.tools}
        for update in attempt.execution.tool_updates:
            expected_ids.append(update.original_receipt_id)
            original = by_id.get(update.original_receipt_id)
            selected_tool = by_action.get(update.action_id)
            if original is None or original.basis != update.before or selected_tool is None or selected_tool.result_ref is None:
                _reject("compound source update lacks its original exact tool/receipt")
            saved_tool_result = SourceToolObservation.model_validate(strict_json_loads(attempt.inputs[
                selected_tool.result_ref.input_id + ":" + selected_tool.result_ref.representation]))
            if not isinstance(saved_tool_result.artifact, SopEvaluation | DtContext) or artifact_identity(saved_tool_result.artifact)[0] != artifact_identity(original.artifact)[0]:
                _reject("compound source update substituted its production receipt")
            if update.after is not None:
                proof = await store.read_saved_tool_result(update.command_receipt_id)
                guard()
                if proof.production.receipt_id != original.receipt_id or proof.receipt.before != update.before or proof.receipt.after != update.after:
                    _reject("The combined source update differs from the original saved command.")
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
            _reject("The source read receipts differ from the saved role history.")
    # This is a byte join only. It does not recompute approval or renew permissions.
    async with read_transaction(sources.engine) as connection:
        for material in attempt.recovery.source_material:
            document = strict_json_loads(material.selector_json)
            family: str
            if material.family == "sop_definition":
                sop = SopSourceRef.model_validate(document)
                family, identity, version = sop.schema_id, sop.sop_id, sop.step_set
            else:
                map_ref = MapReference.model_validate(document)
                family, identity, version = "building_map", map_ref.map_id, map_ref.map_revision
            saved = await registered_source(connection, family, identity, version)
            guard()
            if saved is None or saved.document != material.document.encode():
                _reject("saved source bytes differ from the original registered source")


async def _role_history(attempt: BenchmarkAttempt, config: ModelBenchmarkRunSettings,
                        producer: RoleHistoryReader, sources: SourceObservationStore, guard: Callable[[], None]) -> None:
    if not isinstance(config.configuration_specific, FiveRoleBenchmarkSettings):
        _reject("A single-agent run cannot use a role history store.")
    producer._check()
    if producer._store.sources is not sources or typed_bytes(producer._store.profile) != typed_bytes(config.configuration_specific.profile):
        _reject("role producer differs from independently installed sources/profile")
    async with read_transaction(sources.engine) as connection:
        history = await producer._store.load(connection, attempt.record.run_id, lock=False)
        guard()
    if typed_bytes(role_execution_record(history, attempt.execution.scenario_run)) != typed_bytes(attempt.execution):
        _reject("The saved run differs from the original role history.")
    producer._check()


async def check_original_benchmark_history(
    directory: Path, *, expected_plan: BenchmarkPlan,
    checkpoints: BenchmarkCheckpointStore, state: PostgresStore,
    sources: SourceObservationStore, service_id: str,
    roles: Mapping[str, RoleHistoryReader],
) -> BenchmarkRunHistory:
    """Check saved runs using the app's checkpoint, state, source and role readers.

    Read the original model calls and acceptance checks in the state they used
    at the time. B1 requires a raw evidence reader, so this path stops before
    reading the database for a B1 run. Mark unfinished or incomplete runs as
    unavailable. Check approval and current permissions separately.
    Errors and cancellation reach the caller. Checking a saved run can read
    the checkpoint chain twice.
    """
    plan = BenchmarkPlan.model_validate(copy_source_values(expected_plan))
    if any(config.configuration == B1 for config in plan.configs):
        raise BenchmarkHistoryUnavailable("This adapter has no reader for the original B1 evidence.")
    installed_roles = dict(roles)
    engine, source_engine, loader = state.engine, sources.engine, checkpoints.source
    pinned = typed_bytes(plan)
    checkpoint_root = checkpoints._root
    plan_encoder, archive_reader = checkpoints._plan_bytes, checkpoints._verify
    metadata_reader, progression = checkpoints._metadata, checkpoints._progress
    role_stores = {run: producer._store for run, producer in installed_roles.items()}
    role_states = {run: store._state for run, store in role_stores.items()}
    role_ids = {run: store.service_id for run, store in role_stores.items()}
    role_profiles = {run: typed_bytes(store.profile) for run, store in role_stores.items()}

    def guard() -> None:
        if (state.engine is not engine or sources.engine is not source_engine or engine is not source_engine or checkpoints.source is not loader or typed_bytes(plan) != pinned
            or checkpoints._root != checkpoint_root or checkpoints._plan_bytes is not plan_encoder
            or checkpoints._verify is not archive_reader or checkpoints._metadata is not metadata_reader
            or checkpoints._progress is not progression):
            _reject("The original data readers or expected plan have changed.")
        for run, producer in installed_roles.items():
            store = role_stores[run]
            if (producer._store is not store or store.sources is not sources
                or store._state is not role_states[run] or store._state.engine is not engine
                or store.service_id != role_ids[run] or typed_bytes(store.profile) != role_profiles[run]):
                _reject("The installed role history reader has changed.")

    guard()
    before = await checkpoints.latest(plan)
    guard()
    if before is None:
        raise BenchmarkHistoryUnavailable("original checkpoint authority is unavailable")
    inspected = await inspect_benchmark(directory, source=loader, expected_plan=plan)
    if inspected.content != before.verified.content:
        _reject("The bundle does not match the latest saved progress record.")
    guard()
    configs = {config.config_id: config for config in plan.configs}
    for attempt in inspected.attempts:
        if attempt.recovery.unconfirmed_state_change_id or attempt.recovery.unconfirmed_source_read_id:
            raise BenchmarkHistoryUnavailable("A source read or state save is unconfirmed. Use this run for review only.")
        await _state_history(attempt, configs[attempt.record.config_id], state, guard)
        guard()
        await _source_history(attempt, sources, state, guard)
        guard()
        producer = installed_roles.get(attempt.record.run_id)
        if attempt.record.configuration == B3:
            if producer is None:
                raise BenchmarkHistoryUnavailable("original role producer is unavailable")
            await _role_history(attempt, configs[attempt.record.config_id], producer, sources, guard)
            guard()
        for action in attempt.finish_attempts:
            if action.outcome is None:
                continue
            if isinstance(action.selector, CheckpointFinishRequest):
                if attempt.record.configuration != B2:
                    _reject("The service for saving the single-agent result differs from the run settings.")
                finish_store = CommonFinishStore(checkpoints, plan, sources, service_id=service_id,
                    clock=lambda: "unused-historical-read")
                recovered = await finish_store.outcome(action.selector)
                if recovered is None or action.request is None or typed_bytes(recovered.request) != typed_bytes(action.request) or typed_bytes(recovered.outcome) != typed_bytes(action.outcome):
                    _reject("final companion differs from original command/outcome")
            else:
                if producer is None or not isinstance(action.selector, SeparateVerifierFinishRequest):
                    raise BenchmarkHistoryUnavailable("The store for the original completion result is unavailable.")
                result = await NeutralRoleFinishStore(producer, clock=lambda: "unused-historical-read").outcome(action.selector)
                if result is None or typed_bytes(result) != typed_bytes(action.outcome):
                    _reject("final companion differs from original role completion")
            guard()
    after = await checkpoints.latest(plan)
    guard()
    if after is None or after.manifest_sha256 != before.manifest_sha256 or after.verified.content != inspected.content:
        _reject("original checkpoint changed during historical verification")
    unfinished_attempt = inspected.manifest.in_flight
    return BenchmarkRunHistory(inspected, tuple(a.record.run_id for a in inspected.attempts),
        None if unfinished_attempt is None else unfinished_attempt.reservation.run_id)
