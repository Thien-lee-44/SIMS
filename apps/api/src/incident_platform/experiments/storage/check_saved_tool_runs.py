"""Check saved tool results against current source and output rules."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

from pydantic import JsonValue

from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.source_operations import (
    CHECK_SOP,
    CHECK_SOP_MISSING,
    READ_DIGITAL_TWIN,
)
from incident_platform.contracts.source_state_changes import (
    SAVE_DIGITAL_TWIN_CONTEXT,
    SAVE_SOP_APPLICABILITY,
    SAVE_SOP_MISSING,
)
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.digital_twin.context_model import DtContext
from incident_platform.experiments.runs.run_tool_cases import (
    CommonAttemptEnvironment,
    CommonAttemptResult,
    common_trace,
)
from incident_platform.experiments.runs.tool_loop import common_user_message
from incident_platform.experiments.sources.evidence_ingestion import IngestedRawEvidence
from incident_platform.experiments.storage.batch_export import ExportIntegrityError
from incident_platform.experiments.storage.check_tool_run_history import check_common_observations
from incident_platform.experiments.storage.output_run_records import (
    SourceToolRunSettings,
    StateSingleAgent,
    require_single_agent_producer,
)
from incident_platform.experiments.storage.paired_archive import _source_records
from incident_platform.experiments.storage.replay_roles import typed_bytes
from incident_platform.experiments.storage.run_records import (
    RUN_COMPLETED,
    STATE_SAVE_UNCONFIRMED,
)
from incident_platform.inference.model import RunContext
from incident_platform.ingestion.service import (
    EvidenceIngestionService,
    InMemoryEvidenceStore,
)
from incident_platform.output.full_model import StateOutputBasis
from incident_platform.output.payload_scope import check_payload_scope
from incident_platform.output.policy import ExecutionCounts
from incident_platform.output.reference_acceptance import (
    CommonAcceptanceResult,
    assess_common_output,
)
from incident_platform.output.reference_output import RawEvidenceScopeBasis
from incident_platform.output.tool_run_acceptance import common_acceptance_record
from incident_platform.persistence.associations import artifact_identity
from incident_platform.persistence.observation_records import SourceObservationReceipt
from incident_platform.scenario.run import LoadedScenario, ScenarioRunContext
from incident_platform.scenario.scheduler import ReplayConfig, build_submissions
from incident_platform.sop.evaluation_model import SopEvaluation
from incident_platform.tools.application import ToolTurn
from incident_platform.tools.model import TOOL_CALL_SUCCEEDED
from incident_platform.tools.source_contracts import (
    SourceToolObservation,
    SourceToolSelection,
    source_tool_operation,
)
from incident_platform.tools.source_updates import SOURCE_UPDATE_COMPLETED
from incident_platform.tools.state_source_tools import StateReplayContext
from incident_platform.tools.tool_state import DurableToolStateSession
from incident_platform.tracing.model import (
    FinishedEvent,
    ReceiptClaim,
    StartedEvent,
    StateOperation,
    StateResult,
)


class _ReviewRecorder:
    def __init__(self) -> None:
        self.results: list[CommonAcceptanceResult] = []

    def record(self, result: CommonAcceptanceResult) -> None:
        self.results.append(result)


@dataclass
class _VerificationOperation:
    environment: CommonAttemptEnvironment
    checked: set[tuple[bytes, ...]] = field(default_factory=set)
    output_reviews_during_check: int = 0


_operation: ContextVar[_VerificationOperation | None] = ContextVar("common_checkpoint_verification", default=None)


@contextmanager
def checkpoint_verification_operation(environment: CommonAttemptEnvironment) -> Iterator[_VerificationOperation]:
    """One installed locked checkpoint operation; never reused by a later read."""
    operation = _VerificationOperation(environment)
    token = _operation.set(operation)
    try:
        yield operation
    finally:
        _operation.reset(token)


def _attempt_bytes(config: SourceToolRunSettings, attempt: CommonAttemptResult) -> tuple[bytes, ...]:
    # Exact full inputs, not caller-provided hashes or stored acceptance flags.
    return (typed_bytes(config), typed_bytes(attempt.record), typed_bytes(attempt.execution),
        typed_bytes(attempt.planned_scenario), typed_bytes(attempt.action_trace), typed_bytes(attempt.ingestion_trace),
        *(typed_bytes(record) for record in attempt.stored_evidence),
        write_stable_json({"initial_saved_state_id": attempt.initial_saved_state_id,
            "state_receipt_ids": attempt.state_receipt_ids, "observation_receipt_ids": attempt.observation_receipt_ids,
            "unconfirmed_source_read_id": attempt.unconfirmed_source_read_id,
            "unconfirmed_state_change_id": attempt.unconfirmed_state_change_id,
            "inputs": [[key, data.hex()] for key, data in sorted(attempt.inputs.items())],
            "source_material": [value.model_dump(mode="json") for value in attempt.source_material]}))


async def verify_common_attempt(config: SourceToolRunSettings, attempt: CommonAttemptResult,
                                environment: CommonAttemptEnvironment) -> int:
    operation = _operation.get()
    key = _attempt_bytes(config, attempt)
    if operation is not None and operation.environment is environment and key in operation.checked:
        return 0
    observed = await _verify_common_attempt(config, attempt, environment)
    if key != _attempt_bytes(config, attempt):
        raise ExportIntegrityError("The saved attempt changed while the app checked its sources.")
    if operation is not None and operation.environment is environment:
        operation.checked.add(key)
        operation.output_reviews_during_check += observed
    return observed


async def _verify_common_attempt(config: SourceToolRunSettings, attempt: CommonAttemptResult,
                                environment: CommonAttemptEnvironment) -> int:
    """Return the number of checks made while reviewing the saved run."""
    check_common_observations(config, attempt)
    record, execution = attempt.record, attempt.execution
    expected_inputs = {r.call_id + ":inference_request" for r in execution.requests}
    expected_inputs.update(t.result_ref.input_id + ":" + t.result_ref.representation
                           for t in execution.tools if t.result_ref is not None)
    if execution.payload_adaptation is not None and execution.payload_adaptation.output is not None:
        if not execution.requests:
            raise ExportIntegrityError("formed output lacks actual original request")
        expected_inputs.add("output-" + hash_bytes(execution.requests[-1].call_id.encode()) + ":structured_output")
    if set(attempt.inputs) != expected_inputs:
        raise ExportIntegrityError("saved input inventory differs from exact observed request/tool/output artifacts")
    expected = _source_records(record, execution, config, attempt.planned_scenario)
    actual = attempt.stored_evidence
    if len(actual) > len(expected) or any(typed_bytes(a) != typed_bytes(b) for a, b in zip(actual, expected)):
        raise ExportIntegrityError("saved accepted evidence differs from actual scenario ingestion")
    if execution.requests and len(actual) != len(expected):
        raise ExportIntegrityError("inference used incomplete accepted ingestion")
    if record.state_commit_status == STATE_SAVE_UNCONFIRMED or attempt.unconfirmed_state_change_id or attempt.unconfirmed_source_read_id:
        raise ExportIntegrityError("Review this run without using it as a verified result. A source read or state save is unconfirmed.")
    if not execution.requests:
        if record.execution_status == RUN_COMPLETED:
            raise ExportIntegrityError("completed attempt has no inference request")
        return 0
    specific = require_single_agent_producer(config)
    run_context = RunContext(run_id=record.run_id, incident_id=record.incident_id,
        trace_id=record.trace_id, state_version=None, role=None)
    state_app = None
    raw_app = None
    session = None
    receipts: tuple[SourceObservationReceipt, ...] = ()
    if isinstance(specific, StateSingleAgent):
        if environment.store is None or attempt.initial_saved_state_id is None or not isinstance(record.final_basis, StateOutputBasis):
            raise ExportIntegrityError("Reading earlier state requires the original store and exact record IDs.")
        session = await DurableToolStateSession.recover(environment.store, saved_state_id=attempt.initial_saved_state_id,
            target=record.final_basis.state, receipt_ids=attempt.state_receipt_ids)
        declared = specific.initial_state_declarations.build(run_id=record.run_id, incident_id=record.incident_id)
        if typed_bytes(declared) != typed_bytes(session.history.initial_state):
            raise ExportIntegrityError("actual initial State differs from saved declarations")
        # The saved ingestion sequence was checked in order above. The state store supplies
        # a semantic evidence set: compare every exact document, keeping
        # multiplicity, without requiring insertion order after DB normalization.
        if sorted(typed_bytes(e) for e in await session.evidence_records()) != sorted(typed_bytes(e) for e in actual):
            raise ExportIntegrityError("actual stored evidence differs from original accepted ingestion")
        state_app = await environment.state_application(run_context, session,
            common_trace(config, run_context, environment, record.retry_of_run_id))
        receipts = await state_app.read_source_observations(attempt.observation_receipt_ids)
    else:
        if attempt.initial_saved_state_id is not None or attempt.state_receipt_ids or attempt.observation_receipt_ids:
            raise ExportIntegrityError("A B1 raw evidence archive cannot contain state store references.")
        if not isinstance(record.final_basis, RawEvidenceScopeBasis):
            raise ExportIntegrityError("raw replay lacks its complete original ingestion scope")
        source = attempt.planned_scenario
        seed = environment.catalog.find(source.scenario_id, source.scenario_input_id)
        if seed is None:
            raise ExportIntegrityError("independently installed scenario is unavailable")
        loaded = LoadedScenario(ScenarioRunContext(source.scenario_id, source.scenario_input_id,
            source.scenario_instance_id, source.evidence_variant, seed.path), source.events)
        store = InMemoryEvidenceStore()
        ingestion = EvidenceIngestionService(store)
        for submission in build_submissions(loaded, ReplayConfig(environment.replay_origin, "unpaced"), record.run_id):
            await ingestion.submit(submission)
        evidence_source = IngestedRawEvidence(store, record.final_basis.scope.selection)
        raw_app = environment.raw_application(run_context, evidence_source, record.final_basis.scope)
    transcript: list[dict[str, JsonValue]] = []
    tool_index = 0
    checked_read_ids: list[str] = []
    observed_artifacts: list[bytes] = []
    consumed_updates: list[str] = []
    last_turn: ToolTurn | StateReplayContext | None = None
    for index, request in enumerate(execution.requests):
        counts = ExecutionCounts(retrieval_count=sum(t.handler_invoked for t in execution.tools[:tool_index]),
            replan_count=0, agent_call_count=sum(c.adapter_invoked for c in execution.calls[:index]))
        if state_app is not None:
            turn: ToolTurn | StateReplayContext = await state_app.verified_replay_context(
                execution.request_contexts[index], tuple(checked_read_ids), position="historical")
        else:
            assert raw_app is not None
            turn = await raw_app.prepare(counts)
        if typed_bytes(turn.source_profile) != typed_bytes(config.common_factors.resources.source_profile):
            raise ExportIntegrityError("actual source selector values differ from saved profile")
        if turn.context.counts != counts or typed_bytes(turn.context) != typed_bytes(execution.request_contexts[index]):
            raise ExportIntegrityError("original request source context differs from replayed actual sources")
        scope = check_payload_scope(turn.context, turn.acceptance.sources, turn.saved_state)
        if typed_bytes(scope) != typed_bytes(execution.payload_scopes[index]):
            raise ExportIntegrityError("payload expansion scope differs from actual source findings")
        inference = config.common_factors.inference
        if (request.model != config.common_factors.model or request.settings != inference.settings.model_copy(
                update={"seed": config.randomness.requested_seed}) or request.timeout_ms != inference.timeout_ms
            or request.prompt != specific.prompt or request.allowed_tools != tuple(t.declaration for t in config.common_factors.resources.tools)
            or tuple(m.role for m in request.messages) != ("system", "user")
            or request.messages[0].content != specific.instructions
            or request.messages[1].content != common_user_message(turn.reasoning_input, transcript, scope)):
            raise ExportIntegrityError("original request differs from the request built by the app")
        key = request.call_id + ":inference_request"
        if attempt.inputs.get(key) != write_stable_json(request.model_dump(mode="json")):
            raise ExportIntegrityError("original request bytes are unavailable or changed")
        last_turn = turn
        if index >= len(execution.calls):
            break
        call = execution.calls[index]
        for ordinal, proposal in enumerate(call.tool_requests):
            if tool_index >= len(execution.tools):
                if record.execution_status == RUN_COMPLETED:
                    raise ExportIntegrityError("completed tool selection lacks actual observation")
                break
            tool = execution.tools[tool_index]
            tool_index += 1
            result = None
            if tool.result_ref is not None:
                key = tool.result_ref.input_id + ":" + tool.result_ref.representation
                raw = attempt.inputs.get(key)
                if raw is None:
                    raise ExportIntegrityError("actual tool output bytes are unavailable")
                result = SourceToolObservation.model_validate(strict_json_loads(raw))
                selector = SourceToolSelection.model_validate(strict_json_loads(proposal.arguments_json))
                operation = source_tool_operation(proposal.name)
                if result.resource_id != selector.resource_id or result.operation != operation:
                    raise ExportIntegrityError("source result differs from actual selected tool/resource")
                if raw_app is not None:
                    await raw_app.verify_replayed_observation(result)
                else:
                    assert state_app is not None
                    if not isinstance(result.artifact, SopEvaluation | DtContext):
                        raise ExportIntegrityError("A raw evidence result cannot be used to rebuild state history.")
                    raw_artifact, _reference, _basis = artifact_identity(result.artifact)
                    matches = [r for r in receipts if artifact_identity(r.artifact)[0] == raw_artifact]
                    if len(matches) != 1 or matches[0].receipt_id in checked_read_ids:
                        raise ExportIntegrityError("The tool output needs exactly one record from the original source read.")
                    await state_app.check_selected_observations(result, matches[0],
                        tuple(r for r in receipts if r.receipt_id in (*checked_read_ids, matches[0].receipt_id)),
                        config.common_factors.resources.source_profile)
                    checked_read_ids.append(matches[0].receipt_id)
                    observed_artifacts.append(raw_artifact)
            update = next((u for u in execution.tool_updates if u.action_id == tool.action_id), None)
            if update is not None:
                if state_app is None or session is None or result is None:
                    raise ExportIntegrityError("raw or unsuccessful tool cannot acquire State continuation")
                if not checked_read_ids or update.original_receipt_id != checked_read_ids[-1]:
                    raise ExportIntegrityError("The combined source update differs from the original saved result.")
                original_receipt = next(r for r in receipts if r.receipt_id == update.original_receipt_id)
                if update.before != original_receipt.basis:
                    raise ExportIntegrityError("compound update rebound original production")
                if update.after is not None:
                    proof = await session.read_saved_command(update.command_receipt_id)
                    matching = [event for event in attempt.action_trace.events
                        if isinstance(event, FinishedEvent) and isinstance(event.details.result, StateResult)
                        and isinstance(event.details.result.commitment, ReceiptClaim)
                        and event.details.result.commitment.receipt_id == proof.receipt.receipt_id]
                    starts = [event for event in attempt.action_trace.events
                        if isinstance(event, StartedEvent) and len(matching) == 1
                        and event.action_id == matching[0].action_id]
                    if (len(starts) != 1 or not isinstance(starts[0].details.operation, StateOperation)
                        or starts[0].details.operation.delta.delta_id != proof.receipt.delta.delta_id
                        or starts[0].details.operation.delta.change_rule != proof.receipt.delta.change_rule):
                        raise ExportIntegrityError("The saved command differs from the original state change in the trace.")
                    expected_operation = {CHECK_SOP: SAVE_SOP_APPLICABILITY, CHECK_SOP_MISSING: SAVE_SOP_MISSING,
                                          READ_DIGITAL_TWIN: SAVE_DIGITAL_TWIN_CONTEXT}[result.operation]
                    if (proof.production.receipt_id != original_receipt.receipt_id or proof.receipt.after != update.after
                        or proof.operation != expected_operation):
                        raise ExportIntegrityError("compound update lacks exact real source/count command")
                if update.refresh_receipt_id is not None:
                    matches = [r for r in receipts if r.receipt_id == update.refresh_receipt_id]
                    if (len(matches) != 1 or update.refresh_receipt_id in checked_read_ids
                        or matches[0].basis != update.after or update.refresh is None
                        or typed_bytes(matches[0].artifact) != typed_bytes(update.refresh.artifact)
                        or (update.refresh.resource_id, update.refresh.operation) != (result.resource_id, result.operation)):
                        raise ExportIntegrityError("compound refresh lacks distinct actual new-basis production")
                    await state_app.check_selected_observations(update.refresh, matches[0],
                        tuple(r for r in receipts if r.receipt_id in (*checked_read_ids, update.refresh_receipt_id)),
                        config.common_factors.resources.source_profile)
                    checked_read_ids.append(update.refresh_receipt_id)
                if update.status != SOURCE_UPDATE_COMPLETED and record.execution_status == RUN_COMPLETED:
                    raise ExportIntegrityError("failed compound source operation cannot complete")
                consumed_updates.append(update.action_id)
            elif state_app is not None and tool.status == TOOL_CALL_SUCCEEDED and record.execution_status == RUN_COMPLETED:
                raise ExportIntegrityError("The completed state source tool is missing its command or the later source read.")
            transcript.append({"call_id": call.call_id, "ordinal": ordinal,
                "tool": proposal.model_dump(mode="json"), "status": tool.status,
                "result": result.model_dump(mode="json") if result is not None else None,
                "error_code": tool.error_code})
            if update is not None and update.status == SOURCE_UPDATE_COMPLETED:
                transcript[-1]["application_update"] = update.model_dump(mode="json")
    if tuple(consumed_updates) != tuple(u.action_id for u in execution.tool_updates):
        raise ExportIntegrityError("compound updates differ from original tool order")
    if tool_index != len(execution.tools):
        raise ExportIntegrityError("saved tool observations lack actual provider requests")
    if session is not None:
        if tuple(checked_read_ids) != attempt.observation_receipt_ids:
            raise ExportIntegrityError("The saved source read records differ from the early tool observations.")
        audits = session.history.audit_artifacts
        ordered = iter(observed_artifacts)
        if any(not any(artifact_identity(audit.artifact)[0] == raw for raw in ordered) for audit in audits):
            raise ExportIntegrityError("accepted domain command lacks its original ordered tool observation")
    installed_material = state_app.source_material if state_app is not None else raw_app.source_material if raw_app is not None else ()
    if tuple(typed_bytes(value) for value in installed_material) != tuple(typed_bytes(value) for value in attempt.source_material):
        raise ExportIntegrityError("Saved SOP and Digital Twin files differ from the installed sources.")
    if record.execution_status != RUN_COMPLETED:
        return 0
    observed = execution.acceptance
    adaptation = execution.payload_adaptation
    if observed is None or adaptation is None or adaptation.output is None or last_turn is None:
        raise ExportIntegrityError("completed attempt lacks assessable original output")
    counts = ExecutionCounts(retrieval_count=sum(t.handler_invoked for t in execution.tools), replan_count=0,
        agent_call_count=sum(c.adapter_invoked for c in execution.calls))
    if state_app is not None:
        checked_turn: ToolTurn | StateReplayContext = await state_app.verified_replay_context(
            observed.context, attempt.observation_receipt_ids, position="current")
    else:
        assert raw_app is not None
        checked_turn = await raw_app.prepare(counts)
    if checked_turn.context.counts != counts or typed_bytes(checked_turn.context) != typed_bytes(observed.context):
        raise ExportIntegrityError("the review uses different inputs from the saved check")
    checked_scope = check_payload_scope(checked_turn.context, checked_turn.acceptance.sources, checked_turn.saved_state)
    recorder = _ReviewRecorder()
    review_result = await assess_common_output(adaptation.output, checked_turn.context, binding=checked_turn.acceptance,
        recorder=recorder, saved_state=checked_turn.saved_state)
    if state_app is not None:
        after: ToolTurn | StateReplayContext = await state_app.verified_replay_context(observed.context, attempt.observation_receipt_ids,
                                                       position="current")
    else:
        assert raw_app is not None
        after = await raw_app.prepare(counts)
    if (typed_bytes(after.source_profile) != typed_bytes(config.common_factors.resources.source_profile)
        or typed_bytes(after.context) != typed_bytes(checked_turn.context)
        or typed_bytes(check_payload_scope(after.context, after.acceptance.sources, after.saved_state))
        != typed_bytes(checked_scope)):
        raise ExportIntegrityError("source selection changed during the review")
    if typed_bytes(common_acceptance_record(checked_turn.context, review_result)) != typed_bytes(observed):
        raise ExportIntegrityError("the new check does not match the saved result")
    if record.final_basis != review_result.basis:
        raise ExportIntegrityError("the run result refers to different inputs from the review")
    expected_output = "output-" + hash_bytes(execution.requests[-1].call_id.encode()) + ":structured_output"
    if attempt.inputs.get(expected_output) != write_stable_json(adaptation.output.model_dump(mode="json")):
        raise ExportIntegrityError("formed output bytes differ from original payload mapping")
    return int(review_result.verification is not None)
