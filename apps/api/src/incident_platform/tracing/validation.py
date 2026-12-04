"""Check event order, action states and links within a trace.

Check saved sources and access in the service that reads them before use.
"""

from __future__ import annotations

import json
from collections import Counter
from typing import TYPE_CHECKING

from pydantic import BaseModel

from incident_platform.inference.model import (
    ADAPTER_FAILURE,
    CALL_COMPLETED,
    CALL_ERROR_PROVIDER,
    CALL_PROVIDER_ERROR,
)
from incident_platform.persistence.errors import COMMIT_OUTCOME_UNKNOWN
from incident_platform.state.binding import StateBinding
from incident_platform.tracing.errors import (
    ACTION_CANCELLED_CODE,
    ACTION_TIMEOUT_CODE,
    INVALID_RESULT,
    OPERATION_ERROR,
    TRACE_ACTION_LIFECYCLE_INVALID,
    TRACE_CONTEXT_CHANGED,
    TRACE_DUPLICATE_EVENT,
    TRACE_LIMIT_EXCEEDED,
    TRACE_PARENT_INVALID,
    TRACE_RESULT_MISMATCH,
    TRACE_RETRY_INVALID,
    TRACE_SCOPE_MISMATCH,
    TRACE_SEQUENCE_INVALID,
    TRACE_SOURCE_LINK_INVALID,
    TRACE_UNFINISHED_ACTION,
    TraceValidationError,
)
from incident_platform.tracing.model import (
    TRACE_ACTION_CANCELLED,
    TRACE_ACTION_ERROR,
    TRACE_ACTION_REJECTED,
    TRACE_ACTION_SUCCEEDED,
    TRACE_ACTION_TIMED_OUT,
    TRACE_CANCELLED_REASON,
    TRACE_DECISION_ACCEPTED,
    TRACE_DECISION_PROPOSED,
    TRACE_ERROR_REASON,
    TRACE_REJECTED_REASON,
    TRACE_TIMEOUT_REASON,
    TRACE_VERDICT_SUPPORTED,
    ActionLink,
    AgentActor,
    AvailableInput,
    AvailableRequest,
    DecisionOperation,
    DecisionResult,
    EvidenceLink,
    FinishedEvent,
    InputLink,
    InputRef,
    LlmOperation,
    LlmResult,
    NotCommitted,
    ReceiptClaim,
    RoleOperation,
    RoutingResult,
    StartedEvent,
    StateBasis,
    StateOperation,
    StateResult,
    ToolOperation,
    ToolResult,
    UnavailableInput,
    UnavailableResult,
    ValidationOperation,
    ValidationResult,
    VerificationOperation,
    VerificationResult,
)

if TYPE_CHECKING:
    from incident_platform.inference.model import SourceToolKind
    from incident_platform.tracing.model import Event, _TraceRecord


def _reject(code: str, index: int | None = None, *fields: str) -> None:
    location: tuple[str | int, ...] = () if index is None else ("events", index)
    raise TraceValidationError(code, (*location, *fields))


def _bytes(value: object) -> bytes:
    # Exact writer representation for resource accounting, separate from the bytes used to calculate a hash.
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )


def _walk_models(value: BaseModel | tuple[object, ...]) -> list[BaseModel]:
    result: list[BaseModel] = []
    if isinstance(value, BaseModel):
        result.append(value)
        children = tuple(getattr(value, name) for name in type(value).model_fields)
    else:
        children = value
    for child in children:
        if isinstance(child, (BaseModel, tuple)):
            result.extend(_walk_models(child))
    return result


def _references(
    event: Event,
    index: int,
    input_types: dict[str, str],
    run_id: str,
    incident_id: str,
) -> dict[str, str]:
    updates: dict[str, str] = {}
    for model in _walk_models(event):
        if isinstance(model, InputRef):
            old = updates.get(model.input_id, input_types.get(model.input_id, model.representation))
            if old != model.representation:
                _reject(TRACE_SOURCE_LINK_INVALID, index, "input")
            updates[model.input_id] = model.representation
        elif isinstance(model, StateBinding):
            if (model.run_id, model.incident_id) != (run_id, incident_id):
                _reject(TRACE_SCOPE_MISMATCH, index, "basis")
        elif isinstance(model, EvidenceLink) and model.reference.run_id != run_id:
            _reject(TRACE_SCOPE_MISMATCH, index, "source_links")
    return updates


def _operation_context(event: Event, index: int) -> None:
    operation = event.details.operation
    if isinstance(operation, RoleOperation):
        actor = event.actor
        if not isinstance(actor, AgentActor) or (actor.agent_id, actor.role) != (
            operation.agent_id,
            operation.role,
        ):
            _reject(TRACE_CONTEXT_CHANGED, index, "actor")
    elif isinstance(operation, StateOperation) and not isinstance(event.basis, StateBasis):
        _reject(TRACE_CONTEXT_CHANGED, index, "basis")
    elif isinstance(operation, (ValidationOperation, VerificationOperation, DecisionOperation)):
        if operation.candidate.representation != "structured_output":
            _reject(TRACE_RESULT_MISMATCH, index, "candidate")


def _result(event: FinishedEvent, index: int) -> None:
    details = event.details
    result = details.result
    operation = details.operation
    if result.kind != operation.kind:
        _reject(TRACE_RESULT_MISMATCH, index, "result")
    codes: set[str] = {issue.code for issue in details.issues}
    if isinstance(result, UnavailableResult):
        expected = {
            TRACE_ACTION_REJECTED: TRACE_REJECTED_REASON,
            TRACE_ACTION_ERROR: TRACE_ERROR_REASON,
            TRACE_ACTION_TIMED_OUT: TRACE_TIMEOUT_REASON,
            TRACE_ACTION_CANCELLED: TRACE_CANCELLED_REASON,
        }.get(details.status)
        if result.reason != expected:
            _reject(TRACE_RESULT_MISMATCH, index, "result")
        matching_by_status: dict[str, set[str]] = {
            TRACE_ACTION_TIMED_OUT: {ACTION_TIMEOUT_CODE},
            TRACE_ACTION_CANCELLED: {ACTION_CANCELLED_CODE},
            "error": {
                OPERATION_ERROR,
                CALL_ERROR_PROVIDER,
                ADAPTER_FAILURE,
                INVALID_RESULT,
                COMMIT_OUTCOME_UNKNOWN,
            },
            TRACE_ACTION_REJECTED: set(codes)
            - {ACTION_TIMEOUT_CODE, ACTION_CANCELLED_CODE, OPERATION_ERROR, CALL_ERROR_PROVIDER, ADAPTER_FAILURE},
        }
        matching = matching_by_status.get(details.status, set())
        if not codes.intersection(matching):
            _reject(TRACE_RESULT_MISMATCH, index, "issues")
        return
    if isinstance(result, LlmResult):
        assert isinstance(operation, LlmOperation)
        inference = result.inference
        expected_status = {CALL_COMPLETED: TRACE_ACTION_SUCCEEDED, CALL_PROVIDER_ERROR: TRACE_ACTION_ERROR}.get(
            inference.status,
            inference.status,
        )
        if details.status != expected_status:
            _reject(TRACE_RESULT_MISMATCH, index, "status")
        original, observed = operation.request, result.request_observation
        if isinstance(original, AvailableRequest) and original != observed:
            _reject(TRACE_CONTEXT_CHANGED, index, "request_observation")
        if isinstance(observed, AvailableRequest) and (
            observed.call_id != inference.call_id or observed.model != inference.requested_model
        ):
            _reject(TRACE_RESULT_MISMATCH, index, "request_observation")
        return
    if isinstance(result, ToolResult):
        if isinstance(result.output, AvailableInput) and (
            result.output.reference.representation != "tool_result"
        ):
            _reject(TRACE_RESULT_MISMATCH, index, "output")
        if details.status == TRACE_ACTION_SUCCEEDED and (
            not result.handler_invoked or not isinstance(result.output, AvailableInput)
        ):
            _reject(TRACE_RESULT_MISMATCH, index, "result")
        if details.status == TRACE_ACTION_REJECTED and (
            result.handler_invoked
            or not (
                isinstance(result.output, UnavailableInput)
                and result.output.reason == "not-applicable"
            )
        ):
            _reject(TRACE_RESULT_MISMATCH, index, "result")
        if details.status in (TRACE_ACTION_ERROR, TRACE_ACTION_TIMED_OUT, TRACE_ACTION_CANCELLED) and not result.handler_invoked:
            _reject(TRACE_RESULT_MISMATCH, index, "handler_invoked")
        return
    if details.status != TRACE_ACTION_SUCCEEDED:
        _reject(TRACE_RESULT_MISMATCH, index, "status")
    if isinstance(result, StateResult):
        assert isinstance(operation, StateOperation)
        assert isinstance(event.basis, StateBasis)
        before, after = event.basis.state, result.after
        if after.state_version != before.state_version + 1:
            _reject(TRACE_RESULT_MISMATCH, index, "after")
        commitment = result.commitment
        if (
            operation.operation == "evaluate_delta" and not isinstance(commitment, NotCommitted)
        ) or (operation.operation == "commit_delta" and not isinstance(commitment, ReceiptClaim)):
            _reject(TRACE_RESULT_MISMATCH, index, "commitment")
    elif isinstance(result, DecisionResult):
        if (result.disposition == TRACE_DECISION_PROPOSED) != (result.acceptance_action_id is None):
            _reject(TRACE_RESULT_MISMATCH, index, "acceptance_action_id")


def _finished_references(
    event: FinishedEvent,
    index: int,
    starts: dict[str, StartedEvent],
    finishes: dict[str, FinishedEvent],
) -> None:
    result = event.details.result
    if isinstance(result, (ValidationResult, VerificationResult)):
        if any(action_id not in finishes for action_id in result.finding_action_ids):
            _reject(TRACE_SOURCE_LINK_INVALID, index, "finding_action_ids")
    elif isinstance(result, RoutingResult):
        if any(action_id not in starts for action_id in result.related_action_ids):
            _reject(TRACE_SOURCE_LINK_INVALID, index, "related_action_ids")
    elif isinstance(result, DecisionResult) and result.disposition == TRACE_DECISION_ACCEPTED:
        operation = event.details.operation
        assert isinstance(operation, DecisionOperation)
        gate_ids = (
            operation.validation_action_id,
            operation.verification_action_id,
            result.acceptance_action_id,
        )
        if len(set(gate_ids)) != 3 or any(gate not in finishes for gate in gate_ids):
            _reject(TRACE_SOURCE_LINK_INVALID, index, "result")
        validation = finishes[operation.validation_action_id]
        verification = finishes[operation.verification_action_id]
        if not (
            isinstance(validation.details.operation, ValidationOperation)
            and isinstance(validation.details.result, ValidationResult)
            and validation.details.status == TRACE_ACTION_SUCCEEDED
            and validation.details.result.verdict == "valid"
            and isinstance(verification.details.operation, VerificationOperation)
            and isinstance(verification.details.result, VerificationResult)
            and verification.details.status == TRACE_ACTION_SUCCEEDED
            and verification.details.result.verdict == TRACE_VERDICT_SUPPORTED
            and validation.details.operation.candidate == operation.candidate
            and verification.details.operation.candidate == operation.candidate
            and validation.basis == verification.basis == event.basis
        ):
            _reject(TRACE_RESULT_MISMATCH, index, "result")
        # The trace links the decision to its checks. Check the saved incident
        # change separately to confirm that it was written.
        assert result.acceptance_action_id is not None
        acceptance = finishes[result.acceptance_action_id]
        acceptance_start = starts[result.acceptance_action_id]
        candidate_linked = getattr(
            acceptance.details.operation, "candidate", None
        ) == operation.candidate or any(
            isinstance(link, InputLink) and link.reference == operation.candidate
            for link in acceptance_start.details.source_links
        )
        if (
            acceptance.details.status != TRACE_ACTION_SUCCEEDED
            or acceptance.basis != event.basis
            or not candidate_linked
        ):
            _reject(TRACE_RESULT_MISMATCH, index, "acceptance_action_id")


class LifecycleIndex:
    """The reader/session's shared append policy; rejection never commits partial indexes."""

    def __init__(self, trace: _TraceRecord) -> None:
        self.header = trace
        self.starts: dict[str, StartedEvent] = {}
        self.finishes: dict[str, FinishedEvent] = {}
        self.depths: dict[str, int] = {}
        self.children: Counter[str] = Counter()
        self.seen_events: set[str] = set()
        self.input_types: dict[str, str] = {}
        self.completed_calls: Counter[str] = Counter()
        self.completed_declarations: dict[str, frozenset[tuple[str, SourceToolKind | None]] | None] = {}
        document = trace.model_dump(mode="json", exclude={"events"})
        document["events"] = []
        self.prefix_bytes = len(_bytes(document))
        self.seal_overhead = (
            len(_bytes({**document, "trace_status": "sealed"})) - self.prefix_bytes
        )
        if (
            self.prefix_bytes > trace.limits.max_total_bytes
            or trace.retry_of_run_id == trace.run_id
        ):
            _reject(
                TRACE_LIMIT_EXCEEDED
                if self.prefix_bytes > trace.limits.max_total_bytes
                else TRACE_RETRY_INVALID
            )

    def append(self, event: Event) -> None:
        trace, limits = self.header, self.header.limits
        starts, finishes = self.starts, self.finishes
        index = len(self.seen_events)
        if event.sequence != index:
            _reject(TRACE_SEQUENCE_INVALID, index, "sequence")
        if event.event_id in self.seen_events:
            _reject(TRACE_DUPLICATE_EVENT, index, "event_id")
        if (event.run_id, event.trace_id, event.incident_id, event.config_id) != (
            trace.run_id,
            trace.trace_id,
            trace.incident_id,
            trace.config.config_id,
        ):
            _reject(TRACE_SCOPE_MISMATCH, index)
        input_updates = _references(event, index, self.input_types, trace.run_id, trace.incident_id)
        _operation_context(event, index)
        depth = 0
        if isinstance(event, StartedEvent):
            if event.action_id in starts:
                _reject(TRACE_ACTION_LIFECYCLE_INVALID, index, "action_id")
            parent = event.parent_action_id
            if parent is not None and (parent not in starts or parent in finishes):
                _reject(TRACE_PARENT_INVALID, index, "parent_action_id")
            depth = self.depths[parent] + 1 if parent is not None else 0
            if depth > limits.max_parent_depth:
                _reject(TRACE_LIMIT_EXCEEDED, index, "parent_action_id")
            retry = event.retry_of_action_id
            if retry is not None and (
                retry not in finishes
                or finishes[retry].details.status not in (TRACE_ACTION_REJECTED, TRACE_ACTION_ERROR, TRACE_ACTION_TIMED_OUT)
                or starts[retry].actor != event.actor
                or starts[retry].details.operation.kind != event.details.operation.kind
            ):
                _reject(TRACE_RETRY_INVALID, index, "retry_of_action_id")
            links = event.details.source_links
            if len(links) > limits.max_source_links_per_action:
                _reject(TRACE_LIMIT_EXCEEDED, index, "source_links")
            if len(set(links)) != len(links) or any(
                isinstance(link, ActionLink) and link.action_id not in starts for link in links
            ):
                _reject(TRACE_SOURCE_LINK_INVALID, index, "source_links")
            operation = event.details.operation
            if (
                isinstance(operation, ToolOperation)
                and operation.requesting_call_id is not None
                and (self.completed_calls[operation.requesting_call_id] != 1)
            ):
                _reject(TRACE_SOURCE_LINK_INVALID, index, "requesting_call_id")
            start_count, finish_count = len(starts) + 1, len(finishes)
        else:
            previous = starts.get(event.action_id)
            if previous is None or event.action_id in finishes:
                _reject(TRACE_ACTION_LIFECYCLE_INVALID, index, "action_id")
            assert previous is not None
            context = (
                "run_id",
                "trace_id",
                "incident_id",
                "config_id",
                "action_id",
                "parent_action_id",
                "retry_of_action_id",
                "actor",
                "basis",
            )
            if any(getattr(previous, name) != getattr(event, name) for name in context) or (
                previous.details.operation != event.details.operation
            ):
                _reject(TRACE_CONTEXT_CHANGED, index)
            if self.children[event.action_id]:
                _reject(TRACE_PARENT_INVALID, index, "action_id")
            if len(event.details.issues) > limits.max_issues_per_action:
                _reject(TRACE_LIMIT_EXCEEDED, index, "issues")
            _result(event, index)
            if (
                isinstance(event.details.operation, ToolOperation)
                and event.details.operation.requesting_call_id is not None
                and isinstance(event.details.result, ToolResult)
                and event.details.result.handler_invoked
            ):
                call_id = event.details.operation.requesting_call_id
                declared = self.completed_declarations.get(call_id)
                if self.completed_calls[call_id] != 1 or (
                    declared is not None
                    and event.details.operation.tool.key
                    not in declared
                ):
                    _reject(TRACE_SOURCE_LINK_INVALID, index, "requesting_call_id")
            _finished_references(event, index, starts, finishes)
            start_count, finish_count = len(starts), len(finishes) + 1
        event_bytes = len(_bytes(event.model_dump(mode="json")))
        prefix_bytes = self.prefix_bytes + event_bytes + int(index > 0)
        open_actions = start_count - finish_count
        if (
            start_count > limits.max_actions
            or index + 1 + open_actions > limits.max_events
            or event_bytes > limits.max_event_bytes
            or prefix_bytes + open_actions * (limits.max_event_bytes + 1) + self.seal_overhead
            > limits.max_total_bytes
        ):
            _reject(TRACE_LIMIT_EXCEEDED, index)
        # Nothing above mutates accepted indexes. Commit only after every check.
        self.seen_events.add(event.event_id)
        self.input_types.update(input_updates)
        self.prefix_bytes = prefix_bytes
        if isinstance(event, StartedEvent):
            starts[event.action_id] = event
            self.depths[event.action_id] = depth
            if event.parent_action_id is not None:
                self.children[event.parent_action_id] += 1
        else:
            finishes[event.action_id] = event
            if isinstance(event.details.result, LlmResult) and event.details.status == TRACE_ACTION_SUCCEEDED:
                call_id = event.details.result.inference.call_id
                self.completed_calls[call_id] += 1
                observed = event.details.result.request_observation
                self.completed_declarations[call_id] = (
                    frozenset(tool.key for tool in observed.allowed_tools)
                    if isinstance(observed, AvailableRequest)
                    else None
                )
            if event.parent_action_id is not None:
                self.children[event.parent_action_id] -= 1

    def check_sealed(self) -> None:
        if len(self.starts) != len(self.finishes):
            _reject(TRACE_UNFINISHED_ACTION)
        if self.prefix_bytes + self.seal_overhead > self.header.limits.max_total_bytes:
            _reject(TRACE_LIMIT_EXCEEDED)


def validate_lifecycle(trace: _TraceRecord) -> None:
    index = LifecycleIndex(trace)
    for event in trace.events:
        index.append(event)
    if trace.trace_status == "sealed":
        index.check_sealed()
