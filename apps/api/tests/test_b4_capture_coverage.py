"""B4 original owner captures: no fabricated terminal or missing action success.

Pure in-process action traces from the existing generic trace fixture.
No provider, database, or network calls.
"""

from dataclasses import replace
from types import SimpleNamespace
from typing import Literal, cast

import pytest
from test_owned_adaptive_admission import installed
from trace_fixtures import events

from incident_platform.experiments.b4_action_inventory import (
    B4OriginalActionCapture,
    B4OriginalActionInventory,
    _check_observed_child_inference,
    _pending_child_owner_reservations,
    inspect_b4_capture_coverage,
)
from incident_platform.inference.fake import FakeReply
from incident_platform.persistence.role_tool_history import ToolEpisodeHistory
from incident_platform.persistence.role_tool_records import ToolCallObserved, ToolCallReserved
from incident_platform.tracing.model import FinishedEvent, StartedEvent


def _inventory(
    *,
    finish: bool = True,
    routing: Literal[
        "journal_only", "original_lifecycle_captured"
    ] = "original_lifecycle_captured",
    terminal: Literal["owner_result_only", "not_terminal"] = "not_terminal",
) -> B4OriginalActionInventory:
    source = events("llm_call")
    start = StartedEvent.model_validate(source[0])
    end = FinishedEvent.model_validate(source[1])
    return B4OriginalActionInventory(
        run_id=start.run_id,
        incident_id=start.incident_id,
        parent_trace_id=start.trace_id,
        decision_ids=("original-route-one",),
        captures=(
            B4OriginalActionCapture(
                origin="child_inference",
                decision_id="original-route-one",
                child_execution_id="child-one",
                trace_id=start.trace_id,
                events=(start, end) if finish else (start,),
            ),
        ),
        source_tool_reservations=0,
        source_tool_observations=0,
        missing_child_histories=(),
        empty_captures=(),
        routing_trace_status=routing,
        terminal_trace_status=terminal,
    )


def test_original_child_capture_has_one_real_started_finished_pair() -> None:
    actual = inspect_b4_capture_coverage(_inventory())
    assert (actual.started_actions, actual.finished_actions) == (1, 1)
    assert actual.unfinished_actions == ()
    assert actual.status == "complete"


def test_unfinished_original_action_is_not_counted_as_complete() -> None:
    actual = _inventory(finish=False).capture_coverage
    assert (actual.started_actions, actual.finished_actions) == (1, 0)
    assert len(actual.unfinished_actions) == 1
    assert actual.status == "partial"


@pytest.mark.parametrize(
    ("routing", "terminal"),
    [
        ("journal_only", "not_terminal"),
        ("original_lifecycle_captured", "owner_result_only"),
    ],
)
def test_journal_only_route_or_terminal_never_claims_full_trace_coverage(
    routing: Literal["journal_only", "original_lifecycle_captured"],
    terminal: Literal["owner_result_only", "not_terminal"],
) -> None:
    inventory = _inventory(routing=routing, terminal=terminal)
    actual = inspect_b4_capture_coverage(inventory)
    assert actual.finished_actions == 1
    assert actual.status == "partial"
    assert actual.routing_trace_status == routing
    assert actual.terminal_trace_status == terminal


def test_undocumented_finish_and_duplicate_action_rejected() -> None:
    original = _inventory()
    capture = original.captures[0]
    start, finish = capture.events
    unmatched = B4OriginalActionCapture(
        origin=capture.origin,
        decision_id=capture.decision_id,
        child_execution_id=capture.child_execution_id,
        trace_id=capture.trace_id,
        events=(finish,),
    )
    with pytest.raises(ValueError, match="no unique start"):
        inspect_b4_capture_coverage(replace(original, captures=(unmatched,)))
    with pytest.raises(ValueError, match="duplicated"):
        inspect_b4_capture_coverage(replace(original, captures=(capture, capture)))
    forged = finish.model_copy(update={"config_id": "foreign-config"})
    altered = B4OriginalActionCapture(
        origin=capture.origin,
        decision_id=capture.decision_id,
        child_execution_id=capture.child_execution_id,
        trace_id=capture.trace_id,
        events=(start, forged),
    )
    with pytest.raises(ValueError, match="differs from its start"):
        inspect_b4_capture_coverage(replace(original, captures=(altered,)))


def test_owner_capture_rejects_cross_run_action_even_with_valid_event_shape() -> None:
    original = _inventory()
    capture = original.captures[0]
    start, finish = capture.events
    foreign = replace(capture, events=(
        start.model_copy(update={"run_id": "foreign-run"}),
        finish.model_copy(update={"run_id": "foreign-run"}),
    ))
    with pytest.raises(ValueError, match="differs from its original run"):
        inspect_b4_capture_coverage(replace(original, captures=(foreign,)))


def test_changed_finished_operation_is_not_accepted_as_same_original_action() -> None:
    original = _inventory()
    capture = original.captures[0]
    start, finish = capture.events
    unrelated = StartedEvent.model_validate(events("role_action")[0])
    forged = finish.model_copy(
        update={
            "details": finish.details.model_copy(
                update={"operation": unrelated.details.operation}
            )
        }
    )
    assert forged.details.operation != start.details.operation
    with pytest.raises(ValueError, match="differs from its start"):
        inspect_b4_capture_coverage(
            replace(original, captures=(replace(capture, events=(start, forged)),))
        )


@pytest.mark.parametrize(
    ("pending_call", "pending_tool", "expected"),
    [
        (True, False, ("child_inference:child-one:call-pending",)),
        (False, True, ("child_source_tool:child-one:tool-command-pending",)),
    ],
)
def test_unobserved_original_owner_reservation_keeps_coverage_partial(
    pending_call: bool, pending_tool: bool, expected: tuple[str, ...],
) -> None:
    # Replayed owner-tail fields are projected here without a provider or DB.
    child = cast(
        ToolEpisodeHistory,
        SimpleNamespace(
            execution=SimpleNamespace(execution_id="child-one"),
            reservation=(
                SimpleNamespace(request=SimpleNamespace(call_id="call-pending"))
                if pending_call else None
            ),
            result=None,
            tool_reserved=(
                SimpleNamespace(command_id="tool-command-pending")
                if pending_tool else None
            ),
            tool_observed=None,
        ),
    )
    pending = _pending_child_owner_reservations(child)
    assert pending == expected
    coverage = replace(_inventory(), pending_owner_reservations=pending).capture_coverage
    assert coverage.started_actions == coverage.finished_actions == 1
    assert coverage.unfinished_actions == ()
    assert coverage.pending_owner_reservations == expected
    assert coverage.status == "partial"


def test_original_owner_observation_clears_pending_reservation() -> None:
    child = cast(
        ToolEpisodeHistory,
        SimpleNamespace(
            execution=SimpleNamespace(execution_id="child-one"),
            reservation=SimpleNamespace(
                request=SimpleNamespace(call_id="call-completed")
            ),
            result=SimpleNamespace(),
            tool_reserved=SimpleNamespace(command_id="tool-completed"),
            tool_observed=SimpleNamespace(),
        ),
    )
    assert _pending_child_owner_reservations(child) == ()
    assert _inventory().capture_coverage.status == "complete"


@pytest.mark.parametrize("forgery", ["status", "result", "diagnostics"])
async def test_failed_child_finish_must_match_original_provider_error(
    monkeypatch: pytest.MonkeyPatch, forgery: str,
) -> None:
    # Exercise a real scripted original child reservation/result, not a
    # manufactured accepted trace or a finished role response.
    owner, _storage, _value, adapter, children = await installed(monkeypatch)
    routed = await owner.route("adaptive")
    assert routed.pending is not None
    child_id = routed.pending.child_execution_id
    assert child_id is not None
    child, = children.values()

    # The adaptive parent admits this child atomically; direct child admission
    # is forbidden by the original SingleRoleStore contract.
    adapter._replies.append(FakeReply(error=RuntimeError("synthetic provider failure")))
    original_result = await child.invoke(child_id)
    assert original_result.status == "provider_error"

    history = await child.inspect(child_id)
    reserved = next(
        row.observation for row in history.events
        if isinstance(row.observation, ToolCallReserved)
    )
    observed = next(
        row.observation for row in history.events
        if isinstance(row.observation, ToolCallObserved)
    )
    assert len(observed.events) == 2
    start, finish = observed.events
    assert isinstance(start, StartedEvent)
    assert isinstance(finish, FinishedEvent)
    assert finish.details.status == "error"

    # A genuine failed result is a valid finished trace observation.
    _check_observed_child_inference(reserved, observed)
    details = finish.details
    if forgery == "status":
        details = details.model_copy(update={"status": "succeeded"})
    elif forgery == "result":
        altered_result = details.result.model_copy(update={"observation": "unavailable"})
        details = details.model_copy(update={"result": altered_result})
    else:
        details = details.model_copy(update={"diagnostics": ()})
    forged_finish = finish.model_copy(update={"details": details})
    forged_observation = observed.model_copy(
        update={"events": (start, forged_finish)}
    )
    with pytest.raises(ValueError, match="differs from original owner result"):
        _check_observed_child_inference(reserved, forged_observation)
