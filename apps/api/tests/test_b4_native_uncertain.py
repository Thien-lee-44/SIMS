"""Regression of draft B4 pre-workflow commit-uncertainty records (#128).

No database, provider, model, or replay job is started by these fixtures.
"""

from types import SimpleNamespace

import pytest
from pydantic import ValidationError
from state_fixtures import initial_state

from incident_platform.experiments.b2_durable import DurableB2StateSession
from incident_platform.experiments.b4_config_hash import B4ConfigHashV7
from incident_platform.experiments.b4_native_records import B4NativeRunV7
from incident_platform.experiments.b4_native_runner import unresolved_b4_usage
from incident_platform.inference.model import Measurement
from incident_platform.persistence.errors import CommitOutcomeUnknown, PersistenceError
from incident_platform.state.binding import StateBinding, bind_incident_state


def uncertain_record() -> B4NativeRunV7:
    return B4NativeRunV7(
        schema_id="run_record",
        schema_version="7.0.0",
        configuration="B4",
        config_id="config-b4",
        config_hash=B4ConfigHashV7(
            status="computed", value="0" * 64,
            hash_algorithm="sha-256",
            canonicalization_id="plan04-jcs-rfc8785-v1",
            projection_id="b4-native-effective-r1",
        ),
        run_id="attempt-unknown",
        incident_id="incident-unknown",
        trace_id="trace-unknown",
        workflow_id=None,
        retry_of_run_id=None,
        workflow_disposition="ingestion_unresolved",
        original_basis=None,
        final_active_basis=None,
        terminal_state=None,
        usage=unresolved_b4_usage(),
        routing_retrieval_admissions=0,
        routing_replan_admissions=0,
        action_event_count=None,
        original_journal_hash=None,
        ingestion_failure_code="commit-outcome-unknown",
    )


def test_commit_uncertain_ingestion_has_no_fabricated_owner_or_usage() -> None:
    record = uncertain_record()
    restored = B4NativeRunV7.model_validate(record.model_dump(mode="json"))
    assert restored == record
    assert restored.original_basis is None
    assert restored.workflow_id is None
    assert restored.action_event_count is None
    assert restored.usage.llm_calls.value is None
    assert restored.usage.provider_cost.amount is None


def test_commit_uncertain_ingestion_rejects_known_counts_and_terminal_claims() -> None:
    record = uncertain_record()
    document = record.model_dump(mode="json")
    document["usage"]["llm_calls"] = Measurement.reported(0).model_dump(mode="json")
    with pytest.raises(ValidationError, match="cannot report measured usage"):
        B4NativeRunV7.model_validate(document)

    document = record.model_dump(mode="json")
    document["action_event_count"] = 0
    with pytest.raises(ValidationError, match="cannot invent B4 routing"):
        B4NativeRunV7.model_validate(document)

    document = record.model_dump(mode="json")
    document["workflow_id"] = "workflow-fabricated"
    with pytest.raises(ValidationError, match="cannot invent owner State"):
        B4NativeRunV7.model_validate(document)


@pytest.mark.parametrize(
    "uncertain",
    [
        CommitOutcomeUnknown(),
        PersistenceError("STORAGE_CLEANUP_FAILED", "original write may have committed"),
    ],
)
def test_durable_state_guard_survives_swallowed_scheduler_error(
    uncertain: PersistenceError,
) -> None:
    """A failed replay result cannot hide a prior ambiguous State write."""
    session = object.__new__(DurableB2StateSession)
    session._uncertain = True
    session._unknown_error = uncertain
    # This is the same current_state property accessed inside the native B4
    # replay try block *before* checking the scheduler's returned status.
    with pytest.raises(PersistenceError) as captured:
        _ = session.current_state
    assert captured.value.code == uncertain.code


@pytest.mark.asyncio
async def test_uncertain_b4_owned_workflow_is_inspected_without_redispatch(
    monkeypatch,
) -> None:
    from incident_platform.experiments import b4_native_runner

    observed = object()
    invoked = []
    inspected = []

    async def uncertain(*args, **kwargs):
        invoked.append(kwargs["workflow_id"])
        raise CommitOutcomeUnknown()

    async def observe(*args, **kwargs):
        inspected.append(kwargs["workflow_id"])
        return observed

    monkeypatch.setattr(b4_native_runner, "run_b4_native_attempt", uncertain)
    monkeypatch.setattr(
        b4_native_runner, "inspect_unresolved_b4_native_attempt", observe
    )
    actual = await b4_native_runner.run_or_retain_b4_native_attempt(
        None, None, workflow_id="original-workflow",
        run_id="run-one", incident_id="incident-one", trace_id="trace-one",
        source_receipt_ids=(),
    )
    assert actual is observed
    assert invoked == ["original-workflow"]
    assert inspected == ["original-workflow"]


@pytest.mark.asyncio
async def test_unrelated_b4_failure_is_not_masked_by_uncertain_inspection(
    monkeypatch,
) -> None:
    from incident_platform.experiments import b4_native_runner

    async def failed(*args, **kwargs):
        raise PersistenceError("ADAPTIVE_STALE", "original owner state changed")

    async def cannot_inspect(*args, **kwargs):
        pytest.fail("ordinary failure must not inspect a supposed unknown commit")

    monkeypatch.setattr(b4_native_runner, "run_b4_native_attempt", failed)
    monkeypatch.setattr(
        b4_native_runner, "inspect_unresolved_b4_native_attempt", cannot_inspect
    )
    with pytest.raises(PersistenceError, match="original owner state changed"):
        await b4_native_runner.run_or_retain_b4_native_attempt(
            None, None, workflow_id="original-workflow",
            run_id="run-one", incident_id="incident-one", trace_id="trace-one",
            source_receipt_ids=(),
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("basis_case", ["matching", "hash_drift", "version_drift", "omitted"])
async def test_b4_ingestion_basis_is_checked_before_dispatch(
    monkeypatch: pytest.MonkeyPatch, basis_case: str,
) -> None:
    from incident_platform.experiments import b4_native_runner

    expected = bind_incident_state(initial_state())
    document = expected.model_dump(mode="json")
    if basis_case == "hash_drift":
        document["state_hash"]["value"] = "0" * 64
    elif basis_case == "version_drift":
        document["state_version"] += 1
    actual_basis = StateBinding.model_validate(document)
    snapshot = SimpleNamespace(execution=SimpleNamespace(initial_basis=actual_basis))
    observed = SimpleNamespace(result=SimpleNamespace(snapshot=snapshot))
    dispatched: list[str] = []
    retained = object()

    class Bridge:
        async def create(self, *args: object) -> SimpleNamespace:
            return snapshot

        async def run_observed(self, workflow_id: str) -> SimpleNamespace:
            dispatched.append(workflow_id)
            return observed

    monkeypatch.setattr(b4_native_runner, "_require_installation", lambda *args: None)
    monkeypatch.setattr(b4_native_runner, "_attempt", lambda *args: retained)
    kwargs = {} if basis_case == "omitted" else {"expected_initial_basis": expected}

    async def run() -> object:
        return await b4_native_runner.run_or_retain_b4_native_attempt(
            None, Bridge(), workflow_id="original-workflow",
            run_id=expected.run_id, incident_id=expected.incident_id,
            trace_id="original-trace", source_receipt_ids=(), **kwargs,
        )

    if basis_case in ("hash_drift", "version_drift"):
        with pytest.raises(ValueError, match="another canonical ingestion State"):
            await run()
        assert dispatched == []
    else:
        assert await run() is retained
        assert dispatched == ["original-workflow"]
