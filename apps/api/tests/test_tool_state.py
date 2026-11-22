"""Source-command orchestration probes; not a PostgreSQL durability claim."""

import asyncio

import pytest
import rfc8785
from persistence_fixtures import snapshot_bytes
from state_fixtures import delta, initial_state
from test_b2_durable_execution import MemoryStorageProbe
from test_digital_twin_context import _environment
from test_digital_twin_state_integration import change

from incident_platform.experiments.tool_state import DurableToolStateSession, recover_tool_history
from incident_platform.persistence import CommitOutcomeUnknown, PersistenceError
from incident_platform.persistence.associations import AcceptedAuditArtifact, artifact_identity
from incident_platform.persistence.observation_records import SourceObservationReceipt
from incident_platform.persistence.records import StateCommitReceipt
from incident_platform.persistence.tool_commands import (
    _check_owned_commit,
    apply_owned_tool_delta,
    owned_tool_cause,
)
from incident_platform.state.binding import StateBinding, bind_incident_state
from incident_platform.state.delta import StateDelta
from incident_platform.state.model import IncidentState
from incident_platform.state.snapshot import load_state_snapshot_json
from incident_platform.state.transition import apply_state_delta


class SourceCommandProbe(MemoryStorageProbe):
    def __init__(self) -> None:
        super().__init__()
        self.env = _environment(state=bind_incident_state(initial_state()))
        self.env.sources.state = initial_state()
        self.audit: dict[str, AcceptedAuditArtifact] = {}
        self.loss: str | None = None
        self.productions: dict[str, SourceObservationReceipt] = {}

    async def state_at(self, binding: StateBinding) -> IncidentState:
        state = next(iter(self.snapshots.values())).state
        for receipt in self.receipts.values():
            if receipt.after.state_version <= binding.state_version:
                state = apply_state_delta(state, receipt.delta)
        assert bind_incident_state(state) == binding
        return state

    async def accepted_artifact(self, receipt_id: str) -> AcceptedAuditArtifact | None:
        return self.audit.get(receipt_id)

    def produce_context(self):
        context = self.env.service.retrieve(self.env.query)
        reference = self.env.sources.retain(context)
        identity = "produced-context"
        self.productions[identity] = SourceObservationReceipt(identity, context.query.state, reference,
            context, rfc8785.dumps({"query": context.query.model_dump(mode="json")}))
        command = delta(0, [change(context), {"op": "increment_routing_counter", "counter": "retrieval"}],
                        cause=owned_tool_cause(identity, "dt_context"))
        return reference, command

    async def commit_owned_source_tool_delta(
        self, expected: StateBinding, delta: StateDelta, *, observation_receipt_id: str,
        receipt_id: str, operation,
    ) -> StateCommitReceipt:
        production = self.productions[observation_receipt_id]
        assert production.basis == expected
        assert delta.cause == owned_tool_cause(observation_receipt_id, operation)
        apply_owned_tool_delta(await self.state_at(expected), delta, production.artifact, operation,
                               reader=None, context_service=self.env.service)
        receipt = await self.commit_delta(expected, delta, receipt_id=receipt_id)
        self.audit[receipt_id] = AcceptedAuditArtifact(receipt, production.artifact, production.reference)
        if self.loss == "cancel":
            raise asyncio.CancelledError()
        if self.loss == "unknown":
            raise CommitOutcomeUnknown()
        return receipt

    async def resolve_owned_tool_commit(self, receipt_id):
        receipt, audit = self.receipts[receipt_id], self.audit[receipt_id]
        production = next(p for p in self.productions.values()
                          if artifact_identity(p.artifact)[0] == artifact_identity(audit.artifact)[0])
        return _check_owned_commit(receipt, audit.artifact, production,
                                  await self.state_at(receipt.before), await self.state_at(receipt.after))


async def installed() -> tuple[SourceCommandProbe, DurableToolStateSession]:
    store = SourceCommandProbe()
    snapshot = load_state_snapshot_json(snapshot_bytes(initial_state(), "initial", None))
    await store.register_incident(snapshot)
    session = await DurableToolStateSession.recover(
        store, snapshot_id="initial", target=snapshot.state_binding, receipt_ids=()
    )
    return store, session


async def test_tool_command_requires_real_receipt_and_original_source_audit() -> None:
    store, session = await installed()
    reference, command = store.produce_context()
    receipt = await session.commit(
        command, artifact=reference, operation="dt_context", receipt_id="dt", observation_receipt_id="produced-context"
    )
    assert bind_incident_state(session.current_state) == receipt.after
    assert session.history.audit_artifacts[0].artifact.query.state == receipt.before
    assert session.history.audit_artifacts[0].artifact.query.state != receipt.after
    recovered = await recover_tool_history(
        store, snapshot_id="initial", target=receipt.after, receipt_ids=("dt",)
    )
    assert recovered == session.history
    assert store.commands == 1
    assert session.current_state.routing_metadata.retrieval_count == 1
    store.audit.clear()
    with pytest.raises(PersistenceError, match="accepted audit association"):
        await recover_tool_history(
            store, snapshot_id="initial", target=receipt.after, receipt_ids=("dt",)
        )


@pytest.mark.parametrize("loss", ["unknown", "cancel"])
async def test_lost_command_ack_blocks_cached_state_and_never_redispatches(loss: str) -> None:
    store, session = await installed()
    store.loss = loss
    reference, command = store.produce_context()
    with pytest.raises(asyncio.CancelledError if loss == "cancel" else CommitOutcomeUnknown):
        await session.commit(
            command, artifact=reference, operation="dt_context", receipt_id="dt", observation_receipt_id="produced-context"
        )
    assert session.pending_receipt == "dt" and store.commands == 1
    with pytest.raises(CommitOutcomeUnknown):
        _ = session.current_state
    with pytest.raises(CommitOutcomeUnknown):
        _ = session.history
    receipt = await store.receipt("dt")
    assert receipt is not None
    resolved = await DurableToolStateSession.recover(
        store, snapshot_id="initial", target=receipt.after, receipt_ids=("dt",)
    )
    assert bind_incident_state(resolved.current_state) == receipt.after
    assert store.commands == 1


async def test_unresolved_session_cannot_publish_a_state_projection() -> None:
    session = DurableToolStateSession(SourceCommandProbe())
    with pytest.raises(PersistenceError, match="resolve the actual store"):
        _ = session.current_state


async def test_command_callback_cannot_mutate_the_independent_expected_delta() -> None:
    store, session = await installed()
    reference, command = store.produce_context()
    original = store.commit_owned_source_tool_delta

    async def mutated(expected: StateBinding, command: StateDelta, *, observation_receipt_id: str,
                      receipt_id: str, operation) -> StateCommitReceipt:
        # Commit the legitimate selection, then mutate only the callback-owned copy.
        result = await original(expected, command, observation_receipt_id=observation_receipt_id,
                                receipt_id=receipt_id, operation=operation)
        object.__setattr__(command, "cause", "Different command submitted during callback.")
        return result

    store.commit_owned_source_tool_delta = mutated
    with pytest.raises(CommitOutcomeUnknown):
        await session.commit(command, artifact=reference,
                             operation="dt_context", receipt_id="mutated", observation_receipt_id="produced-context")
    assert session.pending_receipt == "mutated" and store.commands == 1
    with pytest.raises(CommitOutcomeUnknown):
        _ = session.current_state


async def test_current_basis_checks_actual_head_after_external_commit() -> None:
    store, session = await installed()
    assert await session.check_current() == session.current_state
    before = session.current_state
    await store.commit_delta(bind_incident_state(before), delta(0, [change(store.env.service.retrieve(store.env.query))]), receipt_id="external")
    with pytest.raises(PersistenceError, match="actual store head"):
        await session.check_current()
    # A stale cached projection is never silently rebound to the newer State.
    assert session.current_state == before


@pytest.mark.parametrize("fault", ["duplicate", "missing", "wrong_receipt", "wrong_basis", "wrong_audit", "wrong_proof"])
async def test_recovery_rejects_incomplete_or_substituted_owned_history(fault):
    from dataclasses import replace

    store, session = await installed()
    reference, command = store.produce_context()
    receipt = await session.commit(command, artifact=reference, operation="dt_context",
        receipt_id="dt", observation_receipt_id="produced-context")
    identities = ("dt",)
    expected = "TOOL_HISTORY_RECEIPTS"
    if fault == "duplicate":
        identities = ("dt", "dt")
    elif fault == "missing":
        identities = ()
        expected = "TOOL_HISTORY_INCOMPLETE"
    elif fault == "wrong_receipt":
        original = store.receipt
        async def wrong(identity):
            return replace(await original(identity), receipt_id="not-selected")
        store.receipt = wrong
    elif fault == "wrong_basis":
        original_state = store.state_at
        async def wrong_state(binding):
            state = await original_state(binding)
            return state.model_copy(update={"incident_id": "different-incident"})
        store.state_at = wrong_state
    elif fault == "wrong_audit":
        audit = store.audit["dt"]
        store.audit["dt"] = replace(audit, reference=audit.reference.model_copy(update={"context_id": "unowned"}))
        expected = "TOOL_HISTORY_AUDIT"
    else:
        original_proof = store.resolve_owned_tool_commit
        async def wrong_proof(identity):
            proof = await original_proof(identity)
            return replace(proof, receipt=replace(proof.receipt, receipt_id="different-command"))
        store.resolve_owned_tool_commit = wrong_proof
        expected = "TOOL_HISTORY_AUDIT"
    with pytest.raises(PersistenceError) as caught:
        await recover_tool_history(store, snapshot_id="initial", target=receipt.after, receipt_ids=identities)
    assert caught.value.code == expected
    assert store.commands == 1


async def test_session_history_scope_and_receipt_reuse_do_not_issue_commands():
    store, session = await installed()
    before = bind_incident_state(session.current_state)
    with pytest.raises(PersistenceError) as caught:
        await session.retained_state_at(before.model_copy(update={"incident_id": "other"}))
    assert caught.value.code == "TOOL_STATE_SCOPE"
    assert await session.evidence_records() == ()
    reference, command = store.produce_context()
    receipt = await session.commit(command, artifact=reference, operation="dt_context",
        receipt_id="dt", observation_receipt_id="produced-context")
    assert await session.retained_state_at(before) == initial_state()
    assert (await session.resolve_owned_command("dt")).receipt == receipt
    with pytest.raises(PersistenceError) as caught:
        await session.commit(command, artifact=reference, operation="dt_context",
            receipt_id="dt", observation_receipt_id="produced-context")
    assert caught.value.code == "TOOL_RECEIPT_REUSE"
    assert store.commands == 1


@pytest.mark.parametrize("fault", ["operation", "dt_artifact", "sop_artifact"])
async def test_source_command_rejects_wrong_operation_and_artifact_family_before_dispatch(fault):
    from full_output_fixtures import fixture

    from incident_platform.sop.evaluation import load_sop_evaluation_json

    store, session = await installed()
    reference, command = store.produce_context()
    operation, artifact = "dt_context", reference
    if fault == "operation":
        operation = "arbitrary_delta"
    elif fault == "dt_artifact":
        value = fixture()
        artifact = load_sop_evaluation_json(next(iter(value.sources.history.evaluations.values())))
    else:
        operation = "sop_applicability"
    with pytest.raises(ValueError):
        await session.commit(command, artifact=artifact, operation=operation,
            receipt_id="bad", observation_receipt_id="produced-context")
    assert store.commands == 0 and session.pending_receipt is None


async def test_owned_command_outside_selected_history_cannot_supply_session_authority():
    store, session = await installed()
    _reference, command = store.produce_context()
    await store.commit_owned_source_tool_delta(bind_incident_state(session.current_state), command,
        observation_receipt_id="produced-context", receipt_id="outside", operation="dt_context")
    with pytest.raises(PersistenceError) as caught:
        await session.resolve_owned_command("outside")
    assert caught.value.code == "TOOL_HISTORY_RECEIPTS"
    assert store.commands == 1 and not session.history.receipts


async def test_current_history_lookup_rejects_changed_actual_store_projection():
    store, session = await installed()
    basis = bind_incident_state(session.current_state)
    original = store.state_at
    async def replaced(binding):
        value = await original(binding)
        return value.model_copy(update={"incident_id": "another-incident"})
    store.state_at = replaced
    with pytest.raises(PersistenceError) as caught:
        await session.retained_state_at(basis)
    assert caught.value.code == "TOOL_STATE_HISTORY"
    assert store.commands == 0


async def test_failed_trace_finish_preserves_original_uncertain_commit_exception():
    from test_action_trace_runtime import new_session
    from trace_fixtures import trace_doc

    from incident_platform.experiments.tool_state import commit_observed_tool_delta

    store, session = await installed()
    reference, command = store.produce_context()
    store.loss = "unknown"
    document = trace_doc(sealed=False)
    state = session.current_state
    document.update(run_id=state.run_id, incident_id=state.incident_id)
    trace = new_session(document)
    def fail(*args, **kwargs):
        raise RuntimeError("trace unavailable")
    trace.finish = fail
    with pytest.raises(CommitOutcomeUnknown) as caught:
        await commit_observed_tool_delta(session, trace, command, receipt_id="lost",
            artifact=reference, operation="dt_context", observation_receipt_id="produced-context")
    assert caught.value.__notes__
    assert session.pending_receipt == "lost" and store.commands == 1


@pytest.mark.parametrize("boundary", ["head", "evidence"])
async def test_store_callback_cannot_replace_session_basis_during_read(boundary):
    from dataclasses import replace

    store, session = await installed()
    _reference, command = store.produce_context()
    original_history = session.history
    changed = apply_state_delta(original_history.current_state, command)
    if boundary == "head":
        original = store.current_state
        async def move(*args):
            result = await original(*args)
            session._history = replace(original_history, current_state=changed)
            return result
        store.current_state = move
        with pytest.raises(CommitOutcomeUnknown):
            await session.check_current()
    else:
        # Enter the canonical evidence read with real registered ingestion history.
        from common_state_probe import installed_state_probe

        from incident_platform.experiments.common_runner import (
            InMemoryCommonAttemptLog,
            run_common_attempt,
        )
        config, env, _, store, _, _ = installed_state_probe()
        attempt = await run_common_attempt(config, env, InMemoryCommonAttemptLog())
        session = await DurableToolStateSession.recover(store, snapshot_id=attempt.initial_snapshot_id,
            target=attempt.record.final_basis.state, receipt_ids=attempt.state_receipt_ids)
        original_history = session.history
        original = store.evidence
        async def move(*args):
            result = await original(*args)
            session._history = replace(original_history, current_state=original_history.initial_state)
            return result
        store.evidence = move
        with pytest.raises(CommitOutcomeUnknown):
            await session.evidence_records()


async def test_missing_canonical_record_cannot_be_replaced_by_state_evidence_reference():
    from common_state_probe import installed_state_probe

    from incident_platform.experiments.common_runner import (
        InMemoryCommonAttemptLog,
        run_common_attempt,
    )

    config, env, adapter, store, _, _ = installed_state_probe()
    attempt = await run_common_attempt(config, env, InMemoryCommonAttemptLog())
    session = await DurableToolStateSession.recover(store, snapshot_id=attempt.initial_snapshot_id,
        target=attempt.record.final_basis.state, receipt_ids=attempt.state_receipt_ids)
    async def absent(*args):
        return None
    store.evidence = absent
    with pytest.raises(PersistenceError) as caught:
        await session.evidence_records()
    assert caught.value.code == "TOOL_EVIDENCE_UNAVAILABLE"
    assert len(adapter.received) == 2 and len(store.audit) == 1


@pytest.mark.parametrize("loss", ["unknown", "cancel", "before_dispatch", "cancel_before_dispatch"])
async def test_command_trace_reports_unknown_only_for_pending_actual_command(loss):
    from test_action_trace_runtime import new_session
    from trace_fixtures import trace_doc

    from incident_platform.experiments.tool_state import commit_observed_tool_delta
    from incident_platform.tracing.model import FinishedEvent

    store, session = await installed()
    reference, command = store.produce_context()
    if loss == "cancel_before_dispatch":
        async def before_dispatch(*args, **kwargs):
            raise asyncio.CancelledError("cancelled before any command")
        session.commit = before_dispatch
    elif loss == "before_dispatch":
        command = command.model_copy(update={"from_state_version": 999})
    else:
        store.loss = loss
    document = trace_doc(sealed=False)
    document.update(run_id=session.current_state.run_id, incident_id=session.current_state.incident_id)
    trace = new_session(document)
    with pytest.raises((Exception, asyncio.CancelledError)):
        await commit_observed_tool_delta(session, trace, command, receipt_id="original-command",
            artifact=reference, operation="dt_context", observation_receipt_id="produced-context")
    finishes = [e for e in trace.snapshot().events if isinstance(e, FinishedEvent)]
    if loss in ("before_dispatch", "cancel_before_dispatch"):
        assert session.pending_receipt is None and store.commands == 0
        assert all("COMMIT_OUTCOME_UNKNOWN" not in {d.code for d in e.details.diagnostics} for e in finishes)
    else:
        finish, = finishes
        codes = {d.code for d in finish.details.diagnostics}
        assert "COMMIT_OUTCOME_UNKNOWN" in codes
        assert ("CANCELLED" if loss == "cancel" else "OPERATION_ERROR") in codes
        assert session.pending_receipt == "original-command" and store.commands == 1
