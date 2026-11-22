"""Original history joins using scripted producers and transaction doubles, not PG evidence."""

import asyncio
import json
from copy import deepcopy
from dataclasses import replace

import pytest
from neutral_terminal_probe import installed
from test_neutral_benchmark import selected_config

from incident_platform.experiments import benchmark_history
from incident_platform.experiments.benchmark_execution import OwnedBenchmarkProducer
from incident_platform.experiments.benchmark_history import (
    BenchmarkHistoryUnavailable,
    verify_owned_benchmark_history,
)
from incident_platform.experiments.benchmark_plan import FrozenBenchmarkPlan
from incident_platform.persistence import terminal_commands
from incident_platform.persistence.errors import PersistenceError
from incident_platform.persistence.records import RetainedArtifact, storage_digest
from incident_platform.state.replay import StateReplayError


async def forbidden(*args, **kwargs):
    raise AssertionError("historical consumer attempted execution, production, or current approval")


async def attach_read_storage(monkeypatch, store, storage):
    """Only SQL source lookup is doubled; original bytes come from the installed reader."""
    state = next(iter(store.states.values()))
    source = (await storage.app.source_factory(state, ())).reader
    registered = dict(source.sops)

    async def read(connection, family, identity, version):
        assert connection.in_transaction() and family == "sop_definition"
        raw = registered.get((identity, version))
        return None if raw is None else RetainedArtifact(identity, None, family, "1.0.0", raw, storage_digest(raw))

    monkeypatch.setattr(benchmark_history, "read_transaction", terminal_commands.read_transaction)
    monkeypatch.setattr(benchmark_history, "registered_source", read)
    return registered


async def test_original_b2_history_is_read_only_and_rejects_owner_substitution(monkeypatch, tmp_path):
    config, environment, adapter, store, sources, storage, assessor = installed(monkeypatch)
    plan = FrozenBenchmarkPlan(policy_version="neutral-owned-matrix-r1", configs=(config,))
    producer = OwnedBenchmarkProducer(plan, environment, authority_directory=tmp_path / "authority",
        bundle_directory=tmp_path / "bundles", owner_id="synthetic-common-owner")
    head = await producer.execute()
    registered = await attach_read_storage(monkeypatch, store, storage)
    attempt, = head.verified.attempts
    original_rows = deepcopy(storage.rows)
    original_files = {p: p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    monkeypatch.setattr(adapter, "generate", forbidden)
    monkeypatch.setattr(sources, "observe_sop", forbidden)
    monkeypatch.setattr(sources, "load_verified_view", forbidden)
    monkeypatch.setattr(sources, "load_verified_view_on", forbidden, raising=False)
    monkeypatch.setattr(store, "commit_delta", forbidden)
    monkeypatch.setattr(producer._checkpoints, "commit", forbidden)

    async def verify(**edits):
        kwargs = {"expected_plan": plan, "checkpoints": producer._checkpoints, "state": store,
            "sources": sources, "owner_id": "synthetic-common-owner", "roles": {}}
        kwargs.update(edits)
        return await verify_owned_benchmark_history(head.directory, **kwargs)

    result = await verify()
    assert result.checked_attempt_ids == tuple(a.record.run_id for a in head.verified.attempts)
    assert result.pending_run_id is None and result.offline_assessments == 0
    assert result.inspected.content == head.verified.content
    assert len(adapter.received) == 3 and assessor.calls == 0
    assert storage.rows == original_rows
    assert {p: p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()} == original_files
    with pytest.raises(PersistenceError):
        await verify(owner_id="foreign-owner")
    identity = next(iter(sources.records))
    original = sources.records[identity]
    sources.records[identity] = replace(original, basis=original.basis.model_copy(update={"run_id": "foreign"}))
    with pytest.raises(PersistenceError) as rejection:
        await verify()
    assert rejection.value.code == "TOOL_COMMIT_NOT_OWNED"
    sources.records[identity] = original
    key = next(iter(registered))
    raw = registered.pop(key)
    with pytest.raises(PersistenceError, match="source bytes"):
        await verify()
    registered[key] = raw
    receipt_id = next(iter(store.receipts))
    original_receipts = dict(store.receipts)
    store.receipts.pop(receipt_id)
    try:
        with pytest.raises(StateReplayError) as gap:
            await verify()
        assert "STATE_VERSION_GAP" in {v.code for v in gap.value.violations}
    finally:
        store.receipts.clear()
        store.receipts.update(original_receipts)
    assert (await verify()).checked_attempt_ids == result.checked_attempt_ids

    # A genuine owner read that changes its installation cannot return a result.
    original_receipt = sources.receipt
    original_engine = sources.engine
    async def drift(identity):
        value = await original_receipt(identity)
        sources.engine = object()
        return value
    monkeypatch.setattr(sources, "receipt", drift)
    try:
        with pytest.raises(PersistenceError) as changed:
            await verify()
        assert changed.value.code == "BENCHMARK_HISTORY_MISMATCH"
    finally:
        sources.engine = original_engine
        monkeypatch.setattr(sources, "receipt", original_receipt)

    # Cancellation is propagated by identity, without reconciliation or a result.
    cancellation = asyncio.CancelledError("historical read cancelled")
    async def cancel(identity):
        raise cancellation
    monkeypatch.setattr(sources, "receipt", cancel)
    try:
        with pytest.raises(asyncio.CancelledError) as interrupted:
            await verify()
        assert interrupted.value is cancellation
    finally:
        monkeypatch.setattr(sources, "receipt", original_receipt)
    assert storage.rows == original_rows
    assert {p: p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()} == original_files
    assert len(adapter.received) == 3 and assessor.calls == 0

    # Installed-owner disappearance, substitution and movement are not imports
    # that this consumer may bless. Only the read result is fault-injected.
    latest = producer._checkpoints.latest
    async def no_checkpoint(plan):
        return None
    with monkeypatch.context() as patch:
        patch.setattr(producer._checkpoints, "latest", no_checkpoint)
        with pytest.raises(BenchmarkHistoryUnavailable, match="checkpoint authority"):
            await verify()
    async def different_bundle(plan):
        actual = await latest(plan)
        return replace(actual, verified=replace(actual.verified, content={}))
    with monkeypatch.context() as patch:
        patch.setattr(producer._checkpoints, "latest", different_bundle)
        with pytest.raises(PersistenceError, match="latest independently owned"):
            await verify()
    original_root = producer._checkpoints._root
    async def changed_installation(plan):
        actual = await latest(plan)
        producer._checkpoints._root = original_root / "substituted"
        return actual
    with monkeypatch.context() as patch:
        patch.setattr(producer._checkpoints, "latest", changed_installation)
        try:
            with pytest.raises(PersistenceError, match="installed historical owners"):
                await verify()
        finally:
            producer._checkpoints._root = original_root
    reads = 0
    async def moved_checkpoint(plan):
        nonlocal reads
        reads += 1
        actual = await latest(plan)
        return actual if reads == 1 else replace(actual, manifest_sha256="0" * 64)
    with monkeypatch.context() as patch:
        patch.setattr(producer._checkpoints, "latest", moved_checkpoint)
        with pytest.raises(PersistenceError, match="checkpoint changed"):
            await verify()
    assert reads == 2

    outcomes = storage.rows["terminal_outcomes"]
    storage.rows["terminal_outcomes"] = []
    try:
        with pytest.raises(PersistenceError, match="original command/outcome"):
            await verify()
    finally:
        storage.rows["terminal_outcomes"] = outcomes

    # Direct helper negatives isolate exact original owner joins; model_copy is
    # intentional here, not a replacement for public exact artifact readers.
    guard = lambda: None
    with pytest.raises(BenchmarkHistoryUnavailable, match="active State"):
        await benchmark_history._state_history(replace(attempt, active_history=None), config, store, guard)
    for recovery, message in (
        (attempt.recovery.model_copy(update={"state_receipt_ids": ()}), "inventory is incomplete"),
        (attempt.recovery.model_copy(update={"canonical_evidence": ()}), "evidence inventory"),
    ):
        with pytest.raises(PersistenceError, match=message):
            await benchmark_history._state_history(replace(attempt, recovery=recovery), config, store, guard)
    changed_active = attempt.active_history.model_copy(update={"deltas": ()})
    with pytest.raises(PersistenceError, match="retained active State"):
        await benchmark_history._state_history(replace(attempt, active_history=changed_active), config, store, guard)
    no_initial = config.model_copy(update={"configuration_specific":
        config.configuration_specific.model_copy(update={"initial_state_declarations": None})})
    with pytest.raises(PersistenceError, match="frozen declarations"):
        await benchmark_history._state_history(attempt, no_initial, store, guard)
    original_state_receipt = store.receipt
    async def wrong_receipt(identity):
        value = await original_state_receipt(identity)
        return replace(value, receipt_id="foreign-receipt")
    with monkeypatch.context() as patch:
        patch.setattr(store, "receipt", wrong_receipt)
        with pytest.raises(PersistenceError, match="actual delta"):
            await benchmark_history._state_history(attempt, config, store, guard)
    async def absent_evidence(*args):
        return None
    with monkeypatch.context() as patch:
        patch.setattr(store, "evidence", absent_evidence)
        with pytest.raises(PersistenceError, match="evidence document"):
            await benchmark_history._state_history(attempt, config, store, guard)

    # JSON booleans and numbers are distinct original evidence, despite Python
    # mapping equality. State references alone cannot detect this substitution.
    from incident_platform.evidence.loader import dump_evidence, parse_evidence
    first = deepcopy(attempt.recovery.canonical_evidence[0])
    first["payload"]["typed-sentinel"] = True
    wrong = deepcopy(first)
    wrong["payload"]["typed-sentinel"] = 1
    assert first == wrong
    original_evidence = store.evidence
    async def substituted_evidence(run_id, evidence_id):
        value = await original_evidence(run_id, evidence_id)
        return replace(value, record=parse_evidence(wrong)) if evidence_id == first["evidence_id"] else value
    altered = replace(attempt, recovery=attempt.recovery.model_copy(update={"canonical_evidence":
        (dump_evidence(parse_evidence(first)), *attempt.recovery.canonical_evidence[1:])}))
    with monkeypatch.context() as patch:
        patch.setattr(store, "evidence", substituted_evidence)
        with pytest.raises(PersistenceError, match="evidence document"):
            await benchmark_history._state_history(altered, config, store, guard)

    async def source_check(value):
        await benchmark_history._source_history(value, sources, store, guard)
    for changed, message in (
        (None, "absent or foreign"),
        (replace(original, reference=original.reference.model_copy(update={"evaluation_id": "foreign"})),
         "recorded reference/basis"),
    ):
        with monkeypatch.context() as patch:
            async def selected_receipt(receipt_id, selected=changed):
                return selected if receipt_id == identity else await original_receipt(receipt_id)
            patch.setattr(sources, "receipt", selected_receipt)
            with pytest.raises(PersistenceError, match=message):
                await source_check(attempt)
    with pytest.raises(PersistenceError, match="no exact original production"):
        await source_check(replace(attempt, recovery=attempt.recovery.model_copy(
            update={"observation_receipt_ids": ()})))
    updates = attempt.execution.tool_updates
    assert updates and updates[0].refresh_receipt_id is not None
    for update, message in (
        (updates[0].model_copy(update={"original_receipt_id": "foreign"}), "exact tool/receipt"),
        (updates[0].model_copy(update={"refresh_receipt_id": updates[0].original_receipt_id}), "distinct original production"),
        (updates[0].model_copy(update={"after": updates[0].before}), "actual owned command"),
    ):
        changed_execution = attempt.execution.model_copy(update={"tool_updates": (update, *updates[1:])})
        with pytest.raises(PersistenceError, match=message):
            await source_check(replace(attempt, execution=changed_execution))
    with pytest.raises(PersistenceError, match="original compound operations"):
        await source_check(replace(attempt, recovery=attempt.recovery.model_copy(update={
            "observation_receipt_ids": (*attempt.recovery.observation_receipt_ids, identity)})))

    # A well-formed DT selector without an independently registered source is not
    # authority. This is intentionally a negative synthetic lookup, not a DT run.
    from incident_platform.experiments.source_material import SourceMaterial
    dt = SourceMaterial(family="dt_snapshot", document="{}", selector_json=json.dumps({
        "schema_id": "dt_snapshot", "schema_version": "1.0.0",
        "dt_snapshot_id": "unregistered", "dt_snapshot_version": "r1",
        "artifact_hash": {"value": "0" * 64, "hash_algorithm": "sha-256",
            "canonicalization_id": "plan04-jcs-rfc8785-v1", "projection_id": "dt-snapshot-document-r1"}}))
    async def no_dt_source(connection, family, identity, version):
        assert connection.in_transaction()
        assert (family, identity, version) == ("dt_snapshot", "unregistered", "r1")
    with monkeypatch.context() as patch:
        patch.setattr(benchmark_history, "registered_source", no_dt_source)
        with pytest.raises(PersistenceError, match="registered source"):
            await source_check(replace(attempt, recovery=attempt.recovery.model_copy(update={"source_material": (dt,)})))


async def test_raw_owner_gap_rejects_before_checkpoint_or_state_access():
    config, _ = selected_config()
    plan = FrozenBenchmarkPlan(policy_version="neutral-owned-matrix-r1", configs=(config,))
    class Tripwire:
        def __getattr__(self, name):
            raise AssertionError("B1 accessed a State/checkpoint owner")
    with pytest.raises(BenchmarkHistoryUnavailable, match="B1 historical"):
        await verify_owned_benchmark_history(None, expected_plan=plan, checkpoints=Tripwire(),
            state=Tripwire(), sources=Tripwire(), owner_id="none", roles={})


async def test_pending_terminal_stays_pending_despite_late_commit_receipt(monkeypatch, tmp_path):
    from incident_platform.persistence.errors import CommitOutcomeUnknown
    config, environment, adapter, store, _sources, storage, _ = installed(monkeypatch)
    plan = FrozenBenchmarkPlan(policy_version="neutral-owned-matrix-r1", configs=(config,))
    producer = OwnedBenchmarkProducer(plan, environment, authority_directory=tmp_path / "authority",
        bundle_directory=tmp_path / "bundles", owner_id="synthetic-common-owner")
    finish = terminal_commands.TerminalCommandStore._finish
    async def lose(commands, request):
        storage.lost = True
        return await finish(commands, request)
    monkeypatch.setattr(terminal_commands.TerminalCommandStore, "_finish", lose)
    with pytest.raises(CommitOutcomeUnknown):
        await producer.execute()
    head = await producer.inspect()
    assert head.verified.manifest.in_flight is not None and storage.rows["terminal_outbox"]
    monkeypatch.setattr(adapter, "generate", forbidden)
    # Pending original checkpoint retention performs no database reconciliation.
    class NoRead:
        engine = store.engine
        def __getattr__(self, name):
            raise AssertionError("pending history attempted a source/State read")
    result = await verify_owned_benchmark_history(head.directory, expected_plan=plan,
        checkpoints=producer._checkpoints, state=NoRead(), sources=NoRead(),
        owner_id="synthetic-common-owner", roles={})
    assert result.checked_attempt_ids == ()
    assert result.pending_run_id == head.verified.manifest.in_flight.reservation.run_id
    assert result.inspected.manifest.in_flight.terminal_actions[0].outcome is None
    assert len(adapter.received) == 3


async def test_original_b3_journal_and_terminal_are_not_imported_authority(monkeypatch, tmp_path):
    from neutral_role_benchmark_probe import installed as installed_roles

    from incident_platform.experiments import benchmark_runner
    from incident_platform.experiments.benchmark_roles import BenchmarkRoleProducer

    captured = []
    class RetainedProducer(BenchmarkRoleProducer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            captured.append(self)
    monkeypatch.setattr(benchmark_runner, "BenchmarkRoleProducer", RetainedProducer)
    plan, environment, adapter, store, sources, storage, assessor = installed_roles(monkeypatch)
    owner = OwnedBenchmarkProducer(plan, environment, authority_directory=tmp_path / "authority",
        bundle_directory=tmp_path / "bundles", owner_id="scripted-common-owner")
    head = await owner.execute()
    await attach_read_storage(monkeypatch, store, storage)
    attempt, = head.verified.attempts
    roles = {attempt.record.run_id: captured[0]}
    monkeypatch.setattr(adapter, "generate", forbidden)
    monkeypatch.setattr(sources, "load_verified_view", forbidden)
    monkeypatch.setattr(sources, "load_verified_view_on", forbidden, raising=False)
    monkeypatch.setattr(sources, "observe_sop", forbidden)
    monkeypatch.setattr(store, "commit_delta", forbidden)
    rows = deepcopy(storage.rows)
    result = await verify_owned_benchmark_history(head.directory, expected_plan=plan,
        checkpoints=owner._checkpoints, state=store, sources=sources,
        owner_id="scripted-common-owner", roles=roles)
    assert result.checked_attempt_ids == (attempt.record.run_id,)
    assert storage.rows == rows and len(adapter.received) == 6 and assessor.calls == 0
    with pytest.raises(BenchmarkHistoryUnavailable, match="role producer"):
        await verify_owned_benchmark_history(head.directory, expected_plan=plan,
            checkpoints=owner._checkpoints, state=store, sources=sources,
            owner_id="scripted-common-owner", roles={})
    # Remove a real owner journal row, rather than changing only imported hashes.
    removed = storage.rows["role_episode_events"].pop()
    with pytest.raises(PersistenceError, match="journal"):
        await verify_owned_benchmark_history(head.directory, expected_plan=plan,
            checkpoints=owner._checkpoints, state=store, sources=sources,
            owner_id="scripted-common-owner", roles=roles)
    storage.rows["role_episode_events"].append(removed)

    outcomes = storage.rows["terminal_outcomes"]
    storage.rows["terminal_outcomes"] = []
    try:
        with pytest.raises(PersistenceError, match="original role completion"):
            await verify_owned_benchmark_history(head.directory, expected_plan=plan,
                checkpoints=owner._checkpoints, state=store, sources=sources,
                owner_id="scripted-common-owner", roles=roles)
    finally:
        storage.rows["terminal_outcomes"] = outcomes

    original_load = captured[0]._store.load
    original_owner_id = captured[0]._store.owner_id
    async def changed_role_owner(*args, **kwargs):
        history = await original_load(*args, **kwargs)
        captured[0]._store.owner_id = "substituted-owner"
        return history
    with monkeypatch.context() as patch:
        patch.setattr(captured[0]._store, "load", changed_role_owner)
        try:
            with pytest.raises(PersistenceError, match="original role owner changed"):
                await verify_owned_benchmark_history(head.directory, expected_plan=plan,
                    checkpoints=owner._checkpoints, state=store, sources=sources,
                    owner_id="scripted-common-owner", roles=roles)
        finally:
            captured[0]._store.owner_id = original_owner_id

    guard = lambda: None
    with pytest.raises(PersistenceError, match="single-agent"):
        await benchmark_history._role_history(attempt, selected_config("B2")[0], captured[0], sources, guard)
    with pytest.raises(PersistenceError, match="installed sources/profile"):
        await benchmark_history._role_history(attempt, plan.configs[0], captured[0], object(), guard)
    altered = replace(attempt, execution=attempt.execution.model_copy(update={"run_id": "foreign"}))
    with pytest.raises(PersistenceError, match="owned role journal"):
        await benchmark_history._role_history(altered, plan.configs[0], captured[0], sources, guard)
    from incident_platform.persistence.role_tool_records import SourceToolReserved
    altered = replace(attempt, execution=attempt.execution.model_copy(update={"role_events": tuple(
        event for event in attempt.execution.role_events if not isinstance(event.observation, SourceToolReserved))}))
    with pytest.raises(PersistenceError, match="lacks source reservation"):
        await benchmark_history._source_history(altered, sources, store, guard)
    altered = replace(attempt, recovery=attempt.recovery.model_copy(update={"observation_receipt_ids":
        (*attempt.recovery.observation_receipt_ids, attempt.recovery.observation_receipt_ids[0])}))
    with pytest.raises(PersistenceError, match="original role journal"):
        await benchmark_history._source_history(altered, sources, store, guard)
