"""Real shared B3 lifecycle with explicit transactional storage doubles, not PG evidence."""

from dataclasses import replace
from types import SimpleNamespace

from neutral_matrix_fixtures import MatrixReplies, matrix
from neutral_terminal_probe import installed as single_installed
from sop_engine_fixtures import History

from incident_platform.experiments import benchmark_roles
from incident_platform.experiments.benchmark_plan import FrozenBenchmarkPlan
from incident_platform.experiments.benchmark_runner import RoleInstallation
from incident_platform.persistence import (
    five_role_producer,
    five_role_terminal,
    role_episode_producer,
    role_episode_store,
    role_tool_producer,
    role_tool_store,
    terminal_commands,
    terminal_sources,
)
from incident_platform.persistence.associations import AcceptedAuditArtifact, artifact_identity
from incident_platform.persistence.store import PostgresStore
from incident_platform.state.binding import bind_incident_state


def installed(monkeypatch):
    _config, environment, _adapter, store, observations, storage, assessor = single_installed(monkeypatch)
    matrix_plan, _ = matrix()
    config = matrix_plan.configs[-1]
    plan = FrozenBenchmarkPlan(policy_version=matrix_plan.policy_version, configs=(config,))
    adapter = MatrixReplies()
    store.engine.dialect = SimpleNamespace(name="postgresql", driver="asyncpg")
    transaction = terminal_commands.write_transaction
    current = terminal_commands._current
    version, known, original_reader = terminal_sources._version, terminal_sources._known, terminal_sources.state_source_reader

    async def reader(connection, state, *args):
        value = await original_reader(connection, state, *args)
        value._evidence = dict(value.records)
        return value

    async def receipt(connection, identity):
        return await store.receipt(identity)

    async def commit(connection, before, delta, receipt_id, transition, audit_matches):
        # The actual role command invokes its installed guard/transition; the
        # double supplies storage/CAS only, never an accepted model proposal.
        state = await store.current_state(before.run_id, before.incident_id)
        assert bind_incident_state(state) == before and connection.in_transaction()
        after, artifact = await transition(connection, state)
        result = await store.commit_delta(before, delta, receipt_id=receipt_id)
        assert result.after == bind_incident_state(after)
        if artifact is not None:
            reference = artifact_identity(artifact)[1]
            store.audit[receipt_id] = AcceptedAuditArtifact(result, artifact, reference)
            source = await storage.app.source_factory(after, ())
            source.reader.history = History(tuple(item.artifact for item in store.audit.values()))
        return result

    async def association(connection, value):
        accepted = await store.accepted_artifact(value.receipt_id)
        return accepted.artifact if accepted is not None else None

    for module in (role_episode_producer, role_episode_store, role_tool_producer,
                   role_tool_store, five_role_producer, five_role_terminal, benchmark_roles):
        for name in ("write_transaction", "read_transaction"):
            if hasattr(module, name):
                monkeypatch.setattr(module, name, transaction)
        for name, callback in (("_current", current), ("_version", version), ("_known", known),
                               ("state_source_reader", reader)):
            if hasattr(module, name):
                monkeypatch.setattr(module, name, callback)
        if hasattr(module, "_state"):
            monkeypatch.setattr(module, "_state", lambda value: value)
        if hasattr(module, "association_row"):
            monkeypatch.setattr(module, "association_row", association)
        if hasattr(module, "association_from_row"):
            monkeypatch.setattr(module, "association_from_row", lambda value: value)
    monkeypatch.setattr(PostgresStore, "_commit_on", staticmethod(commit))
    monkeypatch.setattr(PostgresStore, "_receipt", staticmethod(receipt))

    async def roles(context, session, trace):
        # Reuse the genuine canonical fixture reader/owned SOP factory. This
        # constructs no proof and dispatches no tool; production remains the role handler.
        app = await environment.common.state_application(context, session, trace)
        async def selected(connection, actual, contexts):
            assert connection.in_transaction()
            return await app.source_factory(actual, contexts)
        return RoleInstallation(observations, selected, "scripted-common-role-owner")

    return plan, replace(environment, common=replace(environment.common, adapter_factory=lambda: adapter),
                         roles=None, session_roles=roles), adapter, store, observations, storage, assessor
