"""Transaction doubles around actual terminal CAS/source owners; not PostgreSQL evidence."""

from contextlib import asynccontextmanager
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

from common_state_probe import installed_state_probe
from sqlalchemy.sql.dml import Insert, Update
from test_neutral_benchmark import NeutralEngineeringReplies, selected_config

from incident_platform.experiments import common_terminal
from incident_platform.experiments.benchmark_runner import BenchmarkEnvironment
from incident_platform.output.common_acceptance import CommonAcceptanceBinding
from incident_platform.persistence import terminal_commands, terminal_sources
from incident_platform.persistence.records import document_bytes, storage_digest
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.terminal import load_terminal_delta
from incident_platform.state.terminal_transition import apply_terminal_delta
from incident_platform.state.transition import apply_state_delta


def installed(monkeypatch):
    config, _ = selected_config("B2")
    _, environment, _old_adapter, store, observations, assessor = installed_state_probe()
    adapter = NeutralEngineeringReplies()
    engine = SimpleNamespace(sync_engine=object())
    store.engine = observations.engine = engine
    observations._resolver = object()
    storage = SimpleNamespace(rows={}, terminal={}, inside=False, commits=0, rollbacks=0, lost=False, app=None)
    factory = environment.state_application

    class NeverCalled:
        async def assess(self, claims):
            raise AssertionError("original neutral verifier must execute once, not legacy assessor")

    async def application(context, session, trace):
        app = await factory(context, session, trace)
        app._acceptance = CommonAcceptanceBinding(config.common_factors.acceptance,
            config.common_factors.acceptance.assessor, NeverCalled(), app._acceptance.sources)
        storage.app = app
        return app

    class Result:
        def __init__(self, rows): self.rows = rows
        def mappings(self): return self
        def one_or_none(self):
            assert len(self.rows) <= 1
            return self.rows[0] if self.rows else None
        def one(self):
            assert len(self.rows) == 1, self.rows
            return self.rows[0]
        def all(self): return self.rows
        def first(self): return self.rows[0] if self.rows else None

    def execute(statement):
        if isinstance(statement, Insert):
            storage.rows.setdefault(statement.table.name, []).append(statement.compile().params)
            return Result([])
        if isinstance(statement, Update):
            assert statement.table.name == "incident_heads"
            delta = load_terminal_delta(storage.rows["state_deltas"][-1]["document"])
            key = delta.run_id, delta.incident_id
            active = storage.terminal.get(key, store.states.get(key))
            if active is None or active.state_version != delta.from_state_version:
                return SimpleNamespace(rowcount=0)
            storage.terminal[key] = apply_terminal_delta(active, delta)
            return SimpleNamespace(rowcount=1)
        table = statement.get_final_froms()[0].name
        rows = list(storage.rows.get(table, []))
        if table == "state_versions":
            for snapshot in store.snapshots.values():
                state = snapshot.state
                states = [state]
                for receipt in store.receipts.values():
                    if receipt.before.run_id == state.run_id and receipt.before.incident_id == state.incident_id:
                        state = apply_state_delta(state, receipt.delta)
                        states.append(state)
                rows.extend({"run_id": state.run_id, "incident_id": state.incident_id, "state_version": state.state_version,
                    "state_hash": bind_incident_state(state).state_hash.value, "document": document_bytes(state),
                    "storage_sha256": storage_digest(document_bytes(state))} for state in states)
        for name, value in statement.compile().params.items():
            if name.endswith("_1"):
                key = name[:-2]
                rows = [row for row in rows if row.get(key) == value]
        return Result(rows)

    class Sync:
        engine = store.engine.sync_engine
        def in_transaction(self): return storage.inside
        def execute(self, statement): return execute(statement)

    class Connection:
        engine = store.engine
        def in_transaction(self): return storage.inside
        async def execute(self, statement): return execute(statement)
        async def run_sync(self, function, *args): return function(Sync(), *args)

    @asynccontextmanager
    async def transaction(actual):
        assert actual is engine and not storage.inside
        prior = deepcopy((storage.rows, storage.terminal))
        storage.inside = True
        try:
            yield Connection()
        except BaseException:
            storage.rows, storage.terminal = prior
            storage.rollbacks += 1
            raise
        else:
            storage.commits += 1
            if storage.lost:
                storage.lost = False
                from incident_platform.persistence import CommitOutcomeUnknown
                raise CommitOutcomeUnknown()
        finally:
            storage.inside = False

    async def current(connection, run_id, incident_id, *, lock):
        return storage.terminal.get((run_id, incident_id)) or await store.current_state(run_id, incident_id)

    async def version(connection, basis): return await store.state_at(basis)
    async def known(connection, identity): return await observations.receipt(identity)
    async def reader(connection, state, *args): return (await storage.app.source_factory(state, ())).reader
    async def view(connection, ids, basis, *, position):
        assert connection.engine is engine and connection.in_transaction()
        return await observations.load_verified_view(ids, basis, position=position)
    observations.load_verified_view_on = view
    for module in (terminal_commands, common_terminal):
        monkeypatch.setattr(module, "write_transaction", transaction)
        monkeypatch.setattr(module, "read_transaction", transaction)
    monkeypatch.setattr(terminal_commands, "_current", current)
    for module in (terminal_sources, common_terminal):
        monkeypatch.setattr(module, "_version", version)
        monkeypatch.setattr(module, "_state", lambda state: state)
        monkeypatch.setattr(module, "_known", known)
    monkeypatch.setattr(terminal_sources, "state_source_reader", reader)

    async def no_roles(context):
        raise AssertionError("B2 does not instantiate role episodes")
    env = replace(environment, adapter_factory=lambda: adapter, state_application=application)
    return config, BenchmarkEnvironment(env, no_roles, observations), adapter, store, observations, storage, assessor
