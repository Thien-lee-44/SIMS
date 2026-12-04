"""Check the saved history of source refreshes with a test database connection."""

from contextlib import asynccontextmanager
from dataclasses import replace
from types import SimpleNamespace

import pytest
from test_refresh_digital_twin_and_sop import installed, run

from incident_platform.persistence import dependency_refresh_store as module
from incident_platform.persistence.dependency_refresh_records import DependencySelection
from incident_platform.persistence.dependency_refresh_store import (
    DependencyRefreshStore,
    RefreshParent,
)
from incident_platform.persistence.errors import CommitOutcomeUnknown
from incident_platform.state.binding import bind_incident_state


def refresh_store(monkeypatch, **options):
    from sqlalchemy.sql.dml import Insert

    env = installed(**options)
    rows = {"source_dependency_refreshes": {}, "source_dependency_refresh_events": {}}
    calls = []
    source_store = env.store.sources
    engine = SimpleNamespace()
    source_store.engine = engine
    parent = SimpleNamespace(engine=engine, reader_id="test-parent")
    link = RefreshParent(env.plan.before, env.plan.after, ("original-sop",))

    async def resolve(identity):
        if identity != "parent":
            raise ValueError("parent command was not found")
        return link

    parent.resolve = resolve

    async def known(connection, identity):
        return await source_store.receipt(identity)

    async def current(connection, run_id, incident_id, *, lock):
        assert lock and (run_id, incident_id) == (env.state.value.run_id, env.state.value.incident_id)
        return env.state.value

    async def verified(connection, identities, basis, *, position):
        calls.append((identities, basis, position))
        assert all(env.objects[i].basis == basis for i in identities)
        if position == "current":
            assert bind_incident_state(env.state.value) == basis
        return SimpleNamespace(receipt_ids=identities)

    source_store.load_verified_view_on = verified
    original_view = source_store.load_verified_view

    async def current_view(identities, basis, *, position):
        calls.append((identities, basis, position))
        return await original_view(identities, basis, position=position)

    source_store.load_verified_view = current_view

    class Connection:
        async def execute(self, statement):
            if isinstance(statement, Insert):
                values = statement.compile().params
                table = statement.table.name
                key = values["refresh_id"] if table.endswith("refreshes") else (values["refresh_id"], values["sequence"])
                if key in rows[table]:
                    raise ValueError("immutable key collision")
                if table.endswith("refreshes") and any(
                    (r["parent_reader_id"], r["parent_id"], r["original_sop_receipt_id"]) ==
                    (values["parent_reader_id"], values["parent_id"], values["original_sop_receipt_id"])
                    for r in rows[table].values()
                ):
                    raise ValueError("one actual closure per parent selection")
                rows[table][key] = dict(values)
                return None
            table = statement.get_final_froms()[0].name
            identity = statement._where_criteria[0].right.value
            values = [r for r in rows[table].values() if r["refresh_id"] == identity]
            values.sort(key=lambda r: r.get("sequence", 0))
            return SimpleNamespace(mappings=lambda: SimpleNamespace(
                one_or_none=lambda: values[0] if values else None, all=lambda: values))

    @asynccontextmanager
    async def transaction(actual):
        assert actual is engine
        yield Connection()

    monkeypatch.setattr(module, "read_observation", known)
    monkeypatch.setattr(module, "_current", current)
    monkeypatch.setattr(module, "write_transaction", transaction)
    monkeypatch.setattr(module, "read_transaction", transaction)
    subject = DependencyRefreshStore(source_store, parent=parent, service_id="refresh_service", profile=env.plan.profile)
    subject.current_state = env.store.current_state
    env.kernel.store = subject
    return SimpleNamespace(env=env, subject=subject, rows=rows, parent=parent, calls=calls,
                           )


async def test_saved_role_steps_match_their_write_records(monkeypatch):
    value = refresh_store(monkeypatch)
    result = await run(value.env)
    repeated = await value.env.kernel.inspect("refresh")
    assert result.history == repeated.history and value.env.calls == ["dt", "sop"]
    assert len(value.rows["source_dependency_refresh_events"]) == 5
    assert value.calls[-1][-1] == "current"


@pytest.mark.parametrize("fault", ["missing", "extra", "unrelated", "scope", "parent"])
async def test_source_read_history_rejects_missing_changed_or_unverified_sources(monkeypatch, fault):
    value = refresh_store(monkeypatch)
    args = {"parent_id": "parent", "original_sop_receipt_id": "original-sop", "sop_resource_id": "sop",
                "dependencies": value.env.plan.dependencies}
    if fault == "missing":
        args["dependencies"] = ()
    elif fault == "extra":
        args["dependencies"] *= 2
    elif fault == "unrelated":
        args["dependencies"] = (DependencySelection(receipt_id="absent", resource_id="dt"),)
    elif fault == "scope":
        args["dependencies"] = (DependencySelection(receipt_id="original-dt", resource_id="unrelated"),)
    else:
        args["parent_id"] = "missing_parent"
    with pytest.raises(ValueError):
        await value.subject.begin("refresh", **args)
    assert value.env.calls == [] and not value.rows["source_dependency_refreshes"]


@pytest.mark.parametrize("fault", ["checksum", "index", "receipt", "parent", "profile"])
async def test_role_recovery_rechecks_content_beyond_hashes(monkeypatch, fault):
    value = refresh_store(monkeypatch)
    await run(value.env)
    if fault == "checksum":
        value.rows["source_dependency_refresh_events"][("refresh", 0)]["storage_sha256"] = "0" * 64
    elif fault == "index":
        value.rows["source_dependency_refreshes"]["refresh"]["parent_id"] = "other"
    elif fault == "receipt":
        identity = next(k for k in value.env.objects if k.startswith("refresh-"))
        receipt = value.env.objects[identity]
        value.env.objects[identity] = replace(receipt, receipt_id="other")
    elif fault == "parent":
        async def other(identity):
            return RefreshParent(value.env.plan.before, value.env.plan.before, ("original-sop",))
        value.parent.resolve = other
    else:
        value.subject.profile.__dict__["profile_id"] = "changed"
    with pytest.raises((ValueError, module.PersistenceError)):
        await value.env.kernel.inspect("refresh")
    assert value.env.calls == ["dt", "sop"]


async def test_same_state_reuses_current_source_results_without_writing_history(monkeypatch):
    value = refresh_store(monkeypatch)
    value.env.state.value = value.env.before

    async def noop(identity):
        return RefreshParent(value.env.plan.before, value.env.plan.before, ("original-sop",))
    value.parent.resolve = noop
    view = await value.subject.verified_noop(parent_id="parent", original_sop_receipt_id="original-sop",
        sop_resource_id="sop", dependencies=value.env.plan.dependencies)
    assert view.receipt_ids == ("original-sop", "original-dt")
    assert value.env.calls == [] and not value.rows["source_dependency_refreshes"]


async def test_noop_cannot_skip_genuine_new_state_refresh(monkeypatch):
    value = refresh_store(monkeypatch)
    with pytest.raises(ValueError, match="new-State"):
        await value.subject.verified_noop(parent_id="parent", original_sop_receipt_id="original-sop",
            sop_resource_id="sop", dependencies=value.env.plan.dependencies)


async def test_missing_reserved_production_never_authorizes_retry(monkeypatch):
    value = refresh_store(monkeypatch)
    value.env.failure.kind, value.env.failure.at = "before", 1
    with pytest.raises(ValueError):
        await run(value.env)
    with pytest.raises(CommitOutcomeUnknown):
        await value.env.kernel.inspect("refresh")
    assert value.env.calls == ["dt"]


async def test_existing_actual_plan_is_reused_without_new_production(monkeypatch):
    value = refresh_store(monkeypatch)
    result = await run(value.env)
    repeated = await run(value.env)
    assert repeated.history == result.history and value.env.calls == ["dt", "sop"]


@pytest.mark.parametrize("fault", ["engine", "duplicate-parent", "original-family", "original-scope", "old-query"])
async def test_source_refresh_checks_installation_and_original_read(monkeypatch, fault):
    value = refresh_store(monkeypatch)
    if fault == "engine":
        with pytest.raises(ValueError, match="share"):
            DependencyRefreshStore(value.subject.sources,
                parent=SimpleNamespace(engine=object(), reader_id="other"),
                service_id="refresh_service", profile=value.subject.profile)
        return
    if fault == "duplicate-parent":
        async def repeated(identity):
            return RefreshParent(value.env.plan.before, value.env.plan.after, ("original-sop", "original-sop"))
        value.parent.resolve = repeated
    elif fault == "original-family":
        value.env.objects["original-sop"] = value.env.objects["original-dt"]
    elif fault == "original-scope":
        old = value.env.objects["original-sop"]
        value.env.objects["original-sop"] = replace(old, basis=value.env.plan.after)
    else:
        profile = value.subject.profile.model_dump(mode="json")
        profile["sources"]["digital_twin"][0]["query"]["max_nodes"] = 1
        changed = DependencyRefreshStore(value.subject.sources, parent=value.parent,
            service_id="refresh_service", profile=module.DependencyRefreshProfile.model_validate(profile))
        changed.current_state = value.subject.current_state
        value.env.kernel.store = changed
    with pytest.raises(ValueError):
        await run(value.env)
    assert value.env.calls == []


async def test_source_refresh_reads_the_parent_command_through_its_store(monkeypatch):
    from incident_platform.persistence.dependency_refresh_store import SourceToolParentReader

    env = installed()
    calls = []
    state_store = SimpleNamespace(engine=object())

    async def resolve(store, identity):
        calls.append((store, identity))
        return SimpleNamespace(receipt=SimpleNamespace(before=env.plan.before, after=env.plan.after),
                               production=env.objects["original-sop"])
    monkeypatch.setattr(module, "read_saved_tool_result", resolve)
    parent = await SourceToolParentReader(state_store).resolve("actual-command")
    assert calls == [(state_store, "actual-command")]
    assert parent.source_receipt_ids == ("original-sop",)


@pytest.mark.parametrize("present", [False, True])
async def test_state_version_check_uses_the_saved_state(monkeypatch, present):
    value = refresh_store(monkeypatch)

    async def current(run_id, incident_id):
        return value.env.state.value if present else None
    monkeypatch.setattr(module, "PostgresStore", lambda engine: SimpleNamespace(current_state=current))
    if present:
        assert await DependencyRefreshStore.current_state(value.subject, value.env.plan.after) == value.env.state.value
    else:
        with pytest.raises(ValueError, match="state changed since the source read"):
            await DependencyRefreshStore.current_state(value.subject, value.env.plan.after)


@pytest.mark.parametrize("fault", ["source-family", "selector", "not-complete"])
async def test_observation_match_requires_exact_material_not_only_an_id(monkeypatch, fault):
    value = refresh_store(monkeypatch)
    result = await run(value.env)
    reservation = result.history.reservations[0]
    actual = value.env.objects[reservation.receipt_id]
    if fault == "not-complete":
        from incident_platform.persistence.dependency_refresh_history import replay_refresh
        with pytest.raises(ValueError, match="caller history"):
            await value.subject.verified(replay_refresh(result.history.plan, ()))
        return
    if fault == "source-family":
        actual = replace(value.env.objects[result.history.results[-1].receipt_id], receipt_id=reservation.receipt_id)
    else:
        reservation = reservation.model_copy(update={"query": reservation.query.model_copy(update={"max_nodes": 1})})
    with pytest.raises(ValueError):
        value.subject.check_receipt(reservation, actual)


@pytest.mark.parametrize("fault", ["query", "sop", "dependencies"])
async def test_reserved_source_choice_cannot_expand_access_or_drop_required_sources(monkeypatch, fault):
    value = refresh_store(monkeypatch)
    result = await run(value.env)
    from incident_platform.persistence.dependency_refresh_history import replay_refresh
    if fault == "query":
        reserved = result.history.reservations[0]
        reserved = reserved.model_copy(update={"query": reserved.query.model_copy(update={"max_nodes": 1})})
        prefix = replay_refresh(result.history.plan, ())
    else:
        reserved = result.history.reservations[1]
        changed = reserved.evaluation.model_copy(update={"targets": ()} if fault == "sop" else {"dt_contexts": ()})
        reserved = reserved.model_copy(update={"evaluation": changed})
        prefix = replay_refresh(result.history.plan, result.history.events[:2])
    with pytest.raises(ValueError):
        await value.subject._check_selector(None, prefix, reserved)


async def test_current_permission_failure_blocks_joint_completion(monkeypatch):
    value = refresh_store(monkeypatch)
    original = value.subject.sources.load_verified_view

    async def denied(*args, **kwargs):
        raise ValueError("current source permission denied")
    value.subject.sources.load_verified_view = denied
    with pytest.raises(ValueError, match="permission"):
        await run(value.env)
    assert value.env.calls == ["dt"]
    value.subject.sources.load_verified_view = original
    result = await value.env.kernel.inspect("refresh")
    assert result.current_view is None and value.env.calls == ["dt"]


async def begin(value):
    return await value.subject.begin("refresh", parent_id="parent", original_sop_receipt_id="original-sop",
        sop_resource_id="sop", dependencies=value.env.plan.dependencies)


async def test_unfinished_source_read_cannot_supply_checked_map_and_procedure_data(monkeypatch):
    value = refresh_store(monkeypatch)
    history, created = await begin(value)
    assert created
    with pytest.raises(ValueError, match="incomplete"):
        await value.subject.verified(history)


async def test_parent_target_head_drift_rejects_before_creation(monkeypatch):
    value = refresh_store(monkeypatch)
    value.env.state.value = value.env.before
    with pytest.raises(ValueError, match="no longer"):
        await begin(value)
    assert not value.rows["source_dependency_refreshes"]


async def test_reservation_requires_actual_current_basis_even_after_plan_created(monkeypatch):
    probe = installed()
    sample = (await run(probe)).history.reservations[0]
    value = refresh_store(monkeypatch)
    history, _ = await begin(value)
    value.env.state.value = value.env.before
    with pytest.raises(ValueError, match="reservation is stale"):
        await value.subject.append(history, sample)
    assert not value.rows["source_dependency_refresh_events"]


async def test_old_progress_cannot_publish_a_duplicate_result(monkeypatch):
    value = refresh_store(monkeypatch)
    initial, _ = await begin(value)
    # Run is now a duplicate plan and must not start an unstarted remainder.
    assert (await run(value.env)).current_view is None
    assert value.env.calls == []
    probe = installed()
    reservation = (await run(probe)).history.reservations[0]
    await value.subject.append(initial, reservation)
    with pytest.raises(ValueError, match="Another request changed"):
        await value.subject.append(initial, reservation)


@pytest.mark.parametrize("field", ["state_version", "sequence"])
async def test_source_refresh_checks_indexes_against_saved_documents(monkeypatch, field):
    value = refresh_store(monkeypatch)
    await run(value.env)
    if field == "state_version":
        value.rows["source_dependency_refreshes"]["refresh"][field] += 1
    else:
        value.rows["source_dependency_refresh_events"][("refresh", 0)][field] = 99
    with pytest.raises(ValueError, match="index"):
        await value.env.kernel.inspect("refresh")


async def test_missing_source_refresh_history_fails_the_read(monkeypatch):
    value = refresh_store(monkeypatch)
    with pytest.raises(ValueError, match="refresh plan is missing"):
        await value.env.kernel.inspect("absent")


async def test_sop_profile_keeps_request_order_after_storage_sorts_targets(monkeypatch):
    from incident_platform.sop.evaluation import (
        load_sop_evaluation_json,
        sop_evaluation_json_bytes,
    )

    value = refresh_store(monkeypatch, multiple_steps=True)
    original = value.env.objects["original-sop"]
    assert [t.step_ref.step_id for t in original.artifact.input.targets] == ["step-z", "step-a"]
    stored = load_sop_evaluation_json(sop_evaluation_json_bytes(original.artifact))
    assert [t.step_ref.step_id for t in stored.input.targets] == ["step-a", "step-z"]
    value.env.objects["original-sop"] = replace(original, artifact=stored)
    result = await run(value.env)
    assert result.current_view is not None and value.env.calls == ["dt", "sop"]
    assert result.history.plan.profile.sources.sop[0].step_ids == ("step-z", "step-a")
