"""Check source refresh, recovery and access in PostgreSQL."""

import asyncio
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import pytest_asyncio
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncTransaction
from test_raw_evidence_workflow import ProcedureSampleReplies

from incident_platform.contracts.map_check_codes import UNTRUSTED_DT_PERMISSION
from incident_platform.digital_twin.context import DtContextValidationError
from incident_platform.experiments.inputs.model_tool_settings import (
    build_model_tool_plan,
    installed_sources,
)
from incident_platform.experiments.inputs.tool_run_plan import SourceToolRunPlan
from incident_platform.experiments.runs.model_tool_setup import installed_environment
from incident_platform.experiments.runs.tool_run import execute_common_batch
from incident_platform.experiments.sources.refresh_state_sources import (
    DependencyRefreshKernel,
)
from incident_platform.experiments.storage.run_records import RUN_COMPLETED
from incident_platform.experiments.storage.tool_run_checkpoints import (
    CommonCheckpointStore,
)
from incident_platform.inference import FakeInferenceAdapter, FakeReply
from incident_platform.inference.model import (
    SETTING_NAMES,
    EffectiveSetting,
    SourceToolKind,
    ToolRequest,
)
from incident_platform.inference.transformers_tool_adapter import MODEL
from incident_platform.persistence.dependency_refresh_records import (
    DependencyRefreshProfile,
    DependencySelection,
)
from incident_platform.persistence.dependency_refresh_store import (
    DependencyRefreshStore,
    SourceToolParentReader,
    same,
)
from incident_platform.persistence.errors import CommitOutcomeUnknown, PersistenceError
from incident_platform.persistence.transaction import write_transaction
from incident_platform.state.binding import bind_incident_state
from incident_platform.tools.source_settings import state_source_profile

ROOT = Path(__file__).resolve().parents[2]


@pytest_asyncio.fixture
async def closure(database, tmp_path):
    plan, catalog = build_model_tool_plan(ROOT, "dependency-refresh-pg")
    plan = SourceToolRunPlan(policy_version=plan.policy_version, configs=(plan.configs[1],))

    class Scripted(ProcedureSampleReplies):
        def __init__(self):
            FakeInferenceAdapter.__init__(self, [FakeReply(completion_text="{}") for _ in range(3)], provider=MODEL.provider)
            self.invalid = False

        async def generate(self, request):
            reply = await super().generate(request)
            changes = {"resolved_model": MODEL, "effective_settings": tuple(
                EffectiveSetting(name=n, requested=request.settings.requested(n), effective=request.settings.requested(n),
                    status="not_requested" if request.settings.requested(n) is None else "applied", reason=None)
                for n in SETTING_NAMES)}
            if len(self.received) < 3:
                operation = "dt.retrieve" if len(self.received) == 1 else "sop.missing"
                changes["tool_requests"] = (ToolRequest(name="source." + operation, source_kind=SourceToolKind.INCIDENT,
                    arguments_json=json.dumps({"resource_id": "dt-location" if operation == "dt.retrieve" else "sop-main"})),)
            return reply.model_copy(update=changes)

    adapter = Scripted()
    env = installed_environment(root=ROOT, plan=plan, catalog=catalog, store=database.store,
                                python=Path("unused"), model_files=Path("unused"))
    apps = []
    original_factory = env.state_application

    async def application(*args):
        app = await original_factory(*args)
        apps.append(app)
        return app

    env = replace(env, adapter_factory=lambda: adapter, state_application=application)
    for case in installed_sources(ROOT):
        await env.store.register_source("test-procedure-" + case.sop.sop_id, case.sop_bytes)
    await env.store.register_source("test-campus-map", (ROOT / "digital_twin/seed/campus_buildings.json").read_bytes())
    result = await execute_common_batch(plan, env,
        checkpoint_store=CommonCheckpointStore(tmp_path / "authority", env), bundle_directory=tmp_path / "bundles")
    attempt = result.verified.attempts[0]
    assert attempt.record.execution_status == RUN_COMPLETED, attempt.record
    app = apps[0]
    update = app.tool_updates[-1]
    sources = app._observations
    original = await sources.receipt(update.original_receipt_id)
    dependencies = []
    for reference in original.artifact.input.dt_contexts:
        matches = [r for r in app._receipts.values() if r.reference == reference]
        assert len(matches) == 1
        dependencies.append(DependencySelection(receipt_id=matches[0].receipt_id, resource_id="dt-location"))
    assert dependencies  # This test is the verified joint-proof case, not an empty-DT path.
    current = await env.store.current_state(update.after.run_id, update.after.incident_id)
    selected = await app.source_factory(current, ())
    profile = DependencyRefreshProfile(schema_id="source_dependency_refresh_profile", profile_id="refresh_map_and_procedure",
        sources=state_source_profile(selected.evaluations, selected.queries))
    store = DependencyRefreshStore(sources, parent=SourceToolParentReader(env.store), service_id="source_refresh_service", profile=profile)
    kernel = DependencyRefreshKernel(store, sources=app.source_factory, clock=lambda: "2026-01-01T00:00:00.000000Z")
    arguments = {"parent_id": update.command_receipt_id, "original_sop_receipt_id": original.receipt_id,
                     "sop_resource_id": "sop-main", "dependencies": tuple(dependencies)}
    return SimpleNamespace(kernel=kernel, refresh_store=store, arguments=arguments, env=env, app=app,
                           original=original, before=current, calls=len(adapter.received), adapter=adapter)


async def test_digital_twin_and_sop_refresh_keeps_missing_items_on_restart(closure):
    result = await closure.kernel.run("refresh", **closure.arguments)
    assert result.saved_read_count == 2 and result.current_view is not None
    updated_receipt = await closure.refresh_store.sources.receipt(result.history.results[-1].receipt_id)
    assert updated_receipt.basis == bind_incident_state(closure.before) != closure.original.basis
    assert updated_receipt.artifact.input.dt_contexts
    # The actual existing application factory supplies links to prior missing items.
    assert any(item.kind == "existing" for item in updated_receipt.artifact.input.item_bindings)
    assert (await closure.env.store.current_state(updated_receipt.basis.run_id, updated_receipt.basis.incident_id)) == closure.before
    renewed = DependencyRefreshStore(closure.refresh_store.sources, parent=SourceToolParentReader(closure.env.store),
        service_id="source_refresh_service", profile=closure.refresh_store.profile)
    restart = DependencyRefreshKernel(renewed, sources=closure.app.source_factory, clock=lambda: "2026-01-01T00:00:00.000000Z")
    repeated = await restart.run("refresh", **closure.arguments)
    assert repeated.history == result.history and len(closure.adapter.received) == closure.calls
    assert result.verification_read_count is None


async def test_refresh_rejects_missing_extra_or_unrelated_parent(closure: SimpleNamespace) -> None:
    with pytest.raises(ValueError, match="sources used by the run, in order"):
        await closure.kernel.run("missing", **{**closure.arguments, "dependencies": ()})
    with pytest.raises((ValueError, PersistenceError)):
        await closure.kernel.run("absent-parent", **{**closure.arguments, "parent_id": "different_run"})
    with pytest.raises(ValueError):
        await closure.kernel.run("extra", **{**closure.arguments, "dependencies": closure.arguments["dependencies"] * 2})


async def test_real_concurrent_same_selection_produces_only_one_closure(closure):
    results = await asyncio.gather(*(closure.kernel.run("refresh", **closure.arguments) for _ in range(2)), return_exceptions=True)
    completed = [r for r in results if not isinstance(r, BaseException) and r.current_view is not None]
    assert completed
    actual = await closure.kernel.inspect("refresh")
    assert len(actual.history.reservations) == 2 and actual.saved_read_count == 2
    with pytest.raises(PersistenceError):
        await closure.kernel.run("reset-identity", **closure.arguments)


@pytest.mark.parametrize("cancel", [False, True])
async def test_real_lost_source_ack_resolves_without_dispatching_remainder(closure, monkeypatch, cancel):
    original = closure.refresh_store.sources.observe_dt
    calls = []

    async def lost(*args):
        calls.append(args[0])
        await original(*args)
        if cancel:
            raise asyncio.CancelledError()
        raise CommitOutcomeUnknown()

    monkeypatch.setattr(closure.refresh_store.sources, "observe_dt", lost)
    with pytest.raises(asyncio.CancelledError if cancel else CommitOutcomeUnknown):
        await closure.kernel.run("refresh", **closure.arguments)
    recovered = await closure.kernel.inspect("refresh")
    assert recovered.saved_read_count == 1 and recovered.current_view is None
    assert recovered.history.results[0].duration_ms is None and len(calls) == 1
    repeated = await closure.kernel.run("refresh", **closure.arguments)
    assert repeated.current_view is None and len(calls) == 1


async def test_lost_refresh_reservation_reply_does_not_allow_another_call(closure, monkeypatch):
    original = AsyncTransaction.commit
    fired = False

    async def lost(transaction):
        nonlocal fired
        await original(transaction)
        if not fired:
            fired = True
            raise OSError("synthetic acknowledgement lost")

    monkeypatch.setattr(AsyncTransaction, "commit", lost)
    with pytest.raises(CommitOutcomeUnknown):
        await closure.kernel.run("refresh", **closure.arguments)
    result = await closure.kernel.inspect("refresh")
    assert result.current_view is None and result.saved_read_count == 0
    assert result.history.reservations == ()


async def test_source_read_history_only_appends_and_keeps_the_parent(closure):
    result = await closure.kernel.run("refresh", **closure.arguments)
    for table in ("source_dependency_refreshes", "source_dependency_refresh_events"):
        with pytest.raises(PersistenceError):
            async with write_transaction(closure.env.store.engine) as connection:
                await connection.execute(text(f"DELETE FROM {table}"))
    old = await closure.refresh_store.sources.receipt(closure.original.receipt_id)
    assert same(old.artifact, closure.original.artifact)
    assert result.history.plan.before == closure.original.basis


async def test_real_current_permission_denial_keeps_old_proof_and_blocks_refresh(closure, monkeypatch):
    policy = closure.refresh_store.sources._dt.policy
    authorize = policy.authorize
    current_basis = bind_incident_state(closure.before)
    monkeypatch.setattr(policy, "authorize", lambda query:
        None if query.state == current_basis else authorize(query))
    with pytest.raises(DtContextValidationError) as rejected:
        await closure.kernel.run("refresh", **closure.arguments)
    assert [item.code for item in rejected.value.violations] == [UNTRUSTED_DT_PERMISSION]
    history = await closure.refresh_store.history("refresh")
    assert history.read_without_result is not None and not history.results
    assert history.interrupted and not history.completed
    assert history.events[-1].observation.failure == "source_error"
    with pytest.raises(CommitOutcomeUnknown):
        await closure.kernel.inspect("refresh")
    assert await closure.refresh_store.sources.receipt(history.read_without_result.receipt_id) is None
    assert same((await closure.refresh_store.sources.receipt(closure.original.receipt_id)).artifact,
                closure.original.artifact)
