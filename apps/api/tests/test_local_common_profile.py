"""Pure profile/permission and scripted raw execution checks. No DB/model connection."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from test_common_runner import EngineeringReplies

from incident_platform.experiments.local_common_cli import (
    MAX_CALLS,
    DispatchBudget,
    _deadline,
    operate,
    prepare,
)
from incident_platform.experiments.local_common_environment import installed_environment
from incident_platform.experiments.local_common_profile import frozen_plan
from incident_platform.inference.port import InferenceRequestError
from incident_platform.persistence.store import PostgresStore

ROOT = Path(__file__).resolve().parents[3]


async def test_scripted_local_provider_requires_explicit_profile_identity():
    from test_inference_port import make_request

    from incident_platform.experiments.local_common_profile import LIMITS
    from incident_platform.inference import FakeInferenceAdapter, FakeReply
    from incident_platform.inference.local_tool_transformers import MODEL
    from incident_platform.inference.port import InferencePort

    request = make_request().model_copy(update={"model": MODEL})
    wrong = FakeInferenceAdapter([FakeReply(completion_text="{}")])
    rejected = await InferencePort(wrong, limits=LIMITS).invoke(request)
    assert rejected.error.code == "PROVIDER_MISMATCH"
    assert not rejected.adapter_invoked and not wrong.received

    scripted = FakeInferenceAdapter(
        [FakeReply(completion_text="{}")], provider=MODEL.provider
    )
    accepted = await InferencePort(scripted, limits=LIMITS).invoke(request)
    assert accepted.status == "completed" and accepted.adapter_invoked
    assert accepted.resolved_model == MODEL and scripted.received == [request]


def test_frozen_four_cells_equal_factors_and_no_source_v2():
    plan, _ = frozen_plan(ROOT, "local-profile-test")
    assert len(plan.configs) == 4
    for left, right in zip(plan.configs[::2], plan.configs[1::2]):
        assert (left.configuration, right.configuration) == ("B1", "B2")
        assert left.common_factors == right.common_factors
        assert left.shared_factors_fingerprint == right.shared_factors_fingerprint
        assert left.config_hash != right.config_hash
        assert left.common_factors.resources.max_calls == 3
        assert left.common_factors.resources.tool_limits.max_attempts == 2
        assert len(left.common_factors.resources.source_profile.sop[0].step_ids) == 8
        assert left.common_factors.resources.source_profile.sop[0].sop.schema_version == "1.0.0"
        assert left.common_factors.evaluation.status == "unresolved"
        assert left.common_factors.inference.retry.max_attempts == 1
        assert left.common_factors.inference.settings.max_output_tokens == 1536


def test_budget_no_retries_or_deadline_reset(tmp_path):
    budget = DispatchBudget(datetime.now(UTC) + timedelta(seconds=30))
    for _ in range(MAX_CALLS):
        budget.admit()
    with pytest.raises(InferenceRequestError):
        budget.admit()
    expired = DispatchBudget(datetime.now(UTC) - timedelta(seconds=1))
    with pytest.raises(InferenceRequestError):
        expired.check()
    first = _deadline(tmp_path)
    assert _deadline(tmp_path) == first


async def test_prepare_is_not_execution_authorization(tmp_path, monkeypatch):
    target = tmp_path / "candidate"
    prepare(ROOT, target, "local-profile-test")
    monkeypatch.setattr(PostgresStore, "from_url", lambda _: pytest.fail("no DB installation"))
    with pytest.raises(ValueError, match="authorization"):
        await operate(
            root=ROOT,
            directory=target,
            batch_id="local-profile-test",
            python=Path("unused"),
            snapshot=Path("unused"),
            execute=True,
            confirmed=False,
        )
    with pytest.raises(FileExistsError):
        prepare(ROOT, target, "local-profile-test")
    assert not (target / "dispatch-window.json").exists()


@pytest.mark.parametrize("cell", [0, 2])
async def test_actual_raw_ingestion_sop_archive_does_not_use_database(tmp_path, monkeypatch, cell):
    from incident_platform.experiments.common_archive import write_common_export
    from incident_platform.experiments.common_plan import FrozenCommonPlan
    from incident_platform.experiments.local_common_profile import profile_settings_version
    from incident_platform.inference.local_tool_transformers import MODEL
    from incident_platform.inference.model import SETTING_NAMES, EffectiveSetting

    plan, catalog = frozen_plan(ROOT, "local-profile-test")

    class Scripted(EngineeringReplies):
        async def generate(self, request):
            result = await super().generate(request)
            return result.model_copy(
                update={
                    "resolved_model": MODEL,
                    "effective_settings": tuple(
                        EffectiveSetting(
                            name=n,
                            requested=request.settings.requested(n),
                            effective=request.settings.requested(n),
                            status="not_requested"
                            if request.settings.requested(n) is None
                            else "applied",
                            reason=None,
                        )
                        for n in SETTING_NAMES
                    ),
                }
            )

        provider = "local-transformers"

    # Engine construction is lazy. Any accidental PostgreSQL connection fails this test.
    store = PostgresStore.from_url("postgresql+asyncpg://unused@localhost/never_connect")
    monkeypatch.setattr(
        store.engine.sync_engine.pool, "connect", lambda: pytest.fail("no DB connection")
    )
    adapter = Scripted()
    env = installed_environment(
        root=ROOT,
        plan=plan,
        catalog=catalog,
        store=store,
        python=Path("unused"),
        snapshot=Path("unused"),
    )
    env = replace(env, adapter_factory=lambda: adapter)
    from incident_platform.experiments.tool_state import DurableToolStateSession
    from incident_platform.state.model import IncidentState
    from incident_platform.state.reconstruction import StateReconstructionService

    def prohibited(*args, **kwargs):
        raise AssertionError("raw local profile attempted hidden State")

    for method in ("__init__", "model_validate", "model_construct", "model_validate_json"):
        monkeypatch.setattr(IncidentState, method, prohibited)
    monkeypatch.setattr(DurableToolStateSession, "__init__", prohibited)
    monkeypatch.setattr(StateReconstructionService, "reconstruct", prohibited)
    env = replace(env, state_application=prohibited)
    import sys

    for name, module in tuple(sys.modules.items()):
        if name.startswith("incident_platform.") and hasattr(module, "apply_state_delta"):
            monkeypatch.setattr(module, "apply_state_delta", prohibited)
    for method in (
        "register_incident",
        "current_state",
        "state_at",
        "commit_delta",
        "commit_owned_source_tool_delta",
    ):
        monkeypatch.setattr(PostgresStore, method, prohibited)
    from incident_platform.experiments.common_checkpoint import CommonCheckpointStore
    from incident_platform.experiments.common_execution import execute_common_batch

    subplan = FrozenCommonPlan(policy_version=plan.policy_version, configs=(plan.configs[cell],))
    try:
        first = await execute_common_batch(
            subplan,
            env,
            checkpoint_store=CommonCheckpointStore(tmp_path / "authority", env),
            bundle_directory=tmp_path / "checkpoints",
        )
        attempt = first.verified.attempts[0]
        assert attempt.record.execution_status == "completed"
        assert attempt.record.terminal_outcome == "human_handoff"
        assert attempt.execution.acceptance.result.output is None
        assert len(attempt.execution.tools) == 1
        assert not attempt.state_receipt_ids
        assert attempt.execution.calls[0].resolved_model == MODEL
        assert attempt.execution.requests[0].settings.settings_version == profile_settings_version()
        import json

        transcript = json.loads(attempt.execution.requests[1].messages[1].content)[
            "within_run_tool_transcript"
        ]
        assert len(transcript[0]["result"]["artifact"]["steps"]) == 8
        subplan = FrozenCommonPlan(
            policy_version=plan.policy_version, configs=(plan.configs[cell],)
        )
        await write_common_export(
            tmp_path / "bundle",
            plan=subplan,
            attempts=(attempt,),
            environment=env,
            export_id="local-test",
            created_at=datetime.now(UTC).isoformat(),
        )
        fresh = installed_environment(
            root=ROOT,
            plan=plan,
            catalog=catalog,
            store=store,
            python=Path("unused"),
            snapshot=Path("unused"),
        )
        fresh = replace(fresh, adapter_factory=lambda: adapter, state_application=prohibited)
        restarted = await execute_common_batch(
            subplan,
            fresh,
            checkpoint_store=CommonCheckpointStore(tmp_path / "authority", fresh),
            bundle_directory=tmp_path / "checkpoints",
        )
        assert restarted.manifest_sha256 == first.manifest_sha256
        assert len(adapter.received) == 2
    finally:
        await store.close()


def test_installed_read_policy_binds_case_query_and_recorded_grant():
    from incident_platform.contracts.raw_evidence import RawEvidenceScope
    from incident_platform.digital_twin.raw_context import RawContextQuery
    from incident_platform.experiments.local_common_access import RawReadPolicy, SyntheticReadOwner
    from incident_platform.experiments.local_common_profile import installed_sources

    case = installed_sources(ROOT)[0]
    owner = SyntheticReadOwner(
        {"incident": case}, (ROOT / "digital_twin/seed/dev-campus/r1.json").read_bytes()
    )
    policy = RawReadPolicy(owner)
    scope = RawEvidenceScope.model_validate(
        {
            "schema_id": "raw_evidence_scope",
            "schema_version": "1.0.0",
            "selection": {
                "run_id": "run",
                "incident_id": "incident",
                "selection_id": "selection",
                "selection_policy_id": "policy",
                "selection_policy_version": "r1",
            },
            "evidence": [],
            "record_hash_algorithm": "sha-256",
            "record_hash_input": "exact_ingestion_owned_normalized_record_bytes",
        }
    )
    query = RawContextQuery(scope=scope, query=case.query)
    grant = policy.authorize(query)
    assert grant is not None and policy.resolve_recorded(grant) == grant
    assert grant.access.permitted_attribute_ids == ()
    assert set(grant.access.permitted_relation_types) == {"contains", "located_in"}
    changed = query.model_dump(mode="json")
    changed["query"]["target_entity_id"] = "foreign"
    assert policy.authorize(RawContextQuery.model_validate(changed)) is None
    altered = grant.model_dump(mode="json")
    altered["policy_version"] = "invented"
    assert policy.resolve_recorded(type(grant).model_validate(altered)) is None
    owner._cases.clear()  # Revoke the installed owner mapping, preserving old grant bytes.
    assert policy.authorize(query) is None
    assert policy.resolve_recorded(grant) is None


async def test_state_source_factory_uses_detached_current_state_and_installed_topology(monkeypatch):
    from hashlib import sha256

    from state_fixtures import initial_state

    from incident_platform.experiments.local_common_profile import installed_sources
    from incident_platform.inference.model import RunContext
    from incident_platform.persistence.associations import (
        CanonicalSopHistory,
        DatabaseSopSources,
        SopResolverIdentity,
    )
    from incident_platform.sop.evaluator import evaluate_sop
    from incident_platform.state.binding import bind_incident_state

    plan, catalog = frozen_plan(ROOT, "source-factory-unit")
    config = plan.configs[1]
    incident = (
        "inc-"
        + sha256(f"{config.suite_id}/{config.batch_id}/{config.config_id}".encode()).hexdigest()[
            :24
        ]
    )
    state = initial_state().model_copy(update={"incident_id": incident})
    selected = []
    history = []
    case = installed_sources(ROOT)[0]

    async def source_reader(self, selection):
        selected.append(selection)
        return DatabaseSopSources(
            SopResolverIdentity(selection.resolver_id, selection.resolver_rules_version),
            selection.state,
            {(case.sop.sop_id, case.sop.sop_data_version): case.sop_bytes},
            {},
            CanonicalSopHistory(tuple(history)),
        )

    monkeypatch.setattr(PostgresStore, "sop_source_reader", source_reader)
    store = PostgresStore.from_url("postgresql+asyncpg://unused@localhost/never_connect")
    monkeypatch.setattr(
        store.engine.sync_engine.pool, "connect", lambda: pytest.fail("no DB connection")
    )
    try:
        env = installed_environment(
            root=ROOT,
            plan=plan,
            catalog=catalog,
            store=store,
            python=Path("unused"),
            snapshot=Path("unused"),
        )
        context = RunContext(
            run_id=state.run_id, incident_id=incident, trace_id="trace", state_version=0, role=None
        )
        app = await env.state_application(context, None, None)
        sources = await app._sources(state, ())
        evaluation = sources.evaluations["sop-main"]
        assert evaluation.state == bind_incident_state(state)
        assert len(evaluation.targets) == 8
        assert len(evaluation.item_bindings) == 8
        assert all(binding.kind == "proposed" for binding in evaluation.item_bindings)
        query = sources.queries["dt-location"]
        permission = sources.context_service._policy.authorize(query)
        assert permission is not None
        assert (
            sources.context_service._policy.resolve_recorded_permission(permission.identity, query)
            == permission
        )
        assert permission.permitted_attribute_ids == ()
        assert selected[0].state == evaluation.state
        prior = evaluate_sop(
            "prior-source",
            evaluation,
            retained_state=state,
            source_reader=sources.reader,
            context_service=sources.context_service,
        )
        history.append(prior)
        advanced = state.model_copy(update={"state_version": 1})
        following = (await app._sources(advanced, ())).evaluations["sop-main"]
        assert all(binding.kind == "proposed" for binding in following.item_bindings)
        assert [b.missing_information_id for b in following.item_bindings] == [
            b.missing_information_id for b in evaluation.item_bindings
        ]
        # Applicability history alone does not create canonical open questions.
        following_sources = await app._sources(advanced, ())
        evaluate_sop("after-applicability", following,
                     retained_state=advanced, source_reader=following_sources.reader,
                     context_service=following_sources.context_service)

        from incident_platform.state.model import MandatoryMissingInformation

        opened = advanced.model_copy(update={"mandatory_missing_information": tuple(
            MandatoryMissingInformation(
                missing_information_id=p.missing_information_id, question=p.question,
                required_by=p.required_by, candidate_source_or_tool_ids=p.candidate_source_or_tool_ids,
            ) for p in prior.missing_item_proposals
        )})
        opened_sources = await app._sources(opened, ())
        existing = opened_sources.evaluations["sop-main"]
        assert all(binding.kind == "existing" for binding in existing.item_bindings)
        assert all(b.prior_evaluation.evaluation_id == "prior-source" for b in existing.item_bindings)
        evaluate_sop("after-missing", existing, retained_state=opened,
                     source_reader=opened_sources.reader,
                     context_service=opened_sources.context_service)
        # An open ID without retained emitted linkage cannot become typed authority.
        history.clear()
        with pytest.raises(ValueError, match="open item lacks retained emitted"):
            await app._sources(opened, ())
    finally:
        await store.close()


@pytest.mark.parametrize("execute,cancel", [(False, False), (True, False), (True, True)])
async def test_cli_composes_owner_and_checkpoint_without_model_dispatch(
    tmp_path, monkeypatch, execute, cancel
):
    from types import SimpleNamespace

    from incident_platform.experiments import local_common_cli as cli

    target = tmp_path / "prepared"
    prepare(ROOT, target, "cli-unit")
    events = []

    class Store:
        async def retain_source(self, identity, raw):
            events.append(("source", identity, raw))

        async def close(self):
            events.append(("closed",))

    store = Store()
    env = SimpleNamespace(store=store, adapter_factory=lambda: None)
    # Keep the real dataclass composition; never install a fake database as production authority.
    from incident_platform.experiments.common_runner import CommonAttemptEnvironment

    plan, catalog = frozen_plan(ROOT, "cli-unit")
    env = CommonAttemptEnvironment(
        catalog,
        lambda: None,
        None,
        None,
        store,
        datetime.now(UTC),
        lambda: "id",
        lambda: datetime.now(UTC),
        lambda: 0.0,
    )
    head = SimpleNamespace(
        verified=SimpleNamespace(
            attempts=(),
            offline_assessments=0,
            manifest=SimpleNamespace(
                planned_run_count=4, missing_or_unexecuted=(1, 2, 3, 4), in_flight=None
            ),
        ),
        manifest_sha256="f" * 64,
    )

    class Checkpoints:
        def __init__(self, directory, environment):
            events.append(("owner", directory))

        async def latest(self, frozen):
            assert frozen == plan
            return head if execute else None

    async def batch(frozen, environment, **kwargs):
        assert frozen == plan
        events.append(("batch",))
        if cancel:
            import asyncio

            raise asyncio.CancelledError
        return head

    monkeypatch.setenv("DATABASE_URL", "installed-test-owner")
    monkeypatch.setattr(cli.PostgresStore, "from_url", lambda value: store)
    monkeypatch.setattr(cli, "installed_environment", lambda **kwargs: env)
    monkeypatch.setattr(cli, "CommonCheckpointStore", Checkpoints)
    monkeypatch.setattr(cli, "execute_common_batch", batch)
    monkeypatch.setattr(cli._local_tool_worker, "check_snapshot", lambda path: None)
    operation = operate(
        root=ROOT,
        directory=target,
        batch_id="cli-unit",
        python=Path("unused"),
        snapshot=Path("unused"),
        execute=execute,
        confirmed=True,
    )
    if cancel:
        import asyncio

        with pytest.raises(asyncio.CancelledError):
            await operation
        assert events[-1] == ("closed",)
        assert (target / "dispatch-window.json").exists()
        assert head.verified.attempts == ()
        return
    result = await operation
    assert result["model_quality"] == "not_assessed"
    assert events[-1] == ("closed",)
    if execute:
        assert result["planned"] == result["missing"] == 4
        assert [item[0] for item in events].count("source") == 3
        assert ("batch",) in events
        assert (target / "dispatch-window.json").exists()
    else:
        assert result["status"] == "not_started"
        assert not any(item[0] in ("source", "batch") for item in events)
        assert not (target / "dispatch-window.json").exists()


@pytest.mark.parametrize("filename", ["plan.json", "preregistration.json"])
async def test_cli_rejects_changed_freeze_before_owner_access(tmp_path, monkeypatch, filename):
    from incident_platform.experiments import local_common_cli as cli

    target = tmp_path / "prepared"
    prepare(ROOT, target, "cli-unit")
    (target / filename).write_text("{}")
    monkeypatch.setattr(cli.PostgresStore, "from_url", lambda value: pytest.fail("no owner access"))
    with pytest.raises(ValueError, match="differs"):
        await operate(
            root=ROOT,
            directory=target,
            batch_id="cli-unit",
            python=Path("unused"),
            snapshot=Path("unused"),
            execute=False,
            confirmed=False,
        )


async def test_cli_requires_explicit_database_environment(tmp_path, monkeypatch):
    prepare(ROOT, tmp_path / "prepared", "cli-unit")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(ValueError, match="PostgreSQL environment"):
        await operate(
            root=ROOT,
            directory=tmp_path / "prepared",
            batch_id="cli-unit",
            python=Path("unused"),
            snapshot=Path("unused"),
            execute=False,
            confirmed=False,
        )


@pytest.mark.parametrize(
    "document",
    [
        {},
        {"started_at": "2026-10-25T00:00:00", "deadline": "2026-10-25T00:30:00"},
        {"started_at": "2026-10-25T00:00:00+00:00", "deadline": "2026-10-25T00:31:00+00:00"},
    ],
)
def test_changed_or_unbounded_dispatch_window_rejected(tmp_path, document):
    import json

    (tmp_path / "dispatch-window.json").write_text(json.dumps(document))
    with pytest.raises(ValueError):
        _deadline(tmp_path)


def test_monotonic_campaign_deadline_cannot_extend_on_wall_clock_change(monkeypatch):
    from incident_platform.experiments import local_common_cli as cli

    now = [100.0]
    monkeypatch.setattr(cli.time, "monotonic", lambda: now[0])
    budget = DispatchBudget(datetime.now(UTC) + timedelta(seconds=30))
    now[0] += 31
    with pytest.raises(InferenceRequestError):
        budget.check()


@pytest.mark.parametrize(
    "command,fail", [("inspect", False), ("execute", False), ("execute", True)]
)
def test_cli_command_boundary_does_not_disclose_secret_errors(
    tmp_path, monkeypatch, capsys, command, fail
):
    import sys

    from incident_platform.experiments import local_common_cli as cli

    async def operation(**kwargs):
        assert kwargs["execute"] == (command == "execute")
        if fail:
            raise RuntimeError("database-password-secret")
        return {"status": "inspected", "model_quality": "not_assessed"}

    monkeypatch.setattr(cli, "operate", operation)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "profile",
            command,
            "--root",
            str(ROOT),
            "--directory",
            str(tmp_path),
            "--batch-id",
            "cli-unit",
            "--python",
            "unused",
            "--snapshot",
            "unused",
            "--confirm-authorized-local-execution",
        ],
    )
    if fail:
        with pytest.raises(SystemExit) as error:
            cli.main()
        assert error.value.code == 1
    else:
        cli.main()
    output = capsys.readouterr().out
    assert "database-password-secret" not in output
    assert ("RuntimeError" in output) == fail


def test_cli_prepare_command_and_missing_runtime_paths(tmp_path, monkeypatch, capsys):
    import sys

    from incident_platform.experiments import local_common_cli as cli

    argv = [
        "profile",
        "prepare",
        "--root",
        str(ROOT),
        "--directory",
        str(tmp_path / "new"),
        "--batch-id",
        "cli-unit",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    assert "prepared_not_authorized_not_started" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", [*argv[:1], "inspect", *argv[2:]])
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2


async def test_budgeted_adapter_checks_before_input_and_actual_dispatch():
    from test_local_tool_codec import request

    from incident_platform.experiments.local_common_cli import BudgetedAdapter, rendering_provenance

    observations = []

    class Adapter:
        tool_schema_json = rendering_provenance()["tool_schema_json"]

        def input_size(self, value):
            observations.append("size")
            return value.input_size()

        async def generate(self, value):
            observations.append("dispatch")
            return "observed-fixture-result"

    budget = DispatchBudget(datetime.now(UTC) + timedelta(seconds=30), used=MAX_CALLS - 1)
    adapter = BudgetedAdapter(Adapter(), budget, rendering_provenance())
    assert adapter.input_size(request()) > 0
    assert await adapter.generate(request()) == "observed-fixture-result"
    assert budget.used == MAX_CALLS
    with pytest.raises(InferenceRequestError):
        adapter.input_size(request())
    with pytest.raises(InferenceRequestError):
        await adapter.generate(request())
    assert observations == ["size", "dispatch"]


@pytest.mark.parametrize("stage", ["size", "dispatch"])
@pytest.mark.parametrize("drift", ["schema", "runtime"])
async def test_frozen_rendering_drift_refuses_before_provider(stage, drift, monkeypatch):
    from test_local_tool_codec import request

    from incident_platform.experiments import local_common_cli as cli

    expected = cli.rendering_provenance()

    class Adapter:
        tool_schema_json = expected["tool_schema_json"]

        def input_size(self, value):
            pytest.fail("changed rendering must not reach adapter")

        async def generate(self, value):
            pytest.fail("changed rendering must not dispatch")

    actual = Adapter()
    budget = DispatchBudget(datetime.now(UTC) + timedelta(seconds=30))
    wrapped = cli.BudgetedAdapter(actual, budget, expected)
    req = request()
    if drift == "schema":
        actual.tool_schema_json = "[]"
    else:
        monkeypatch.setattr(__import__("pydantic"), "__version__", "changed-runtime")
    with pytest.raises(InferenceRequestError, match="request"):
        if stage == "size":
            wrapped.input_size(req)
        else:
            await wrapped.generate(req)
    assert budget.used == 0


def test_preregistration_records_exact_schema_bytes_and_loaded_runtime():
    import json
    import platform

    import pydantic
    import pydantic_core
    import rfc8785

    from incident_platform.experiments.local_common_cli import provenance

    value = provenance(ROOT)
    rendering = value["application_rendering"]
    assert rendering["python"] == platform.python_version()
    assert rendering["pydantic"] == pydantic.__version__
    assert rendering["pydantic_core"] == pydantic_core.__version__
    assert rendering["rfc8785"] == rfc8785.__version__
    assert len(json.loads(rendering["tool_schema_json"])) == 3
    assert value["runtime_packages"]["jinja2"] == "3.1.6"
    assert value["max_input_tokens_per_call"] == 24576
    assert value["max_generated_tokens_per_call"] == 1536
    assert value["max_input_tokens_total"] == 294912
    assert value["max_generated_tokens_total"] == 18432
    assert value["max_calls"] == 12 and value["original_attempts"] == 4
    assert value["per_call_deadline_ms"] == 120000
    assert value["campaign_dispatch_window_seconds"] == 1800
    assert value["retries"] == 0
    assert value["execution_authorized"] is False and value["execution_started"] is False


@pytest.mark.parametrize("change", ["runtime", "native_schema"])
def test_native_effective_identity_changes_shared_factors_without_legacy_hash_change(
    monkeypatch, change
):
    import pydantic

    from incident_platform.experiments.source_tool_model import SourceToolSelection

    original, _ = frozen_plan(ROOT, "comparison-binding")
    if change == "runtime":
        monkeypatch.setattr(pydantic, "__version__", "changed-runtime")
    else:
        actual = SourceToolSelection.model_json_schema

        def changed(cls, **kwargs):
            return {
                **actual(**kwargs),
                "description": "different native schema with same tool labels",
            }

        monkeypatch.setattr(SourceToolSelection, "model_json_schema", classmethod(changed))
    updated, _ = frozen_plan(ROOT, "comparison-binding")
    for before, after in zip(original.configs, updated.configs):
        assert before.common_factors.tool_registry == after.common_factors.tool_registry
        assert (
            before.common_factors.inference.settings.settings_version
            != after.common_factors.inference.settings.settings_version
        )
        assert before.config_hash != after.config_hash
        assert before.shared_factors_fingerprint != after.shared_factors_fingerprint
    for left, right in zip(updated.configs[::2], updated.configs[1::2]):
        assert left.shared_factors_fingerprint == right.shared_factors_fingerprint


def test_test_only_input_capture_preserves_original_and_native_bytes(tmp_path, monkeypatch):
    import json

    from local_common_dry_fixtures import retain_scripted_inputs
    from test_local_tool_codec import request

    from incident_platform.experiments.local_common_profile import DECLARATIONS, transport_registry
    from incident_platform.inference.local_tool_codec import LocalToolCodec
    from incident_platform.inference.model import InferenceRequest

    monkeypatch.setenv("TEST_DATABASE_URL", "credential-must-not-enter-fixture")
    req = request()
    destination = tmp_path / "synthetic.json"
    retain_scripted_inputs(
        destination, producer="unit_fixture", case="synthetic", operations=(), requests=(req,)
    )
    raw = destination.read_bytes()
    value = json.loads(raw)
    assert b"credential-must-not-enter-fixture" not in raw
    assert value["scope"] == "synthetic_scripted_no_model_dry_inputs"
    assert value["model_calls_executed"] == 0 and value["production_authority"] is False
    assert InferenceRequest.model_validate(value["requests"][0]) == req
    assert value["native_inputs"][0] == LocalToolCodec(transport_registry(), DECLARATIONS).payload(
        req
    )
    assert not destination.with_suffix(".tmp").exists()
    retain_scripted_inputs(
        destination, producer="unit_fixture", case="synthetic", operations=(), requests=()
    )
    assert json.loads(destination.read_bytes())["requests"] == []
