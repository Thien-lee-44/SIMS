"""Explicit common composition tests; no provider, tokenizer, database or campaign."""

import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from incident_platform.experiments import local_common_environment
from incident_platform.experiments.benchmark_config import ExperimentConfigV6
from incident_platform.experiments.benchmark_config_identity import config_hash_v6, shared_hash_v6
from incident_platform.experiments.benchmark_plan import FrozenBenchmarkPlan
from incident_platform.experiments.local_benchmark_cli import (
    BudgetedBenchmarkAdapter,
    operate,
    prepare,
    validate_plan,
)
from incident_platform.experiments.local_benchmark_transport import (
    benchmark_projections,
    benchmark_rendering_identity,
)
from incident_platform.experiments.local_common_cli import DispatchBudget
from incident_platform.experiments.local_common_profile import frozen_plan
from incident_platform.experiments.local_fixed_role_profile import frozen_fixed_role_plan
from incident_platform.inference.shared_native_adapter import (
    SharedNativeDispatcher,
    shared_settings_version,
)
from incident_platform.output.common_context import common_policy_version, parse_common_policy
from incident_platform.output.neutral_verifier import NeutralVerifierProfile, verifier_identity

ROOT = Path(__file__).resolve().parents[3]


def matched_proposal() -> FrozenBenchmarkPlan:
    """Test-only extension of the unapproved local B3 proposal, not an activation policy."""
    (role,) = frozen_fixed_role_plan(ROOT, "explicit-common-unit").configs
    legacy, _ = frozen_plan(ROOT, role.batch_id)
    configs = []
    for base in legacy.configs:
        if base.scenario.scenario_id != role.scenario.scenario_id:
            continue
        document = base.model_dump(mode="json")
        resources = base.common_factors.resources.model_dump(mode="json")
        resources.update(role.common_factors.resources.model_dump(mode="json"))
        resources.update(prompt=base.configuration_specific.prompt.model_dump(mode="json"),
                         instructions=base.configuration_specific.instructions)
        document.update(schema_version="6.0.0", common_factors=role.common_factors.model_dump(mode="json"),
            configuration_specific={"kind": "single_agent", "reasoning_input": base.configuration_specific.reasoning_input,
                "resources": resources, "initial_state_declarations": document["configuration_specific"].get("initial_state_declarations"),
                "counting_policy": "actual-source-handler-count-r1"},
            config_hash={"status": "unavailable", "value": None, "reason": "test construction"},
            shared_factors_fingerprint={"status": "unavailable", "value": None, "reason": "test construction"})
        configs.append(ExperimentConfigV6.model_validate(document))
    configs.append(role)
    candidate = FrozenBenchmarkPlan(policy_version="neutral-owned-matrix-r1", configs=tuple(configs))
    version = shared_settings_version(benchmark_rendering_identity(candidate))
    sealed = []
    for config in candidate.configs:
        document = config.model_dump(mode="json")
        common = document["common_factors"]
        common["inference"]["settings"]["settings_version"] = version
        common["verifier"]["settings"]["settings_version"] = version
        common["acceptance"]["assessor"] = verifier_identity(NeutralVerifierProfile.model_validate(common["verifier"])).model_dump(mode="json")
        common["validator"]["version"] = common_policy_version(parse_common_policy(common["acceptance"]))
        if config.configuration == "B3":
            profile = document["configuration_specific"]["profile"]
            profile.update(settings=common["verifier"]["settings"], verifier=common["verifier"], acceptance=common["acceptance"])
        parsed = ExperimentConfigV6.model_validate(document)
        sealed.append(ExperimentConfigV6.model_validate(parsed.model_copy(update={
            "config_hash": config_hash_v6(parsed), "shared_factors_fingerprint": shared_hash_v6(parsed)})))
    return FrozenBenchmarkPlan(policy_version="neutral-owned-matrix-r1", configs=tuple(sealed))


def test_explicit_plan_prepares_exact_common_resources_without_runtime(tmp_path, monkeypatch):
    def prohibited(*args, **kwargs):
        raise AssertionError("preparation must not access runtime")

    monkeypatch.setattr(SharedNativeDispatcher, "__init__", prohibited)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    plan = matched_proposal()
    assert [config.configuration for config in plan.configs] == ["B1", "B2", "B3"]
    assert len({config.shared_factors_fingerprint.value for config in plan.configs}) == 1
    directory = tmp_path / "proposal"
    prepare(ROOT, directory, plan, 36)
    assert FrozenBenchmarkPlan.model_validate_json((directory / "plan.json").read_bytes()) == plan
    packet = json.loads((directory / "preregistration.json").read_bytes())
    assert packet["execution_authorized"] is packet["execution_started"] is False
    assert packet["plan_status"] == "explicit_input_not_approval"
    assert packet["configurations"] == ["B1", "B2", "B3"]
    assert packet["original_attempts"] == 3 and packet["max_calls"] == 36
    assert packet["compute_cost"] is None and packet["compute_cost_reason"]
    assert packet["retry_policies"] == [config.common_factors.inference.retry.model_dump(mode="json") for config in plan.configs]
    projections = benchmark_projections(plan)
    assert sorted(item.mode for item in projections) == ["neutral_verifier", "role", "role", "role", "role", "single_agent"]
    assert projections == benchmark_projections(FrozenBenchmarkPlan(policy_version=plan.policy_version, configs=tuple(reversed(plan.configs))))


def test_common_installation_accepts_matrix_and_preserves_original_b3_gate(tmp_path, monkeypatch):
    from test_common_runner import installed
    from test_neutral_benchmark import NeutralEngineeringReplies

    common, _ = installed(NeutralEngineeringReplies())
    observations = object()
    monkeypatch.setattr(local_common_environment, "_installed_environment", lambda **kwargs: (common, observations))
    plan = matched_proposal()
    catalog = validate_plan(ROOT, plan)
    arguments = {"root": ROOT, "plan": plan, "catalog": catalog, "store": None,
                 "python": Path(sys.executable), "snapshot": tmp_path, "owner_id": "test-owner"}
    with pytest.raises(ValueError, match="exactly one B3"):
        local_common_environment.installed_benchmark_environment(**arguments)
    environment = local_common_environment.installed_benchmark_environment(**arguments, projections=benchmark_projections(plan))
    assert environment.terminal_sources is observations and environment.session_roles is not None
    adapter = environment.common.adapter_factory()
    assert isinstance(adapter, SharedNativeDispatcher)
    assert adapter.settings_version == plan.configs[0].common_factors.inference.settings.settings_version
    assert environment.common.raw_application is common.raw_application
    assert environment.common.state_application is common.state_application
    with pytest.raises(ValueError, match="projections differ"):
        local_common_environment.installed_benchmark_environment(**arguments, projections=benchmark_projections(plan)[:-1])


@pytest.mark.parametrize("fault", ["source", "hash", "dispatch_key"])
def test_explicit_plan_rejects_drift_before_preparation(tmp_path, fault):
    plan = matched_proposal()
    documents = [config.model_dump(mode="json") for config in plan.configs]
    for document in documents:
        if fault == "hash":
            document["config_hash"]["value"] = "0" * 64
        elif fault == "source":
            source = document["common_factors"]["resources"]["source_profile"]
            source["sop"][0]["step_ids"] = source["sop"][0]["step_ids"][:1]
            specific = document["configuration_specific"]
            specific["profile" if document["configuration"] == "B3" else "resources"]["source_profile"] = source
        elif document["configuration"] == "B2":
            document["configuration_specific"]["resources"]["instructions"] += " Different."
    with pytest.raises(ValueError):
        candidate = FrozenBenchmarkPlan.model_validate({"policy_version": plan.policy_version, "configs": documents})
        prepare(ROOT, tmp_path / "rejected", candidate, 36)
    assert not (tmp_path / "rejected").exists()


def test_old_b3_transport_is_not_silently_rebound_by_generic_preparation(tmp_path):
    plan = frozen_fixed_role_plan(ROOT, "explicit-common-unit")
    with pytest.raises(ValueError, match="resources or settings"):
        prepare(ROOT, tmp_path / "rejected", plan, 12)
    assert not (tmp_path / "rejected").exists()


async def test_changed_budget_or_missing_confirmation_stops_before_runtime(tmp_path, monkeypatch):
    plan = matched_proposal()
    directory = tmp_path / "proposal"
    prepare(ROOT, directory, plan, 36)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    arguments = {"root": ROOT, "directory": directory, "plan": plan,
                 "python": tmp_path / "unused", "snapshot": tmp_path / "unused"}
    with pytest.raises(ValueError, match="separate authorization"):
        await operate(**arguments, max_calls=36, execute=True, confirmed=False)
    with pytest.raises(ValueError, match="dispatch allowance differs"):
        await operate(**arguments, max_calls=35, execute=False, confirmed=False)


def test_budget_checks_shared_allowance_before_adapter_access():
    class NoDispatch:
        def __init__(self, version):
            self.settings_version = version

        def input_size(self, request):
            raise AssertionError("exhausted budget must not reach adapter")

    plan = matched_proposal()
    version = shared_settings_version(benchmark_rendering_identity(plan))
    budget = DispatchBudget(datetime.now(UTC) + timedelta(seconds=60), used=2, max_calls=2)
    adapter = BudgetedBenchmarkAdapter(NoDispatch(version), budget, plan)
    from incident_platform.inference import InferenceRequestError

    with pytest.raises(InferenceRequestError):
        adapter.input_size(None)


@pytest.mark.parametrize("arm", ["B1", "B2", "B3"])
async def test_actual_owned_requests_match_shared_projections(arm, tmp_path, monkeypatch):
    from dataclasses import replace

    from neutral_matrix_fixtures import matrix
    from neutral_role_benchmark_probe import installed as roles_installed
    from neutral_terminal_probe import installed as state_installed
    from test_neutral_benchmark import NeutralEngineeringReplies, raw_environment

    from incident_platform.experiments.benchmark_execution import OwnedBenchmarkProducer
    from incident_platform.experiments.local_common_profile import DECLARATIONS, transport_registry
    from incident_platform.inference.shared_native_codec import SharedNativeCodec

    matrix_plan, _ = matrix()
    if arm == "B3":
        plan, environment, adapter, *_ = roles_installed(monkeypatch)
    else:
        config = next(config for config in matrix_plan.configs if config.configuration == arm)
        plan = FrozenBenchmarkPlan(policy_version=matrix_plan.policy_version, configs=(config,))
        if arm == "B2":
            _, environment, adapter, *_ = state_installed(monkeypatch)
        else:
            adapter = NeutralEngineeringReplies()
            environment, _ = raw_environment(config, adapter)
    # Keep the actual installed transactional fixture; no serialized result import.
    environment = replace(environment, common=replace(environment.common, adapter_factory=lambda: adapter))
    owner = OwnedBenchmarkProducer(plan, environment, authority_directory=tmp_path / "authority",
        bundle_directory=tmp_path / "bundles", owner_id="scripted-common-owner")
    result = await owner.execute()
    attempt, = result.verified.attempts
    assert attempt.record.execution_status == "completed", attempt.record.failure_details
    projections = benchmark_projections(matrix_plan)
    for request in adapter.received:
        projection = next(item for item in projections if item.role == request.context.role and item.prompt == request.prompt)
        original = request.model_dump_json()
        SharedNativeCodec(transport_registry(), DECLARATIONS, projection).payload(request)
        assert request.model_dump_json() == original
    assert sum(request.context.role == "verification" for request in adapter.received) == 1
    assert len(adapter.received) == (6 if arm == "B3" else 3)
    assert (await owner.inspect()).manifest_sha256 == result.manifest_sha256


@pytest.mark.parametrize("version", [5, 6])
@pytest.mark.parametrize("arm", ["B1", "B2"])
async def test_actual_environment_source_context_keeps_frozen_acceptance(
    version, arm, tmp_path,
):
    from hashlib import sha256
    from types import SimpleNamespace

    from incident_platform.contracts.raw_evidence import RawSelectionKey, bind_raw_evidence
    from incident_platform.experiments.raw_ingestion import IngestedRawEvidence
    from incident_platform.experiments.state_tool_application import StateToolSources
    from incident_platform.inference.model import RunContext
    from incident_platform.ingestion.service import InMemoryEvidenceCanonicalStore
    from incident_platform.output.full_validator import ExecutionCounts
    from incident_platform.persistence.store import PostgresStore
    from incident_platform.scenario.catalog import load_seed_catalog

    plan = matched_proposal() if version == 6 else frozen_plan(ROOT, "source-binding-unit")[0]
    config = next(value for value in plan.configs if value.configuration == arm)
    incident = "inc-" + sha256(f"{config.suite_id}/{config.batch_id}/{config.config_id}".encode()).hexdigest()[:24]

    class NoConnection:
        dialect = SimpleNamespace(name="postgresql", driver="asyncpg")

        def connect(self):
            raise AssertionError("composition must not connect to a database")

        def begin(self):
            raise AssertionError("composition must not start a transaction")

    common, observations = local_common_environment._installed_environment(
        root=ROOT, plan=plan, catalog=load_seed_catalog(ROOT / "scenarios"),
        store=PostgresStore(NoConnection()), python=Path(sys.executable), snapshot=tmp_path,
    )
    context = RunContext(run_id="source-binding-run", trace_id="source-binding-trace",
        incident_id=incident, state_version=None if arm == "B1" else 0, role=None)
    if arm == "B1":
        key = RawSelectionKey(run_id=context.run_id, incident_id=incident,
            selection_id="original-selection", selection_policy_id="original-ingestion",
            selection_policy_version="1")
        owner = IngestedRawEvidence(InMemoryEvidenceCanonicalStore(), key)
        scope = bind_raw_evidence(key, owner)
        application = common.raw_application(context, owner, scope)
    else:
        state = config.configuration_specific.initial_state_declarations.build(
            run_id=context.run_id, incident_id=incident,
        )

        class Session:
            current_state = state

            async def check_current(self):
                return state

            async def evidence_records(self):
                return ()

        application = await common.state_application(context, Session(), None)
        assert application.observation_store is observations
        # Only the DB-backed source-read boundary is doubled. The actual source
        # application's constructor, frozen binding and context builder run.
        async def empty_sources(actual, contexts):
            assert actual == state and contexts == ()
            return StateToolSources(SimpleNamespace(), {}, None, {}, lambda _: None)

        application._sources = empty_sources
    turn = await application.prepare(ExecutionCounts(
        retrieval_count=0, replan_count=0, agent_call_count=0,
    ))
    expected = config.common_factors.acceptance
    assert turn.context.bundle == turn.acceptance.bundle == expected
    assert turn.acceptance.assessor_identity == expected.assessor
    assert turn.context.incident_id == incident
    if version == 6:
        with pytest.raises(RuntimeError, match="original owned neutral verifier"):
            await turn.acceptance.assessor.assess(())
    else:
        assert expected.assessor.implementation_id == "engineering-always-uncertain"
        assert await turn.acceptance.assessor.assess(()) == []


async def test_registered_profile_binds_admission_preparation_and_source_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from incident_platform.experiments.local_benchmark_cli import main
    from incident_platform.experiments.local_benchmark_profiles import (
        LOCAL_PROFILES,
        LocalBenchmarkProfile,
        index_profiles,
    )
    from incident_platform.persistence.store import PostgresStore

    profiles = index_profiles(LOCAL_PROFILES)
    fire = profiles["local-explicit-fire-native"]
    equipment = LocalBenchmarkProfile(
        "local-explicit-equipment-test", frozenset({"equipment-ahu-fan-fault-01"})
    )
    assert index_profiles((*LOCAL_PROFILES, equipment))[equipment.profile_id] is equipment
    with pytest.raises(ValueError, match="duplicate"):
        index_profiles((*LOCAL_PROFILES, fire))
    with pytest.raises(ValueError, match="existing pinned scenarios"):
        LocalBenchmarkProfile("unregistered-source", frozenset({"made-up-scenario"}))

    plan = matched_proposal()
    directory = tmp_path / "profile-proposal"
    plan_file = tmp_path / "input-plan.json"
    plan_file.write_text(plan.model_dump_json(), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [
        "local_benchmark_cli", "prepare", "--root", str(ROOT),
        "--directory", str(directory), "--plan", str(plan_file),
        "--max-calls", "36", "--profile", fire.profile_id,
    ])
    main()
    packet = json.loads((directory / "preregistration.json").read_bytes())
    assert packet["profile"] == fire.profile_id
    assert packet["source_scope"] == ["fire-smoke-room-01"]
    assert packet["execution_authorized"] is False
    assert FrozenBenchmarkPlan.model_validate_json((directory / "plan.json").read_bytes()) == plan

    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(ValueError, match="provenance or dispatch allowance differs"):
        await operate(
            root=ROOT, directory=directory, plan=plan, max_calls=36,
            python=tmp_path, snapshot=tmp_path, execute=False, confirmed=False,
        )
    with pytest.raises(ValueError, match="installed local source owner"):
        validate_plan(ROOT, plan, profile=equipment)

    catalog = validate_plan(ROOT, plan, profile=fire)

    class NoConnection:
        dialect = SimpleNamespace(name="postgresql", driver="asyncpg")

        def connect(self) -> None:
            pytest.fail("installation must not connect to a database")

        def begin(self) -> None:
            pytest.fail("installation must not start a transaction")

    store = PostgresStore(NoConnection())
    environment = local_common_environment.installed_benchmark_environment(
        root=ROOT, plan=plan, catalog=catalog, store=store,
        python=Path(sys.executable), snapshot=tmp_path, owner_id=fire.profile_id,
        projections=benchmark_projections(plan), profile=fire,
    )
    adapter = environment.common.adapter_factory()
    assert isinstance(adapter, SharedNativeDispatcher)
    assert adapter.settings_version == packet["effective_settings_version"]
    assert environment.terminal_sources is not None
    assert environment.terminal_sources.engine is store.engine

    with pytest.raises(ValueError, match="installed original sources"):
        local_common_environment.installed_benchmark_environment(
            root=ROOT, plan=plan, catalog=catalog, store=store,
            python=Path(sys.executable), snapshot=tmp_path, owner_id=equipment.profile_id,
            projections=benchmark_projections(plan), profile=equipment,
        )
