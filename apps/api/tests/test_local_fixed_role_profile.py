"""Code-only local config6 profile checks; no database, model or inference call."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from incident_platform.agents.common_response import CommonRoleResponse
from incident_platform.experiments.benchmark_config import FixedRoleConfigurationV6
from incident_platform.experiments.benchmark_config_identity import config_hash_v6, shared_hash_v6
from incident_platform.experiments.local_fixed_role_cli import (
    operate,
    prepare,
    provenance,
    retained_b3_model_allowance,
)
from incident_platform.experiments.local_fixed_role_profile import (
    ASSESSOR_TIMEOUT_MS,
    MAX_CALLS,
    MAX_PROPOSALS_PER_RESPONSE,
    MAX_ROUNDS_PER_ROLE,
    MAX_TOOL_ROUNDS,
    PROFILE_ID,
    fixed_role_projections,
    fixed_role_rendering_identity,
    fixed_role_settings_version,
    frozen_fixed_role_plan,
)
from incident_platform.inference.local_tool_transformers import MAX_TIMEOUT_MS
from incident_platform.inference.shared_native_adapter import shared_settings_version
from incident_platform.inference.shared_native_codec import CODEC_VERSION
from incident_platform.output.neutral_verifier import (
    NeutralVerifierResponse,
    verifier_system_message,
)
from incident_platform.persistence.neutral_role_records import neutral_roles

ROOT = Path(__file__).resolve().parents[3]


def test_fixed_role_proposal_freezes_one_stateful_five_role_dev_cell() -> None:
    (config,) = frozen_fixed_role_plan(ROOT, "local-fixed-role-unit").configs
    specific = config.configuration_specific
    assert config.configuration == "B3"
    assert config.scenario.scenario_id == "fire-smoke-room-01"
    assert config.scenario.evidence_variant == "clean"
    assert config.repetition_index == 1
    assert config.randomness.requested_seed is None
    assert isinstance(specific, FixedRoleConfigurationV6)
    assert specific.profile.profile_id == PROFILE_ID
    assert tuple(role.role_id for role in specific.profile.roles) == (
        "situation_assessment",
        "evidence_checking",
        "sop_context_retrieval",
        "planning",
        "verification",
    )
    assert specific.initial_state_declarations is not None


def test_fixed_role_proposal_binds_common_bounds_and_content_identities() -> None:
    (config,) = frozen_fixed_role_plan(ROOT, "local-fixed-role-unit").configs
    specific = config.configuration_specific
    assert isinstance(specific, FixedRoleConfigurationV6)
    common = config.common_factors
    assert common.resources.max_calls == common.acceptance.policy.max_agent_calls == MAX_CALLS
    assert specific.profile.bounds == common.acceptance.policy
    assert specific.profile.acceptance == common.acceptance
    assert specific.profile.verifier == common.verifier
    assert specific.profile.model == common.model
    assert specific.profile.settings == common.verifier.settings
    assert common.inference.settings.settings_version == fixed_role_settings_version()
    assert specific.profile.settings.settings_version == fixed_role_settings_version()
    assert common.acceptance.assessor_timeout_ms == ASSESSOR_TIMEOUT_MS
    assert ASSESSOR_TIMEOUT_MS > MAX_TIMEOUT_MS == common.verifier.timeout_ms
    assert specific.orchestration.max_rounds_per_role == MAX_ROUNDS_PER_ROLE
    assert specific.orchestration.max_tool_rounds == MAX_TOOL_ROUNDS
    assert (
        specific.orchestration.max_proposals_per_response
        == MAX_PROPOSALS_PER_RESPONSE
    )
    assert config.config_hash == config_hash_v6(config)
    assert config.shared_factors_fingerprint == shared_hash_v6(config)


def test_fixed_role_proposal_contains_no_gold_or_adaptive_policy() -> None:
    raw = frozen_fixed_role_plan(ROOT, "local-fixed-role-unit").model_dump_json()
    assert '"configuration":"B3"' in raw
    assert '"failure_policy":"stop_on_failure"' in raw
    assert "gold" not in raw.lower()
    assert "adaptive" not in raw.lower()


def test_fixed_native_projections_match_original_role_and_verifier_contracts() -> None:
    projections = fixed_role_projections()
    role_schema = json.dumps(CommonRoleResponse.model_json_schema(), sort_keys=True)
    verifier_schema = json.dumps(NeutralVerifierResponse.model_json_schema(), sort_keys=True)
    roles = neutral_roles()
    assert len(projections) == len(roles) == 5
    assert len({item.projection_id for item in projections}) == 5
    assert [item.mode for item in projections] == ["role"] * 4 + ["neutral_verifier"]
    for installed, role in zip(projections[:-1], roles[:-1], strict=True):
        assert installed.role == role.role_id
        assert installed.prompt == role.prompt
        assert installed.allowed_tools == role.allowed_tools
        assert installed.system_message == (
            role.instructions + "\nResponse JSON Schema: " + role_schema
        )
        assert installed.response_schema_json == role_schema
    assert projections[-1].allowed_tools == ()
    assert projections[-1].system_message == verifier_system_message()
    assert projections[-1].response_schema_json == verifier_schema
    assert shared_settings_version(fixed_role_rendering_identity()) == (
        fixed_role_settings_version()
    )


def test_prepare_retains_one_unstarted_packet_without_runtime_access(tmp_path: Path) -> None:
    directory = tmp_path / "fixed-role-packet"
    prepare(ROOT, directory, "local-fixed-role-unit")
    assert sorted(path.name for path in directory.iterdir()) == [
        "plan.json",
        "preregistration.json",
    ]
    packet = provenance(ROOT)
    assert packet["profile"] == PROFILE_ID
    assert packet["configuration"] == "B3"
    assert packet["original_attempts"] == 1
    assert packet["max_calls"] == MAX_CALLS
    assert packet["codec"] == CODEC_VERSION
    assert packet["application_rendering"] == fixed_role_rendering_identity()
    assert packet["effective_settings_version"] == fixed_role_settings_version()
    assert packet["assessor_timeout_ms"] == ASSESSOR_TIMEOUT_MS
    assert packet["execution_authorized"] is False
    assert packet["execution_started"] is False


async def test_owned_b3_requests_fit_frozen_shared_native_transport(monkeypatch) -> None:
    """Use genuine journal-generated requests with a scripted adapter, never a model."""
    from functools import partial

    from test_neutral_role_adoption import neutral_reply, profile
    from test_owned_five_roles import installed

    from incident_platform.experiments import benchmark_roles
    from incident_platform.experiments.benchmark_roles import BenchmarkRoleProducer
    from incident_platform.experiments.local_common_profile import (
        DECLARATIONS,
        transport_registry,
    )
    from incident_platform.inference.shared_native_adapter import shared_native_input_size
    from incident_platform.persistence import role_tool_store
    from incident_platform.persistence.role_tool_history import ToolEpisodeHistory

    async def publish(_history: ToolEpisodeHistory) -> None:
        return None

    producer, _storage, _state, adapter = await installed(
        monkeypatch,
        profile=profile(),
        producer_type=partial(BenchmarkRoleProducer, publish_history=publish),
        reply_factory=neutral_reply,
    )
    monkeypatch.setattr(benchmark_roles, "read_transaction", role_tool_store.read_transaction)
    monkeypatch.setattr(benchmark_roles, "_known", role_tool_store._known)
    await producer.run("execution")
    assert len(adapter.received) == 6
    (config,) = frozen_fixed_role_plan(ROOT, "local-fixed-role-unit").configs
    projections = fixed_role_projections()
    identity = fixed_role_rendering_identity()
    for original in adapter.received:
        request = original.model_copy(
            update={
                "model": config.common_factors.model,
                # Use the exact effective frozen B3 settings, including its
                # output-token ceiling. Synthetic role fixtures leave it absent.
                "settings": config.common_factors.verifier.settings,
                "timeout_ms": config.common_factors.inference.timeout_ms,
            }
        )
        projection = next(
            item for item in projections if item.role == request.context.role
        )
        assert shared_native_input_size(
            request,
            registry=transport_registry(),
            catalog=DECLARATIONS,
            projections=projections,
            projection_id=projection.projection_id,
            identity=identity,
        ) >= request.input_size()


async def test_execute_requires_confirmation_before_files_database_or_model(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="separate authorization"):
        await operate(
            root=ROOT,
            directory=tmp_path / "absent",
            batch_id="local-fixed-role-unit",
            python=tmp_path / "python",
            snapshot=tmp_path / "snapshot",
            execute=True,
            confirmed=False,
        )


def _restored_b3_checkpoint(
    *,
    complete_dispatches: tuple[bool, ...],
    pending_results: tuple[bool | None, ...] | None,
) -> SimpleNamespace:
    attempts = tuple(
        SimpleNamespace(
            execution=SimpleNamespace(
                calls=(SimpleNamespace(adapter_invoked=dispatched),)
            )
        )
        for dispatched in complete_dispatches
    )
    pending = (
        None
        if pending_results is None
        else SimpleNamespace(
            execution=SimpleNamespace(
                call_prefix=tuple(
                    SimpleNamespace(
                        result=(
                            None if dispatched is None
                            else SimpleNamespace(adapter_invoked=dispatched)
                        )
                    )
                    for dispatched in pending_results
                )
            )
        )
    )
    return SimpleNamespace(
        verified=SimpleNamespace(
            attempts=attempts,
            manifest=SimpleNamespace(in_flight=pending),
        )
    )


@pytest.mark.parametrize(
    ("complete_dispatches", "pending_results", "expected"),
    [
        ((True, False, True), None, 2),
        ((True,), (True, None), 3),
        ((True, False), (False, None), 2),
        ((), (None,), 1),
        ((True,), (), 1),
    ],
)
def test_b3_restart_preserves_original_dispatch_allowance_and_unknown_reservation(
    complete_dispatches: tuple[bool, ...],
    pending_results: tuple[bool | None, ...] | None,
    expected: int,
) -> None:
    retained = _restored_b3_checkpoint(
        complete_dispatches=complete_dispatches,
        pending_results=pending_results,
    )
    assert retained_b3_model_allowance(retained) == expected


def test_b3_restart_does_not_invent_calls_for_pending_unstarted_attempt() -> None:
    retained = _restored_b3_checkpoint(
        complete_dispatches=(True, False),
        pending_results=(),
    )
    retained.verified.manifest.in_flight.execution = None
    assert retained_b3_model_allowance(retained) == 1
