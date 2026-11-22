"""Independent installed registry and exact read-only permission boundary probes."""

from pathlib import Path

import pytest

from incident_platform.contracts.raw_evidence import (
    RawSelectionKey,
    RawSourceError,
    bind_raw_evidence,
)
from incident_platform.digital_twin.context_model import ContextQuery, PermissionIdentity
from incident_platform.digital_twin.raw_context import RawContextPermission, RawContextQuery
from incident_platform.sop.development_owners import (
    ReplayEvidenceOwner,
    ReplayReadPolicy,
    snapshot_ref,
)
from incident_platform.sop.development_profile import install_development_source_profile
from incident_platform.sop.development_replay import _state_session
from incident_platform.state.binding import bind_incident_state

ROOT = Path(__file__).resolve().parents[3]


def test_raw_policy_requires_owned_scope_and_every_frozen_query_field() -> None:
    installed = install_development_source_profile(ROOT)
    case = installed.document.cases[0]
    key = RawSelectionKey(
        run_id="policy-test",
        incident_id="incident",
        selection_id="all",
        selection_policy_id="test",
        selection_policy_version="r1",
    )
    evidence = ReplayEvidenceOwner(key, ())
    scope = bind_raw_evidence(key, evidence)
    policy = ReplayReadPolicy(
        ROOT, 0, installed.original_profile_sha256, "policy-test", scope, None
    )
    request = RawContextQuery(scope=scope, query=case.location_queries[0].query)
    grant = policy.raw_authorize(request)
    assert grant is not None and policy.raw_recorded(grant) == grant
    changed = request.model_dump()
    changed["query"]["max_nodes"] = 15
    assert policy.raw_authorize(RawContextQuery.model_validate(changed)) is None
    changed = request.model_dump()
    changed["scope"]["selection"]["incident_id"] = "other"
    assert policy.raw_authorize(RawContextQuery.model_validate(changed)) is None
    unknown = grant.model_dump()
    unknown["decision_id"] = "unrecorded"
    assert policy.raw_recorded(RawContextPermission.model_validate(unknown)) is None
    changed_grant = grant.model_dump()
    changed_grant["access"]["scope_complete"] = False
    assert policy.raw_recorded(RawContextPermission.model_validate(changed_grant)) is None
    object.__setattr__(grant.access, "scope_complete", False)
    assert policy.raw_authorize(request).access.scope_complete is True
    object.__setattr__(scope.selection, "incident_id", "mutated-after-installation")
    assert policy.raw_authorize(request) is not None
    object.__setattr__(key, "incident_id", "mutated-key")
    assert evidence.resolve_selection(key) is None


def test_state_policy_has_no_raw_or_operator_grant_fallback() -> None:
    installed = install_development_source_profile(ROOT)
    state = _state_session(
        "state-policy", "incident", installed.document.replay_origin
    ).current_state
    binding = bind_incident_state(state)
    policy = ReplayReadPolicy(
        ROOT, 0, installed.original_profile_sha256, "state-policy", None, binding
    )
    q = installed.document.cases[0].location_queries[0].query
    query = ContextQuery.model_validate(
        {**q.model_dump(), "state": binding, "snapshot": snapshot_ref(q.snapshot)}
    )
    access = policy.state_authorize(query)
    assert access is not None
    assert policy.state_recorded(access.identity, query) == access
    changed = query.model_dump()
    changed["query_id"] = "unregistered"
    assert policy.state_authorize(ContextQuery.model_validate(changed)) is None
    assert policy.state_recorded(access.identity, ContextQuery.model_validate(changed)) is None
    changed = query.model_dump()
    changed["state"]["incident_id"] = "other"
    assert policy.state_authorize(ContextQuery.model_validate(changed)) is None
    identity = access.identity.model_dump()
    identity["decision_id"] = "unknown"
    assert policy.state_recorded(PermissionIdentity.model_validate(identity), query) is None
    identity = access.identity.model_dump()
    identity["caller_id"] = "forged"
    assert policy.state_recorded(PermissionIdentity.model_validate(identity), query) is None
    object.__setattr__(access, "scope_complete", False)
    assert policy.state_authorize(query).scope_complete is True
    object.__setattr__(binding, "incident_id", "changed-after-installation")
    assert policy.state_authorize(query) is not None


def test_a_digest_alone_cannot_install_a_different_registry() -> None:
    with pytest.raises(RawSourceError, match="changed after"):
        ReplayReadPolicy(ROOT, 0, "0" * 64, "test", None, None)


@pytest.mark.asyncio
async def test_raw_replay_never_constructs_state_and_retains_source_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import incident_platform.sop.development_replay as replay
    from incident_platform.scenario.catalog import load_seed_catalog
    from incident_platform.scenario.development_release import select_development_release

    installed = install_development_source_profile(ROOT)
    catalog = select_development_release(
        load_seed_catalog(ROOT / "scenarios"), release_id="dev8-r1"
    )

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("B1 created State")

    monkeypatch.setattr(replay, "_state_session", forbidden)
    result = await replay.replay_representation(installed, catalog, 0, "clean", "raw")
    assert result.failure_code is None and result.evaluation is not None

    def unavailable(*args: object, **kwargs: object) -> None:
        raise OSError("source unavailable")

    monkeypatch.setattr(replay, "ReplaySources", unavailable)
    failed = await replay.replay_representation(installed, catalog, 0, "clean", "raw")
    assert failed.failure_code == "OSError" and failed.evaluation is None
    assert failed.canonical_evidence_sha256 == result.canonical_evidence_sha256


def test_owned_sources_return_no_unowned_data() -> None:
    from incident_platform.digital_twin.query_model import SnapshotIdentity
    from incident_platform.sop.development_owners import ReplaySources
    from incident_platform.sop.evaluation_sources import EvidenceSourceRef
    from incident_platform.sop.location_definition import SopSourceRefV2

    installed = install_development_source_profile(ROOT)
    source = ReplaySources(ROOT, 0, installed.original_profile_sha256, None, {})
    assert source.sop_json(installed.document.cases[0].sop) is not None
    changed = installed.document.cases[0].sop.model_dump()
    changed["sop_data_version"] = "other"
    assert source.sop_json(SopSourceRefV2.model_validate(changed)) is None
    state = _state_session("test", "incident", installed.document.replay_origin).current_state
    assert source.load_state(bind_incident_state(state)) is None
    assert (
        source.evidence_json(
            EvidenceSourceRef(
                schema_id="evidence_record",
                schema_version="2.0.0",
                run_id="test",
                evidence_id="missing",
            )
        )
        is None
    )
    changed = installed.document.snapshot.model_dump()
    changed["dt_snapshot_version"] = "other"
    identity = SnapshotIdentity.model_validate(changed)
    assert source.snapshot_json(identity) is None
    assert source.load_snapshot(snapshot_ref(identity)) is None


def test_no_cross_representation_permission_fallback() -> None:
    installed = install_development_source_profile(ROOT)
    q = installed.document.cases[0].location_queries[0].query
    key = RawSelectionKey(
        run_id="test",
        incident_id="incident",
        selection_id="all",
        selection_policy_id="test",
        selection_policy_version="r1",
    )
    scope = bind_raw_evidence(key, ReplayEvidenceOwner(key, ()))
    policy = ReplayReadPolicy(ROOT, 0, installed.original_profile_sha256, "test", None, None)
    assert policy.raw_authorize(RawContextQuery(scope=scope, query=q)) is None
    state = _state_session("test", "incident", installed.document.replay_origin).current_state
    query = ContextQuery.model_validate(
        {
            **q.model_dump(),
            "state": bind_incident_state(state),
            "snapshot": snapshot_ref(q.snapshot),
        }
    )
    assert policy.state_authorize(query) is None
