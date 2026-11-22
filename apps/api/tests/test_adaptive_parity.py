"""Deterministic B3/B4 role-resource parity: no provider calls or benchmark output."""

import pytest
from test_owned_adaptive_admission import installed

from incident_platform.experiments.adaptive_parity import check_b3_b4_role_parity


@pytest.mark.asyncio
async def test_exact_shared_b3_b4_profile_is_equal_without_a_campaign(monkeypatch) -> None:
    store, _storage, _value, adapter, _children = await installed(monkeypatch)
    frozen_b3 = store.profile.episode
    result = check_b3_b4_role_parity(frozen_b3, store.profile)

    assert result.status == "shared_resources_equal"
    assert result.mismatched_fields == ()
    assert not adapter.received


@pytest.mark.asyncio
async def test_local_profile_id_is_not_an_extra_intervention(monkeypatch) -> None:
    store, _storage, _value, _adapter, _children = await installed(monkeypatch)
    b3 = store.profile.episode.model_copy(update={"profile_id": "another-b3-identity"})

    result = check_b3_b4_role_parity(b3, store.profile)
    assert result.status == "shared_resources_equal"
    assert result.mismatched_fields == ()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("changed_field", "replacement"),
    [
        ("tool_policy", {"allowlist_version": "other-version"}),
        ("roles", ()),
        ("verifier", {}),
    ],
)
async def test_shared_resource_drift_is_not_comparable(
    monkeypatch, changed_field: str, replacement: object
) -> None:
    store, _storage, _value, adapter, _children = await installed(monkeypatch)
    b3 = store.profile.episode
    old = getattr(b3, changed_field)
    if changed_field == "roles":
        changed = replacement
    elif changed_field == "verifier":
        changed = old.model_copy(update={"timeout_ms": old.timeout_ms + 1})
    else:
        assert isinstance(replacement, dict)
        changed = old.model_copy(update=replacement)
    mutated = b3.model_copy(update={changed_field: changed})

    result = check_b3_b4_role_parity(mutated, store.profile)
    assert result.status == "not_comparable"
    assert changed_field in result.mismatched_fields
    assert store.profile.episode == b3
    assert not adapter.received


@pytest.mark.asyncio
async def test_physical_limit_drift_is_not_a_measured_efficiency_gain(monkeypatch) -> None:
    store, _storage, _value, adapter, _children = await installed(monkeypatch)
    b3 = store.profile.episode
    changed = b3.model_copy(update={"timeout_ms": b3.timeout_ms + 1})

    result = check_b3_b4_role_parity(changed, store.profile)
    assert result.status == "not_comparable"
    assert result.mismatched_fields == ("timeout_ms",)
    assert not adapter.received
