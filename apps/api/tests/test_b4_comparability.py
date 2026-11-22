"""Read-only B3/B4 common-factor comparison using original frozen config fixtures.

The tests do not execute either arm or imply an empirical paired result.
"""

from types import SimpleNamespace

import pytest
from neutral_matrix_fixtures import matrix
from pydantic import ValidationError

from incident_platform.experiments.b4_comparability import (
    _equal,
    inspect_b3_b4_comparability,
)
from incident_platform.experiments.b4_native_records import B4NativeConfigV7


def test_canonical_preflight_value_comparison_is_not_order_sensitive() -> None:
    assert _equal({"source": {"a": 1, "b": 2}}, {"source": {"b": 2, "a": 1}})
    assert not _equal({"seed_policy": "none"}, {"seed_policy": "provided"})


def test_b3_b4_preflight_flags_actual_drift_even_when_claimed_hash_equal(
    monkeypatch,
) -> None:
    plan, _source = matrix()
    b3 = next(item for item in plan.configs if item.configuration == "B3")
    assert b3.configuration_specific.kind == "fixed_roles"
    original = SimpleNamespace(
        reference_b3=b3,
        shared_factors_fingerprint=b3.shared_factors_fingerprint,
        workflow_profile=SimpleNamespace(
            adaptive=SimpleNamespace(episode=b3.configuration_specific.profile)
        ),
    )
    # Test just the comparison algorithm; exact config7 parsing/freeze is
    # independently enforced by B4NativeConfigV7 at the public boundary.
    monkeypatch.setattr(
        B4NativeConfigV7, "model_validate", lambda _value: original
    )
    matched = inspect_b3_b4_comparability(b3, original)
    assert matched.status == "resources_comparable"
    assert matched.research_status == "unverified"
    assert not matched.mismatched_factors

    other = b3.model_copy(update={"repetition_index": b3.repetition_index + 1})
    drift = inspect_b3_b4_comparability(other, original)
    assert drift.status == "not_comparable"
    assert "repetition_index" in drift.mismatched_factors

    forged = b3.model_copy(update={"shared_factors_fingerprint": b3.config_hash})
    # The typed source would normally reject this at parse time. The
    # application-level preflight still fails closed on the actual identity.
    with pytest.raises(ValidationError):
        inspect_b3_b4_comparability(forged, original)


def test_b3_b4_preflight_rejects_changed_initial_state_with_valid_new_hash(monkeypatch) -> None:
    from incident_platform.experiments.benchmark_config_identity import config_hash_v6

    plan, _source = matrix()
    b3 = next(item for item in plan.configs if item.configuration == "B3")
    specific = b3.configuration_specific
    declarations = specific.initial_state_declarations
    original = SimpleNamespace(
        reference_b3=b3,
        shared_factors_fingerprint=b3.shared_factors_fingerprint,
        workflow_profile=SimpleNamespace(adaptive=SimpleNamespace(episode=specific.profile)),
    )
    monkeypatch.setattr(B4NativeConfigV7, "model_validate", lambda _value: original)
    changed_declarations = declarations.model_copy(update={
        "routing_metadata": declarations.routing_metadata.model_copy(update={
            "rules_version": "candidate-state-rules-r2",
        }),
    })
    changed_specific = specific.model_copy(update={
        "initial_state_declarations": changed_declarations,
    })
    candidate = b3.model_copy(update={"configuration_specific": changed_specific})
    candidate = candidate.model_copy(update={"config_hash": config_hash_v6(candidate)})
    result = inspect_b3_b4_comparability(candidate, original)
    assert result.status == "not_comparable"
    assert "initial_state_declarations" in result.mismatched_factors
