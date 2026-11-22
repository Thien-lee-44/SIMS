"""StateBinding identity integrity, kept separate from source provenance/authority."""

import copy

import pytest
from sop_evaluation_fixtures import fixture_state_document

from incident_platform.contracts.envelope import EnvelopeError
from incident_platform.sop.evaluation_sources import StateBinding as SopStateBinding
from incident_platform.state import (
    canonical_incident_state_bytes,
    hash_incident_state,
    parse_incident_state,
)
from incident_platform.state.binding import (
    StateBinding,
    StateBindingValidationError,
    bind_incident_state,
    dump_state_binding,
    parse_state_binding,
    verify_state_binding,
)


def test_binding_uses_one_shared_shape_and_unchanged_three_field_state_hash() -> None:
    state = parse_incident_state(fixture_state_document())
    before = canonical_incident_state_bytes(state)
    binding = bind_incident_state(state)
    assert SopStateBinding is StateBinding
    assert set(dump_state_binding(binding)["state_hash"]) == {
        "value",
        "hash_algorithm",
        "canonicalization_id",
    }
    assert binding.state_hash.value == hash_incident_state(state).value
    assert verify_state_binding(binding, state) == binding
    assert canonical_incident_state_bytes(state) == before
    assert not hasattr(binding, "trusted")


def test_binding_claim_parse_is_not_retained_state_integrity_verification() -> None:
    state = parse_incident_state(fixture_state_document())
    raw = dump_state_binding(bind_incident_state(state))
    raw["state_hash"]["value"] = "0" * 64
    claim = parse_state_binding(raw)
    assert claim.state_hash.value == "0" * 64
    with pytest.raises(StateBindingValidationError) as rejected:
        verify_state_binding(claim, state)
    assert rejected.value.violations[0].code == "INPUT_IDENTITY_MISMATCH"


@pytest.mark.parametrize("field", ["run_id", "incident_id", "state_version"])
def test_binding_cannot_be_reused_for_another_state_namespace_or_version(field: str) -> None:
    document = fixture_state_document()
    binding = bind_incident_state(document)
    document[field] = 1 if field == "state_version" else "synthetic-other"
    if field == "run_id":
        for ref in document["evidence_refs"]:
            ref["run_id"] = document[field]
    with pytest.raises(StateBindingValidationError):
        verify_state_binding(binding, document)


@pytest.mark.parametrize("field", ["schema_id", "schema_version"])
def test_binding_checks_exact_state_envelope(field: str) -> None:
    raw = dump_state_binding(bind_incident_state(fixture_state_document()))
    raw[field] = "other" if field == "schema_id" else "1.1.0"
    with pytest.raises(EnvelopeError):
        parse_state_binding(raw)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("value", "A" * 64),
        ("value", "a" * 63),
        ("value", "a" * 65),
        ("value", "a" * 64 + "\n"),
        ("hash_algorithm", "sha256"),
        ("canonicalization_id", "sort-keys"),
        ("projection_id", "invented-projection"),
    ],
)
def test_state_hash_reference_rejects_richer_or_different_wire_metadata(
    field: str, value: str
) -> None:
    raw = dump_state_binding(bind_incident_state(fixture_state_document()))
    raw["state_hash"][field] = value
    with pytest.raises(StateBindingValidationError):
        parse_state_binding(raw)


@pytest.mark.parametrize("value", [True, -1, 2**53, None, 1.0])
def test_state_binding_version_is_strict_nonnegative_safe_integer(value: object) -> None:
    raw = dump_state_binding(bind_incident_state(fixture_state_document()))
    raw["state_version"] = value
    with pytest.raises(StateBindingValidationError):
        parse_state_binding(raw)


def test_nested_and_root_model_extras_reject_before_serialization_without_values() -> None:
    binding = bind_incident_state(fixture_state_document())
    secret = "DO-NOT-DISCLOSE-BINDING-EXTRA"
    for forged in [
        binding.model_copy(update={"trusted": secret}),
        binding.model_copy(
            update={"state_hash": binding.state_hash.model_copy(update={"trusted": secret})}
        ),
    ]:
        with pytest.raises(StateBindingValidationError) as rejected:
            dump_state_binding(forged)
        assert "extra_forbidden" in {v.code for v in rejected.value.violations}
        assert secret not in str(rejected.value.to_dict())


def test_binding_factory_rejects_unchecked_retained_state_extras_without_old_reader_edits() -> None:
    state = parse_incident_state(fixture_state_document())
    with pytest.raises(StateBindingValidationError):
        bind_incident_state(state.model_copy(update={"authority_override": True}))


def test_binding_is_frozen_detached_and_requires_explicit_retained_state() -> None:
    raw = fixture_state_document()
    binding = bind_incident_state(raw)
    exported = dump_state_binding(binding)
    exported["state_hash"]["value"] = "0" * 64
    assert binding.state_hash.value != "0" * 64
    untouched = copy.deepcopy(raw)
    verify_state_binding(binding, raw)
    assert raw == untouched


@pytest.mark.parametrize("raw", [None, [], "state"])
def test_binding_rejects_non_object_claims(raw: object) -> None:
    with pytest.raises(StateBindingValidationError):
        parse_state_binding(raw)
