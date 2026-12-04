"""StateBinding identity integrity, kept separate from source processing_steps/authority."""

import copy

import pytest
from sop_evaluation_test_data import sample_state_with_evidence

from incident_platform.sop.evaluation_sources import StateBinding as SopStateBinding
from incident_platform.state import (
    hash_incident_state,
    incident_state_json_bytes,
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


def test_state_link_matches_the_saved_state_format_and_hash() -> None:
    state = parse_incident_state(sample_state_with_evidence())
    before = incident_state_json_bytes(state)
    binding = bind_incident_state(state)
    assert SopStateBinding is StateBinding
    assert set(dump_state_binding(binding)["state_hash"]) == {
        "value",
        "hash_algorithm",
        "json_format",
    }
    assert binding.state_hash.value == hash_incident_state(state).value
    assert verify_state_binding(binding, state) == binding
    assert incident_state_json_bytes(state) == before
    assert not hasattr(binding, "trusted")


def test_reading_a_state_link_does_not_verify_saved_state() -> None:
    state = parse_incident_state(sample_state_with_evidence())
    raw = dump_state_binding(bind_incident_state(state))
    raw["state_hash"]["value"] = "0" * 64
    claim = parse_state_binding(raw)
    assert claim.state_hash.value == "0" * 64
    with pytest.raises(StateBindingValidationError) as rejected:
        verify_state_binding(claim, state)
    assert rejected.value.violations[0].code == "INPUT_IDENTITY_MISMATCH"


@pytest.mark.parametrize("field", ["run_id", "incident_id", "state_version"])
def test_state_link_rejects_a_different_id_or_version(field: str) -> None:
    document = sample_state_with_evidence()
    binding = bind_incident_state(document)
    document[field] = 1 if field == "state_version" else "synthetic-other"
    if field == "run_id":
        for ref in document["evidence_refs"]:
            ref["run_id"] = document[field]
    with pytest.raises(StateBindingValidationError):
        verify_state_binding(binding, document)


@pytest.mark.parametrize("field", ["schema_id", "schema_version"])
def test_state_link_requires_the_exact_state_format(field: str) -> None:
    raw = dump_state_binding(bind_incident_state(sample_state_with_evidence()))
    raw[field] = "other" if field == "schema_id" else "unexpected_format"
    with pytest.raises(StateBindingValidationError):
        parse_state_binding(raw)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("value", "A" * 64),
        ("value", "a" * 63),
        ("value", "a" * 65),
        ("value", "a" * 64 + "\n"),
        ("hash_algorithm", "sha256"),
        ("json_format", "sort-keys"),
        ("hash_fields", "wrong_fields_for_hash"),
    ],
)
def test_state_hash_reference_rejects_richer_or_different_wire_metadata(
    field: str, value: str
) -> None:
    raw = dump_state_binding(bind_incident_state(sample_state_with_evidence()))
    raw["state_hash"][field] = value
    with pytest.raises(StateBindingValidationError):
        parse_state_binding(raw)


@pytest.mark.parametrize("value", [True, -1, 2**53, None, 1.0])
def test_state_binding_version_is_strict_nonnegative_safe_integer(value: object) -> None:
    raw = dump_state_binding(bind_incident_state(sample_state_with_evidence()))
    raw["state_version"] = value
    with pytest.raises(StateBindingValidationError):
        parse_state_binding(raw)


def test_nested_and_root_model_extras_reject_before_serialization_without_values() -> None:
    binding = bind_incident_state(sample_state_with_evidence())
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


def test_state_link_rejects_unchecked_extra_fields() -> None:
    state = parse_incident_state(sample_state_with_evidence())
    with pytest.raises(StateBindingValidationError):
        bind_incident_state(state.model_copy(update={"authority_override": True}))


def test_state_binding_rejects_edits_and_requires_the_saved_state() -> None:
    raw = sample_state_with_evidence()
    binding = bind_incident_state(raw)
    exported = dump_state_binding(binding)
    exported["state_hash"]["value"] = "0" * 64
    assert binding.state_hash.value != "0" * 64
    untouched = copy.deepcopy(raw)
    verify_state_binding(binding, raw)
    assert raw == untouched


@pytest.mark.parametrize("raw", [None, [], "state"])
def test_state_link_requires_an_object(raw: object) -> None:
    with pytest.raises(StateBindingValidationError):
        parse_state_binding(raw)
