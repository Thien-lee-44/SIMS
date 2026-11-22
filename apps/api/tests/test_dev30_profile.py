"""Operator expansion preserves frozen synthetic factors, never dispatches a model."""

import json
from pathlib import Path

import pytest
import rfc8785
from observed_native_fixtures import ROOT, observed_template
from pydantic import ValidationError

from incident_platform.experiments.dev30_profile import (
    Dev30OperatorProfile,
    load_profile,
    profile_schema,
)
from incident_platform.experiments.observed_native_plan import (
    ObservedCampaignTemplate,
    build_observed_plans,
)


def compact_profile(template: ObservedCampaignTemplate) -> Dev30OperatorProfile:
    common = template.common_factors
    return Dev30OperatorProfile(
        suite_id=template.suite_id,
        dt_on_batch_id=template.dt_on_batch_id,
        dt_off_batch_id=template.dt_off_batch_id,
        model=common.model,
        transport=common.transport,
        inference=common.inference,
        evaluation=common.evaluation,
        acceptance_policy=common.acceptance.policy,
        assessor_timeout_ms=common.acceptance.assessor_timeout_ms,
        handoff_decision_requested=common.acceptance.handoff_decision_requested,
        tool_limits=common.resources.tool_limits,
        tool_policy=common.resources.tool_policy,
        tool_timeout_ms=common.resources.tool_timeout_ms,
        trace_limits=common.trace_limits,
        single_agent_prompt=template.single_agent_prompt,
        single_agent_instructions=template.single_agent_instructions,
        initial_state_declarations=template.initial_state_declarations,
        fixed_policy=template.fixed_policy,
        adaptive_policy=template.adaptive_policy,
        repetitions=template.repetitions,
    )


@pytest.fixture(scope="module")
def original() -> ObservedCampaignTemplate:
    return observed_template()


@pytest.fixture(scope="module")
def compact(original: ObservedCampaignTemplate) -> Dev30OperatorProfile:
    return compact_profile(original)


def test_full_template_is_preserved_without_source_expansion(
    tmp_path: Path,
    original: ObservedCampaignTemplate,
) -> None:
    # Existing full input needs no source lookup or normalization at load time.
    result = load_profile(original.model_dump_json(), tmp_path)
    assert result == original
    assert result.model_dump_json() == original.model_dump_json()


def test_compact_profile_preserves_all_240_frozen_cells(
    original: ObservedCampaignTemplate,
    compact: Dev30OperatorProfile,
    tmp_path: Path,
) -> None:
    expanded = load_profile(compact.model_dump_json(), ROOT)
    expected = build_observed_plans(ROOT, original)
    actual = build_observed_plans(ROOT, expanded)
    assert [len(plan.configs) for plan in actual] == [120, 120]
    for before, after in zip(expected, actual, strict=True):
        actual_bytes = rfc8785.dumps(after.model_dump(mode="json"))
        expected_bytes = rfc8785.dumps(before.model_dump(mode="json"))
        assert actual_bytes == expected_bytes
        # Retain exact offline proof in pytest's temporary directory for review/reuse.
        condition = after.configs[0].dt_condition
        (tmp_path / f"dt-{condition}-expected.json").write_bytes(expected_bytes)
        (tmp_path / f"dt-{condition}-actual.json").write_bytes(actual_bytes)
    # Expansion changes mechanical initial selectors only; explicit factors survive.
    assert compact_profile(expanded) == compact


@pytest.mark.parametrize("field", tuple(Dev30OperatorProfile.model_fields))
def test_research_choices_are_required(field: str, compact: Dev30OperatorProfile) -> None:
    document = compact.model_dump(mode="json")
    document.pop(field)
    with pytest.raises(ValidationError) as caught:
        load_profile(json.dumps(document), ROOT)
    assert any(
        error["type"] == "missing" and error["loc"] == (field,) for error in caught.value.errors()
    )


def test_profile_rejects_unknown_fields_without_echoing_values(
    compact: Dev30OperatorProfile,
) -> None:
    document = compact.model_dump(mode="json")
    document["credential"] = "do-not-echo-sentinel"
    with pytest.raises(ValidationError) as caught:
        load_profile(json.dumps(document), ROOT)
    assert "extra_forbidden" in str(caught.value)
    assert "do-not-echo-sentinel" not in str(caught.value)


def test_expansion_retains_existing_identity_gate(compact: Dev30OperatorProfile) -> None:
    document = compact.model_dump(mode="json")
    document["dt_off_batch_id"] = document["dt_on_batch_id"]
    with pytest.raises(ValidationError, match="separately immutable batch identities"):
        load_profile(json.dumps(document), ROOT)


def test_schema_exposes_no_synthetic_research_defaults() -> None:
    schema = profile_schema()
    required = schema["required"]
    assert isinstance(required, list)
    assert set(required) == set(Dev30OperatorProfile.model_fields)
    assert "schema_id" not in Dev30OperatorProfile.model_fields
