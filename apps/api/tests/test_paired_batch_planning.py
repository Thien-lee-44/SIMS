"""REPRO-01 v2 config production: frozen inputs only, no runner/provider execution."""

import copy
import json
from collections.abc import ItemsView, Iterator
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic import ConfigDict, Field, PrivateAttr, ValidationError, field_serializer
from test_b1_pilot_runner import (
    CATALOG,
    ORIGIN,
    REPO_SCENARIOS,
    SCENARIO_IDS,
    make_plan,
)
from test_experiment_identities import rejection_codes, source_doc

from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.experiments import identities as identities_module
from incident_platform.experiments import pilot_batch as batch_module
from incident_platform.experiments import scenario_inputs as scenario_inputs_module
from incident_platform.experiments.batch import PlannedInstance, plan_configs
from incident_platform.experiments.identities import (
    hash_event_sequence,
    validate_planned_replay_timestamps,
    verify_experiment_identities,
)
from incident_platform.experiments.pilot_batch import PilotBatchPlanV2, plan_configs_v2
from incident_platform.experiments.pilot_records import (
    ComputedIdentity,
    ExperimentConfigV2,
    InferenceFactorV2,
    ReplayFactor,
    dump_experiment_config_v2,
    load_experiment_config_v2_json,
)
from incident_platform.experiments.records import ExperimentRecordError, load_experiment_config_json
from incident_platform.scenario.catalog import (
    ReleaseSelectionError,
    ValidatedCatalog,
    load_seed_catalog,
    select_catalog_release,
)
from incident_platform.scenario.loader import parse_scenario
from incident_platform.scenario.model import (
    EvidenceInjectionEvent,
    EvidenceInput,
    EvidenceVariant,
    ScenarioDefinition,
)
from incident_platform.scenario.variants import (
    GeneratedVariant,
    ScenarioBaseArtifact,
    generate_variant,
)

# Any: negative tests deliberately edit heterogeneous nested plan/source documents.
Doc = dict[str, Any]


def make_v2_plan(**changes: object) -> PilotBatchPlanV2:
    doc = make_plan().model_dump(mode="python", exclude_unset=True)
    doc["common_factors"]["replay"] = {
        "origin_policy": "fixed-utc-r1",
        "replay_origin": ORIGIN.isoformat(),
    }
    doc.update(changes)
    return PilotBatchPlanV2.model_validate(doc)


def selected_source(
    config: ExperimentConfigV2, catalog: ValidatedCatalog = CATALOG
) -> ScenarioDefinition:
    scenario = config.scenario
    seed = catalog.find(scenario.scenario_id, scenario.scenario_version)
    assert seed is not None
    return generate_variant(seed.base, scenario.evidence_variant).instance


def test_factory_preserves_plan_order_repetition_seeds_and_resolved_input_links() -> None:
    instances = (
        PlannedInstance(
            scenario_id=SCENARIO_IDS[1], scenario_version="r2", evidence_variant="duplicate"
        ),
        PlannedInstance(
            scenario_id=SCENARIO_IDS[0], scenario_version="r1", evidence_variant="delayed"
        ),
        PlannedInstance(
            scenario_id=SCENARIO_IDS[0], scenario_version="r1", evidence_variant="clean"
        ),
    )
    plan = make_v2_plan(
        instances=instances, repetitions=3, seeds=(11, 12, None), declared_seed_support="supported"
    )
    configs = plan_configs_v2(plan, CATALOG)
    assert [
        (
            c.scenario.scenario_id,
            c.scenario.scenario_version,
            c.scenario.evidence_variant,
            c.repetition_index,
            c.randomness.requested_seed,
        )
        for c in configs
    ] == [
        (p.scenario_id, p.scenario_version, p.evidence_variant, repetition, seed)
        for p in instances
        for repetition, seed in enumerate((11, 12, None), 1)
    ]
    for config in configs:
        source = selected_source(config)
        verified = verify_experiment_identities(config, source, replay_origin=ORIGIN)
        assert isinstance(config.config_hash, ComputedIdentity)
        assert isinstance(config.shared_factors_fingerprint, ComputedIdentity)
        assert isinstance(config.scenario.event_sequence_identity, ComputedIdentity)
        assert verified.config_hash == config.config_hash
        assert config.common_factors == plan.common_factors
        assert config.configuration_specific.prompt == plan.prompt
        assert (
            load_experiment_config_v2_json(json.dumps(dump_experiment_config_v2(config))) == config
        )
        assert config.common_factors.evaluation.status == "unresolved"
    assert plan_configs_v2(plan, CATALOG) == configs


def test_factory_reuses_each_base_and_variant_across_repetitions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = make_v2_plan(
        instances=(
            PlannedInstance(
                scenario_id=SCENARIO_IDS[0], scenario_version="r1", evidence_variant="clean"
            ),
            PlannedInstance(
                scenario_id=SCENARIO_IDS[0], scenario_version="r1", evidence_variant="duplicate"
            ),
        ),
        repetitions=3,
        seeds=(1, 2, 3),
    )
    base_reads: list[object] = []
    generated: list[tuple[str, str]] = []
    read_base = scenario_inputs_module.parse_scenario_base
    generate = batch_module.generate_variant

    def tracked_base(artifact: object) -> ScenarioBaseArtifact:
        base_reads.append(artifact)
        return read_base(artifact)

    def tracked_generate(base: ScenarioBaseArtifact, variant: EvidenceVariant) -> GeneratedVariant:
        generated.append((base.scenario_id, variant))
        return generate(base, variant)

    monkeypatch.setattr(scenario_inputs_module, "parse_scenario_base", tracked_base)
    monkeypatch.setattr(batch_module, "generate_variant", tracked_generate)
    assert len(plan_configs_v2(plan, CATALOG)) == 6
    assert len(base_reads) == 1
    assert generated == [(SCENARIO_IDS[0], "clean"), (SCENARIO_IDS[0], "duplicate")]


def test_planned_redelivery_is_not_replaced_by_deduplicated_b1_input() -> None:
    plan = make_v2_plan(
        instances=(
            PlannedInstance(
                scenario_id=SCENARIO_IDS[0], scenario_version="r1", evidence_variant="duplicate"
            ),
        )
    )
    (config,) = plan_configs_v2(plan, CATALOG)
    source = selected_source(config)
    doc = source.model_dump(mode="json", exclude_unset=True)
    seen: set[str] = set()
    events = []
    for event in doc["events"]:
        evidence_id = event["evidence_input"]["evidence_id"]
        if evidence_id not in seen:
            event["sequence"] = len(events) + 1
            events.append(event)
            seen.add(evidence_id)
    assert len(events) < len(doc["events"])
    doc["events"] = events
    assert config.scenario.event_sequence_identity == hash_event_sequence(source)
    assert config.scenario.event_sequence_identity != hash_event_sequence(parse_scenario(doc))


def test_history_and_explicit_release_produce_the_same_configs_without_latest_fallback() -> None:
    plan = make_v2_plan()
    selected = select_catalog_release(CATALOG, ((SCENARIO_IDS[0], "r1"),))
    legacy_release = plan_configs_v2(plan, selected)
    assert legacy_release == plan_configs_v2(plan, CATALOG)
    newer = plan.model_copy(
        update={
            "instances": (
                PlannedInstance(
                    scenario_id=SCENARIO_IDS[0], scenario_version="r2", evidence_variant="clean"
                ),
            )
        }
    )
    newer_configs = plan_configs_v2(newer, CATALOG)
    assert legacy_release[0].config_id == f"{SCENARIO_IDS[0]}.r1.clean.rep1"
    assert newer_configs[0].config_id == f"{SCENARIO_IDS[0]}.r2.clean.rep1"
    assert legacy_release[0].config_hash != newer_configs[0].config_hash
    with pytest.raises(ReleaseSelectionError) as caught:
        plan_configs_v2(newer, selected)
    assert caught.value.code == "RELEASE_SCENARIO_NOT_FOUND"


@pytest.mark.parametrize("variants", [("clean", "clean"), ("missing", "duplicate")])
def test_mixed_revisions_of_a_base_fail_before_generation(
    variants: tuple[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = make_v2_plan(
        instances=(
            PlannedInstance(
                scenario_id=SCENARIO_IDS[0], scenario_version="r1", evidence_variant=variants[0]
            ),
            PlannedInstance(
                scenario_id=SCENARIO_IDS[1], scenario_version="r2", evidence_variant="clean"
            ),
            PlannedInstance(
                scenario_id=SCENARIO_IDS[0], scenario_version="r2", evidence_variant=variants[1]
            ),
        )
    )

    def unexpected_generation(*args: object, **kwargs: object) -> None:
        pytest.fail("mixed revisions reached source generation")

    monkeypatch.setattr(batch_module, "generate_variant", unexpected_generation)
    with pytest.raises(ReleaseSelectionError) as caught:
        plan_configs_v2(plan, CATALOG)
    assert caught.value.code == "MULTIPLE_BASE_REVISIONS"


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ({"seeds": ()}, "SEED_SCHEDULE_MISMATCH"),
        ({"repetitions": 0}, "greater_than_equal"),
        ({"repetitions": 11}, "less_than_equal"),
        ({"seeds": (True,)}, "int_type"),
        ({"instances": ()}, "too_short"),
        ({"undeclared": "must-not-disappear"}, "extra_forbidden"),
    ],
)
def test_unchecked_plan_is_detached_and_revalidated(change: Doc, code: str) -> None:
    plan = make_v2_plan().model_copy(update=change)
    assert code in rejection_codes(lambda: plan_configs_v2(plan, CATALOG))


def test_duplicate_instances_and_hidden_nested_plan_fields_are_rejected() -> None:
    plan = make_v2_plan()
    duplicate = plan.model_copy(update={"instances": plan.instances * 2})
    assert "DUPLICATE_INSTANCE" in rejection_codes(lambda: plan_configs_v2(duplicate, CATALOG))
    hidden = plan.instances[0].model_copy(update={"gold": "untrusted"})
    unsafe = plan.model_copy(update={"instances": (hidden,)})
    assert "extra_forbidden" in rejection_codes(lambda: plan_configs_v2(unsafe, CATALOG))
    hidden_common = plan.common_factors.model_copy(update={"secret": "untrusted"})
    unsafe = plan.model_copy(update={"common_factors": hidden_common})
    assert "extra_forbidden" in rejection_codes(lambda: plan_configs_v2(unsafe, CATALOG))
    invalid_prompt = plan.prompt.model_copy(update={"prompt_version": b"bytes"})
    unsafe = plan.model_copy(update={"prompt": invalid_prompt})
    assert "string_type" in rejection_codes(lambda: plan_configs_v2(unsafe, CATALOG))


def test_source_copy_is_revalidated_before_projection_without_mutating_history() -> None:
    history = load_seed_catalog(REPO_SCENARIOS)
    seed = history.find(SCENARIO_IDS[0], "r1")
    assert seed is not None
    original = seed.base
    unsafe = original.model_copy(update={"undeclared": "not a schema field"})
    object.__setattr__(seed, "base", unsafe)
    assert "extra_forbidden" in rejection_codes(lambda: plan_configs_v2(make_v2_plan(), history))
    assert "undeclared" not in vars(original)
    assert CATALOG.find(SCENARIO_IDS[0], "r1").base == original


@pytest.mark.parametrize("bad_version", ["1.0.1", "3.0.0"])
def test_unsupported_selected_source_version_is_rejected(bad_version: str) -> None:
    history = load_seed_catalog(REPO_SCENARIOS)
    seed = history.find(SCENARIO_IDS[0], "r1")
    assert seed is not None
    object.__setattr__(seed, "base", seed.base.model_copy(update={"schema_version": bad_version}))
    assert "UNSUPPORTED_SCHEMA_VERSION" in rejection_codes(
        lambda: plan_configs_v2(make_v2_plan(), history)
    )


def test_unsafe_nested_evidence_is_revalidated_before_variant_generation() -> None:
    history = load_seed_catalog(REPO_SCENARIOS)
    seed = history.find(SCENARIO_IDS[0], "r1")
    assert seed is not None
    event = seed.base.events[0]
    evidence = event.evidence_input.model_copy(update={"quality": None})
    base = seed.base.model_copy(
        update={
            "events": (event.model_copy(update={"evidence_input": evidence}), *seed.base.events[1:])
        }
    )
    object.__setattr__(seed, "base", base)
    assert "NULL_NOT_ALLOWED" in rejection_codes(lambda: plan_configs_v2(make_v2_plan(), history))


def test_changed_source_content_changes_all_derived_identities_under_same_labels() -> None:
    plan = make_v2_plan()
    (before,) = plan_configs_v2(plan, CATALOG)
    history = load_seed_catalog(REPO_SCENARIOS)
    seed = history.find(SCENARIO_IDS[0], "r1")
    assert seed is not None
    doc = seed.base.model_dump(mode="python", exclude_unset=True)
    doc["events"][0]["evidence_input"]["payload"] = {"reading": "changed source content"}
    changed_base = seed.base.model_copy(
        update={"events": type(seed.base).model_validate(doc).events}
    )
    object.__setattr__(seed, "base", changed_base)
    (after,) = plan_configs_v2(plan, history)
    assert before.config_id == after.config_id
    assert before.scenario.scenario_id == after.scenario.scenario_id
    assert before.scenario.scenario_version == after.scenario.scenario_version
    assert before.scenario.event_sequence_identity != after.scenario.event_sequence_identity
    assert before.config_hash != after.config_hash
    assert before.shared_factors_fingerprint != after.shared_factors_fingerprint


@pytest.mark.parametrize(
    ("field", "value", "versions"),
    [
        ("scenario_id", "another-base", []),
        ("scenario_version", "r99", ["r99"]),
    ],
)
def test_inconsistent_selected_source_identity_cannot_replace_planned_base(
    field: str,
    value: str,
    versions: list[str],
) -> None:
    history = load_seed_catalog(REPO_SCENARIOS)
    seed = history.find(SCENARIO_IDS[0], "r1")
    assert seed is not None
    object.__setattr__(seed, "base", seed.base.model_copy(update={field: value}))
    with pytest.raises(ReleaseSelectionError) as caught:
        plan_configs_v2(make_v2_plan(), history)
    assert caught.value.code == "RELEASE_SCENARIO_NOT_FOUND"
    assert caught.value.detail["available_versions"] == versions


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ({"replay_origin": None}, "INVALID_TIMESTAMP"),
        ({"replay_origin": "2026-10-22T02:00:00"}, "INVALID_TIMESTAMP"),
        ({"origin_policy": "current-clock"}, "literal_error"),
    ],
)
def test_required_replay_factor_is_never_defaulted(change: Doc, code: str) -> None:
    plan = make_v2_plan()
    factor = plan.common_factors.replay.model_copy(update=change)
    unsafe = plan.model_copy(
        update={"common_factors": plan.common_factors.model_copy(update={"replay": factor})}
    )
    assert code in rejection_codes(lambda: plan_configs_v2(unsafe, CATALOG))


def test_frozen_origin_overflow_fails_before_config_production(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    doc = make_v2_plan().model_dump(mode="python", exclude_unset=True)
    doc["common_factors"]["replay"]["replay_origin"] = "9999-12-31T23:59:59.999999Z"
    plan = PilotBatchPlanV2.model_validate(doc)

    def unexpected_hash(*args: object, **kwargs: object) -> None:
        pytest.fail("out-of-range planned timestamps reached config hashing")

    monkeypatch.setattr(batch_module, "hash_event_sequence", unexpected_hash)
    assert "TIMESTAMP_OUT_OF_RANGE" in rejection_codes(lambda: plan_configs_v2(plan, CATALOG))


def test_frozen_timestamp_validation_is_not_an_actual_environment_comparison(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_actual_environment(*args: object, **kwargs: object) -> None:
        pytest.fail("pure config production attempted an actual environment verification")

    monkeypatch.setattr(identities_module, "verify_replay_origin", no_actual_environment)
    assert len(plan_configs_v2(make_v2_plan(), CATALOG)) == 1
    source = parse_scenario(source_doc(single=True))
    factor = ReplayFactor(origin_policy="fixed-utc-r1", replay_origin="2026-10-22T09:00:00+07:00")
    assert validate_planned_replay_timestamps(factor, source) == "2026-10-22T02:00:00.000000Z"
    bad = factor.model_copy(update={"replay_origin": None})
    assert "INVALID_TIMESTAMP" in rejection_codes(
        lambda: validate_planned_replay_timestamps(bad, source)
    )


def test_omitted_seed_policy_presence_and_caller_values_remain_unchanged() -> None:
    plan = make_v2_plan()
    before = plan.model_dump(mode="python", exclude_unset=True)
    (omitted,) = plan_configs_v2(plan, CATALOG)
    explicit_doc = copy.deepcopy(before)
    explicit_doc["common_factors"]["inference"]["seed_policy"] = plan.seed_policy
    explicit_plan = PilotBatchPlanV2.model_validate(explicit_doc)
    (explicit,) = plan_configs_v2(explicit_plan, CATALOG)
    assert "seed_policy" not in dump_experiment_config_v2(omitted)["common_factors"]["inference"]
    assert explicit.common_factors.inference.seed_policy == plan.seed_policy
    assert explicit.shared_factors_fingerprint == omitted.shared_factors_fingerprint
    assert explicit.config_hash != omitted.config_hash
    assert plan.model_dump(mode="python", exclude_unset=True) == before


@pytest.mark.parametrize(
    ("policy", "seed", "allowed"),
    [
        ("supported", 11, True),
        ("unsupported", None, True),
        ("unknown", 11, True),
        ("provider_managed", 11, True),
        ("unsupported", 11, False),
    ],
)
def test_requested_seed_semantics_do_not_invent_provider_observations(
    policy: str,
    seed: int | None,
    allowed: bool,
) -> None:
    plan = make_v2_plan(declared_seed_support=policy, seeds=(seed,))
    if allowed:
        (config,) = plan_configs_v2(plan, CATALOG)
        assert config.randomness.declared_seed_support == policy
        assert config.randomness.requested_seed == seed
    else:
        assert "SEED_NOT_SUPPORTED" in rejection_codes(lambda: plan_configs_v2(plan, CATALOG))


def test_legacy_plan_requires_explicit_v2_replay_factor_and_is_not_upgraded() -> None:
    legacy = make_plan()
    before = tuple(c.model_dump_json() for c in plan_configs(legacy, CATALOG))
    with pytest.raises(ExperimentRecordError) as caught:
        plan_configs_v2(cast(PilotBatchPlanV2, legacy), CATALOG)
    assert any(
        v.code == "missing" and v.loc == ("common_factors", "replay")
        for v in caught.value.violations
    )
    assert tuple(c.model_dump_json() for c in plan_configs(legacy, CATALOG)) == before
    (config,) = plan_configs_v2(make_v2_plan(), CATALOG)
    assert config.config_id == plan_configs(legacy, CATALOG)[0].config_id
    assert "UNSUPPORTED_SCHEMA_VERSION" in rejection_codes(
        lambda: load_experiment_config_json(json.dumps(dump_experiment_config_v2(config)))
    )


@pytest.mark.parametrize("upper", [False, True])
def test_ambiguous_or_casefold_colliding_config_ids_are_rejected(
    tmp_path: Path, upper: bool
) -> None:
    base = json.loads((REPO_SCENARIOS / "fire" / SCENARIO_IDS[0] / "r1.json").read_text("utf-8"))
    planned = []
    for scenario_id, revision in (("fire-a", "r1.B" if upper else "r1.b"), ("fire-a.r1", "b")):
        folder = tmp_path / "fire" / scenario_id
        folder.mkdir(parents=True)
        (folder / f"{revision}.json").write_text(
            json.dumps(base | {"scenario_id": scenario_id, "scenario_version": revision}),
            encoding="utf-8",
        )
        planned.append(
            PlannedInstance(
                scenario_id=scenario_id, scenario_version=revision, evidence_variant="clean"
            )
        )
    with pytest.raises(ValueError, match="share the config identity"):
        plan_configs_v2(make_v2_plan(instances=tuple(planned)), load_seed_catalog(tmp_path))


def test_long_version_aware_ids_reuse_the_legacy_hash_fallback(tmp_path: Path) -> None:
    base = json.loads((REPO_SCENARIOS / "fire" / SCENARIO_IDS[0] / "r1.json").read_text("utf-8"))
    scenario_id = "fire-" + "x" * 106
    folder = tmp_path / "fire" / scenario_id
    folder.mkdir(parents=True)
    (folder / "r1.json").write_text(
        json.dumps(base | {"scenario_id": scenario_id}), encoding="utf-8"
    )
    instances = (
        PlannedInstance(
            scenario_id=scenario_id, scenario_version="r1", evidence_variant="stale_irrelevant"
        ),
    )
    history = load_seed_catalog(tmp_path)
    legacy = make_plan(repetitions=2).model_copy(update={"instances": instances})
    plan = make_v2_plan(instances=instances, repetitions=2, seeds=(None, None))
    configs = plan_configs_v2(plan, history)
    assert [c.config_id for c in configs] == [c.config_id for c in plan_configs(legacy, history)]
    assert configs[0].config_id.startswith("cfg-") and len(configs[0].config_id) == 44
    assert configs[0].config_id != configs[1].config_id


def test_permissive_plan_model_extras_are_rejected_at_factory_boundary() -> None:
    class PermissivePlan(PilotBatchPlanV2):
        model_config = ConfigDict(extra="allow", frozen=True)

    doc = make_v2_plan().model_dump(mode="python", exclude_unset=True)
    source = PermissivePlan.model_validate(doc | {"gold": "must-not-enter-config"})
    with pytest.raises(ExperimentRecordError) as caught:
        plan_configs_v2(source, CATALOG)
    assert any(v.code == "extra_forbidden" and v.loc == ("gold",) for v in caught.value.violations)


@pytest.mark.parametrize("kind", ["instance", "inference"])
@pytest.mark.parametrize("excluded", [False, True])
@pytest.mark.parametrize("explicit", [False, True])
def test_nested_subclass_plan_fields_reach_the_exact_reader(
    kind: str, excluded: bool, explicit: bool
) -> None:
    class ExtendedInstance(PlannedInstance):
        unregistered_policy: str = Field(default="cannot-drop", exclude=excluded)

    class ExtendedInference(InferenceFactorV2):
        unregistered_policy: str = Field(default="cannot-drop", exclude=excluded)

    plan = make_v2_plan()
    mapping = plan.model_dump(mode="python", exclude_unset=True)
    if kind == "instance":
        original = plan.instances[0].model_dump(mode="python", exclude_unset=True)
        extended = ExtendedInstance.model_validate(
            original | ({"unregistered_policy": "cannot-drop"} if explicit else {})
        )
        unsafe = plan.model_copy(update={"instances": (extended,)})
        mapping["instances"][0]["unregistered_policy"] = "cannot-drop"
        loc = ("instances", 0, "unregistered_policy")
    else:
        original = plan.common_factors.inference.model_dump(mode="python", exclude_unset=True)
        extended = ExtendedInference.model_validate(
            original | ({"unregistered_policy": "cannot-drop"} if explicit else {})
        )
        common = plan.common_factors.model_copy(update={"inference": extended})
        unsafe = plan.model_copy(update={"common_factors": common})
        mapping["common_factors"]["inference"]["unregistered_policy"] = "cannot-drop"
        loc = ("common_factors", "inference", "unregistered_policy")
    with pytest.raises(ValidationError):
        PilotBatchPlanV2.model_validate(mapping)
    with pytest.raises(ExperimentRecordError) as caught:
        plan_configs_v2(unsafe, CATALOG)
    assert any(v.code == "extra_forbidden" and v.loc == loc for v in caught.value.violations)
    assert extended.unregistered_policy == "cannot-drop"
    assert ("unregistered_policy" in extended.model_fields_set) == explicit


@pytest.mark.parametrize("kind", ["event", "evidence"])
@pytest.mark.parametrize("excluded", [False, True])
@pytest.mark.parametrize("explicit", [False, True])
def test_nested_subclass_source_fields_are_not_dropped_before_validation(
    kind: str,
    excluded: bool,
    explicit: bool,
) -> None:
    class ExtendedEvent(EvidenceInjectionEvent):
        unregistered_policy: str = Field(default="cannot-drop", exclude=excluded)

    class ExtendedEvidence(EvidenceInput):
        unregistered_policy: str = Field(default="cannot-drop", exclude=excluded)

    history = load_seed_catalog(REPO_SCENARIOS)
    seed = history.find(SCENARIO_IDS[0], "r1")
    assert seed is not None
    event = seed.base.events[0]
    if kind == "event":
        extended = ExtendedEvent.model_validate(
            event.model_dump(mode="python", exclude_unset=True)
            | ({"unregistered_policy": "cannot-drop"} if explicit else {})
        )
        loc = ("events", 0, "unregistered_policy")
    else:
        evidence = ExtendedEvidence.model_validate(
            event.evidence_input.model_dump(mode="python", exclude_unset=True)
            | ({"unregistered_policy": "cannot-drop"} if explicit else {})
        )
        extended = event.model_copy(update={"evidence_input": evidence})
        loc = ("events", 0, "evidence_input", "unregistered_policy")
    copied = seed.base.model_copy(update={"events": (extended, *seed.base.events[1:])})
    object.__setattr__(seed, "base", copied)
    with pytest.raises(ArtifactRejectedError) as caught:
        plan_configs_v2(make_v2_plan(), history)
    assert any(v.code == "extra_forbidden" and v.loc == loc for v in caught.value.violations)


def test_declared_transient_private_cache_preserves_registered_omission_and_hashes() -> None:
    class CachedInference(InferenceFactorV2):
        _cache: dict[str, object] = PrivateAttr(default_factory=dict)

    plan = make_v2_plan()
    raw = plan.common_factors.inference.model_dump(mode="python", exclude_unset=True)
    inference = CachedInference.model_validate(raw)
    inference._cache["self"] = inference._cache
    inference._cache["diagnostic"] = "must-not-enter-config"
    cached = plan.model_copy(
        update={"common_factors": plan.common_factors.model_copy(update={"inference": inference})}
    )
    expected = plan_configs_v2(plan, CATALOG)
    actual = plan_configs_v2(cached, CATALOG)
    assert actual == expected
    assert "seed_policy" not in dump_experiment_config_v2(actual[0])["common_factors"]["inference"]
    assert "seed_policy" not in inference.model_fields_set
    assert inference._cache["self"] is inference._cache
    assert inference._cache["diagnostic"] == "must-not-enter-config"


@pytest.mark.parametrize(
    ("attribute", "value", "code"),
    [
        ("__pydantic_fields_set__", ["timeout_ms"], "INVALID_JSON_VALUE"),
        ("__pydantic_fields_set__", {"unknown"}, "INVALID_JSON_VALUE"),
        ("__pydantic_extra__", ["arbitrary"], "INVALID_JSON_VALUE"),
        ("__pydantic_extra__", {1: "arbitrary"}, "INVALID_JSON_VALUE"),
        ("__pydantic_private__", ["arbitrary"], "INVALID_JSON_VALUE"),
        ("__pydantic_private__", {"_injected": "unregistered"}, "extra_forbidden"),
    ],
)
def test_malformed_or_injected_pydantic_metadata_is_rejected(
    attribute: str,
    value: object,
    code: str,
) -> None:
    plan = make_v2_plan()
    inference = plan.common_factors.inference.model_copy()
    object.__setattr__(inference, attribute, value)
    unsafe = plan.model_copy(
        update={"common_factors": plan.common_factors.model_copy(update={"inference": inference})}
    )
    assert code in rejection_codes(lambda: plan_configs_v2(unsafe, CATALOG))


def test_model_serializer_cannot_replace_explicit_null_with_a_valid_seed_policy() -> None:
    class MaskingInference(InferenceFactorV2):
        @field_serializer("seed_policy")
        def _hide_null(self, value: object) -> str:
            return "test-seeds-r1"

    plan = make_v2_plan()
    inference = MaskingInference.model_validate(
        plan.common_factors.inference.model_dump(mode="python", exclude_unset=True)
    )
    unsafe_inference = inference.model_copy(update={"seed_policy": None})
    unsafe = plan.model_copy(
        update={
            "common_factors": plan.common_factors.model_copy(update={"inference": unsafe_inference})
        }
    )
    assert "NULL_NOT_ALLOWED" in rejection_codes(lambda: plan_configs_v2(unsafe, CATALOG))


def test_valid_list_plan_inputs_remain_detached_and_preserve_hashes() -> None:
    plan = make_v2_plan()
    original_list = list(plan.instances)
    unsafe = plan.model_copy(update={"instances": original_list})
    assert plan_configs_v2(unsafe, CATALOG) == plan_configs_v2(plan, CATALOG)
    assert original_list == list(plan.instances)
    assert unsafe.instances is original_list


@pytest.mark.parametrize(
    "attribute", ["__pydantic_fields_set__", "__pydantic_extra__", "__pydantic_private__"]
)
def test_missing_model_metadata_is_a_structured_rejection(attribute: str) -> None:
    plan = make_v2_plan()
    inference = plan.common_factors.inference.model_copy()
    object.__delattr__(inference, attribute)
    unsafe = plan.model_copy(
        update={"common_factors": plan.common_factors.model_copy(update={"inference": inference})}
    )
    assert "INVALID_JSON_VALUE" in rejection_codes(lambda: plan_configs_v2(unsafe, CATALOG))


@pytest.mark.parametrize(
    "tamper", ["stored-unset", "present-missing", "missing-unset", "required-unset"]
)
def test_inconsistent_original_seed_policy_presence_cannot_produce_clean_configs(
    tamper: str,
) -> None:
    plan = make_v2_plan()
    original = plan.model_dump(mode="python", exclude_unset=True)
    expected = plan_configs_v2(plan, CATALOG)
    inference = plan.common_factors.inference.model_copy()
    if tamper == "stored-unset":
        object.__setattr__(inference, "seed_policy", "changed-policy")
    elif tamper == "present-missing":
        inference = inference.model_copy(update={"seed_policy": None})
        object.__delattr__(inference, "seed_policy")
    elif tamper == "missing-unset":
        object.__delattr__(inference, "seed_policy")
    else:
        inference.model_fields_set.remove("timeout_ms")
    stored = dict(vars(inference))
    present = set(inference.model_fields_set)
    unsafe = plan.model_copy(
        update={"common_factors": plan.common_factors.model_copy(update={"inference": inference})}
    )
    with pytest.raises(ExperimentRecordError) as caught:
        plan_configs_v2(unsafe, CATALOG)
    field = (
        "__pydantic_fields_set__"
        if tamper == "present-missing"
        else "timeout_ms"
        if tamper == "required-unset"
        else "seed_policy"
    )
    assert any(
        v.code == "INVALID_JSON_VALUE" and v.loc == ("common_factors", "inference", field)
        for v in caught.value.violations
    )
    assert vars(inference) == stored
    assert inference.model_fields_set == present
    assert plan.model_dump(mode="python", exclude_unset=True) == original
    assert plan_configs_v2(plan, CATALOG) == expected


def test_subclass_registered_seed_default_cannot_override_registered_unset_default() -> None:
    class ChangedDefaultInference(InferenceFactorV2):
        seed_policy: str | None = "changed-policy"

    plan = make_v2_plan()
    inference = ChangedDefaultInference.model_validate(
        plan.common_factors.inference.model_dump(mode="python", exclude_unset=True)
    )
    assert "seed_policy" not in inference.model_fields_set
    unsafe = plan.model_copy(
        update={"common_factors": plan.common_factors.model_copy(update={"inference": inference})}
    )
    assert "INVALID_JSON_VALUE" in rejection_codes(lambda: plan_configs_v2(unsafe, CATALOG))
    assert inference.seed_policy == "changed-policy"


def test_selected_source_quality_cannot_be_hidden_by_unset_presence_metadata() -> None:
    history = load_seed_catalog(REPO_SCENARIOS)
    seed = history.find(SCENARIO_IDS[0], "r1")
    assert seed is not None
    original = seed.base.model_dump(mode="python", exclude_unset=True)
    event = seed.base.events[0]
    evidence = event.evidence_input.model_copy(update={"quality": {"diagnostic": "source"}})
    evidence.model_fields_set.remove("quality")
    copied = seed.base.model_copy(
        update={
            "events": (event.model_copy(update={"evidence_input": evidence}), *seed.base.events[1:])
        }
    )
    object.__setattr__(seed, "base", copied)
    assert "INVALID_JSON_VALUE" in rejection_codes(lambda: plan_configs_v2(make_v2_plan(), history))
    assert evidence.quality == {"diagnostic": "source"}
    assert "quality" not in evidence.model_fields_set
    assert (
        event.evidence_input.model_dump(mode="python", exclude_unset=True)
        == original["events"][0]["evidence_input"]
    )


@pytest.mark.parametrize(
    "attribute",
    ["__pydantic_fields_set__", "__pydantic_extra__", "__pydantic_private__", "__dict__"],
)
def test_hostile_model_metadata_containers_are_rejected_without_callbacks(attribute: str) -> None:
    calls: list[str] = []

    class HostileSet(set[str]):
        def __iter__(self) -> Iterator[str]:
            calls.append("set-iterator")
            raise AssertionError("private-callback-message")

    class HostileDict(dict[str, object]):
        def __iter__(self) -> Iterator[str]:
            calls.append("dict-iterator")
            raise AssertionError("private-callback-message")

        def items(self) -> ItemsView[str, object]:
            calls.append("dict-items")
            raise AssertionError("private-callback-message")

    plan = make_v2_plan()
    inference = plan.common_factors.inference.model_copy()
    unsafe = plan.model_copy(
        update={"common_factors": plan.common_factors.model_copy(update={"inference": inference})}
    )
    hostile = (
        HostileSet(inference.model_fields_set)
        if attribute == "__pydantic_fields_set__"
        else HostileDict(vars(inference) if attribute == "__dict__" else {})
    )
    object.__setattr__(inference, attribute, hostile)
    with pytest.raises(ExperimentRecordError) as caught:
        plan_configs_v2(unsafe, CATALOG)
    assert any(v.code == "INVALID_JSON_VALUE" for v in caught.value.violations)
    assert "private-callback-message" not in str(caught.value.to_dict())
    assert calls == []
    assert getattr(inference, attribute) is hostile
