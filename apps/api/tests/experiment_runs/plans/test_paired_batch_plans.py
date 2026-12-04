"""Build run settings from selected cases without starting the runner."""

import copy
import json
from collections.abc import ItemsView, Iterator
from pathlib import Path
from typing import Any

import pytest
from pydantic import ConfigDict, Field, PrivateAttr, ValidationError, field_serializer
from test_raw_evidence_runs import (
    CATALOG,
    ORIGIN,
    REPO_SCENARIOS,
    SCENARIO_IDS,
    make_plan,
)
from test_run_ids_and_hashes import rejection_codes, source_doc

from incident_platform.contracts.errors import (
    INVALID_JSON_VALUE,
    INVALID_TIMESTAMP,
    NULL_NOT_ALLOWED,
    ArtifactRejectedError,
)
from incident_platform.experiments.inputs import case_inputs as scenario_inputs_module
from incident_platform.experiments.inputs import input_hashes as identities_module
from incident_platform.experiments.inputs.evidence_run_records import (
    ComputedIdentity,
    EvidenceRunSettings,
    ReplayFactor,
    RunInferenceFactor,
    dump_evidence_run_settings,
    load_evidence_run_settings_json,
)
from incident_platform.experiments.inputs.input_hashes import (
    hash_event_sequence,
    validate_planned_replay_timestamps,
    verify_experiment_identities,
)
from incident_platform.experiments.runs import prepare_evidence_batch as batch_module
from incident_platform.experiments.runs.evidence_batch import PlannedInstance
from incident_platform.experiments.runs.prepare_evidence_batch import (
    EvidenceRunPlan,
    build_evidence_run_settings,
)
from incident_platform.experiments.storage.run_records import (
    SEED_SUPPORTED,
    SEED_UNSUPPORTED,
    ExperimentRecordError,
)
from incident_platform.scenario.case_sets import REPORTS_WITH_COPIES
from incident_platform.scenario.catalog import (
    ScenarioInputSelectionError,
    ValidatedCatalog,
    load_seed_catalog,
    select_scenario_inputs,
)
from incident_platform.scenario.loader import parse_scenario
from incident_platform.scenario.model import (
    BASE_REPORTS,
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


def make_plan_with_replay_start(**changes: object) -> EvidenceRunPlan:
    doc = make_plan().model_dump(mode="python", exclude_unset=True)
    doc["common_factors"]["replay"] = {
        "origin_policy": "fixed-utc-start",
        "replay_origin": ORIGIN.isoformat(),
    }
    doc.update(changes)
    return EvidenceRunPlan.model_validate(doc)


def selected_source(
    config: EvidenceRunSettings, catalog: ValidatedCatalog = CATALOG
) -> ScenarioDefinition:
    scenario = config.scenario
    seed = catalog.find(scenario.scenario_id, scenario.scenario_input_id)
    assert seed is not None
    return generate_variant(seed.base, scenario.evidence_variant).instance


def test_factory_keeps_plan_order_repetition_seeds_and_resolved_input_links() -> None:
    instances = (
        PlannedInstance(
            scenario_id=SCENARIO_IDS[1], scenario_input_id=REPORTS_WITH_COPIES, evidence_variant="duplicate"
        ),
        PlannedInstance(
            scenario_id=SCENARIO_IDS[0], scenario_input_id="sensor_and_staff_reports", evidence_variant="delayed"
        ),
        PlannedInstance(
            scenario_id=SCENARIO_IDS[0], scenario_input_id="sensor_and_staff_reports", evidence_variant=BASE_REPORTS
        ),
    )
    plan = make_plan_with_replay_start(
        instances=instances, repetitions=3, seeds=(11, 12, None), declared_seed_support=SEED_SUPPORTED
    )
    configs = build_evidence_run_settings(plan, CATALOG)
    assert [
        (
            c.scenario.scenario_id,
            c.scenario.scenario_input_id,
            c.scenario.evidence_variant,
            c.repetition_index,
            c.randomness.requested_seed,
        )
        for c in configs
    ] == [
        (p.scenario_id, p.scenario_input_id, p.evidence_variant, repetition, seed)
        for p in instances
        for repetition, seed in enumerate((11, 12, None), 1)
    ]
    for config in configs:
        source = selected_source(config)
        verified = verify_experiment_identities(config, source, replay_origin=ORIGIN)
        assert isinstance(config.config_hash, ComputedIdentity)
        assert isinstance(config.comparison_inputs_hash, ComputedIdentity)
        assert isinstance(config.scenario.event_sequence_identity, ComputedIdentity)
        assert verified.config_hash == config.config_hash
        assert config.common_factors == plan.common_factors
        assert config.configuration_specific.prompt == plan.prompt
        assert (
            load_evidence_run_settings_json(json.dumps(dump_evidence_run_settings(config))) == config
        )
        assert config.common_factors.evaluation.status == "unresolved"
    assert build_evidence_run_settings(plan, CATALOG) == configs


def test_factory_reuses_each_base_and_variant_across_repetitions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = make_plan_with_replay_start(
        instances=(
            PlannedInstance(
                scenario_id=SCENARIO_IDS[0], scenario_input_id="sensor_and_staff_reports", evidence_variant=BASE_REPORTS
            ),
            PlannedInstance(
                scenario_id=SCENARIO_IDS[0], scenario_input_id="sensor_and_staff_reports", evidence_variant="duplicate"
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
    assert len(build_evidence_run_settings(plan, CATALOG)) == 6
    assert len(base_reads) == 1
    assert generated == [(SCENARIO_IDS[0], BASE_REPORTS), (SCENARIO_IDS[0], "duplicate")]


def test_planned_redelivery_is_not_replaced_by_deduplicated_b1_input() -> None:
    plan = make_plan_with_replay_start(
        instances=(
            PlannedInstance(
                scenario_id=SCENARIO_IDS[0], scenario_input_id="sensor_and_staff_reports", evidence_variant="duplicate"
            ),
        )
    )
    (config,) = build_evidence_run_settings(plan, CATALOG)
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
    plan = make_plan_with_replay_start()
    selected = select_scenario_inputs(CATALOG, ((SCENARIO_IDS[0], "sensor_and_staff_reports"),))
    saved_settings = build_evidence_run_settings(plan, selected)
    assert saved_settings == build_evidence_run_settings(plan, CATALOG)
    newer = plan.model_copy(
        update={
            "instances": (
                PlannedInstance(
                    scenario_id=SCENARIO_IDS[0], scenario_input_id=REPORTS_WITH_COPIES, evidence_variant=BASE_REPORTS
                ),
            )
        }
    )
    newer_configs = build_evidence_run_settings(newer, CATALOG)
    assert saved_settings[0].config_id == f"{SCENARIO_IDS[0]}.sensor_and_staff_reports.clean.rep1"
    assert newer_configs[0].config_id == f"{SCENARIO_IDS[0]}.reports_with_copies.clean.rep1"
    assert saved_settings[0].config_hash != newer_configs[0].config_hash
    with pytest.raises(ScenarioInputSelectionError) as caught:
        build_evidence_run_settings(newer, selected)
    assert caught.value.code == "SCENARIO_INPUT_NOT_FOUND"


@pytest.mark.parametrize("variants", [("clean", "clean"), ("missing", "duplicate")])
def test_mixed_revisions_of_a_base_fail_before_generation(
    variants: tuple[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = make_plan_with_replay_start(
        instances=(
            PlannedInstance(
                scenario_id=SCENARIO_IDS[0], scenario_input_id="sensor_and_staff_reports", evidence_variant=variants[0]
            ),
            PlannedInstance(
                scenario_id=SCENARIO_IDS[1], scenario_input_id=REPORTS_WITH_COPIES, evidence_variant=BASE_REPORTS
            ),
            PlannedInstance(
                scenario_id=SCENARIO_IDS[0], scenario_input_id=REPORTS_WITH_COPIES, evidence_variant=variants[1]
            ),
        )
    )

    def unexpected_generation(*args: object, **kwargs: object) -> None:
        pytest.fail("mixed revisions reached source generation")

    monkeypatch.setattr(batch_module, "generate_variant", unexpected_generation)
    with pytest.raises(ScenarioInputSelectionError) as caught:
        build_evidence_run_settings(plan, CATALOG)
    assert caught.value.code == "SCENARIO_SELECTED_TWICE"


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
    plan = make_plan_with_replay_start().model_copy(update=change)
    assert code in rejection_codes(lambda: build_evidence_run_settings(plan, CATALOG))


def test_duplicate_instances_and_hidden_nested_plan_fields_are_rejected() -> None:
    plan = make_plan_with_replay_start()
    duplicate = plan.model_copy(update={"instances": plan.instances * 2})
    assert "DUPLICATE_INSTANCE" in rejection_codes(lambda: build_evidence_run_settings(duplicate, CATALOG))
    hidden = plan.instances[0].model_copy(update={"expected_answer": "untrusted"})
    unsafe = plan.model_copy(update={"instances": (hidden,)})
    assert "extra_forbidden" in rejection_codes(lambda: build_evidence_run_settings(unsafe, CATALOG))
    hidden_common = plan.common_factors.model_copy(update={"secret": "untrusted"})
    unsafe = plan.model_copy(update={"common_factors": hidden_common})
    assert "extra_forbidden" in rejection_codes(lambda: build_evidence_run_settings(unsafe, CATALOG))
    invalid_prompt = plan.prompt.model_copy(update={"instruction_set": b"bytes"})
    unsafe = plan.model_copy(update={"prompt": invalid_prompt})
    assert "string_type" in rejection_codes(lambda: build_evidence_run_settings(unsafe, CATALOG))


def test_planner_rechecks_invalid_source_copies_without_changing_history() -> None:
    history = load_seed_catalog(REPO_SCENARIOS)
    seed = history.find(SCENARIO_IDS[0], "sensor_and_staff_reports")
    assert seed is not None
    original = seed.base
    unsafe = original.model_copy(update={"undeclared": "not a schema field"})
    object.__setattr__(seed, "base", unsafe)
    assert "extra_forbidden" in rejection_codes(lambda: build_evidence_run_settings(make_plan_with_replay_start(), history))
    assert "undeclared" not in vars(original)
    assert CATALOG.find(SCENARIO_IDS[0], "sensor_and_staff_reports").base == original


def test_planner_rejects_a_report_set_with_an_old_version_field() -> None:
    history = load_seed_catalog(REPO_SCENARIOS)
    seed = history.find(SCENARIO_IDS[0], "sensor_and_staff_reports")
    assert seed is not None
    object.__setattr__(seed, "base", seed.base.model_copy(update={"schema_version": "unexpected_format"}))
    assert "extra_forbidden" in rejection_codes(
        lambda: build_evidence_run_settings(make_plan_with_replay_start(), history)
    )


def test_unsafe_nested_evidence_is_revalidated_before_variant_generation() -> None:
    history = load_seed_catalog(REPO_SCENARIOS)
    seed = history.find(SCENARIO_IDS[0], "sensor_and_staff_reports")
    assert seed is not None
    event = seed.base.events[0]
    evidence = event.evidence_input.model_copy(update={"quality": None})
    base = seed.base.model_copy(
        update={
            "events": (event.model_copy(update={"evidence_input": evidence}), *seed.base.events[1:])
        }
    )
    object.__setattr__(seed, "base", base)
    assert NULL_NOT_ALLOWED in rejection_codes(lambda: build_evidence_run_settings(make_plan_with_replay_start(), history))


def test_changed_source_updates_hashes_even_when_ids_match() -> None:
    plan = make_plan_with_replay_start()
    (before,) = build_evidence_run_settings(plan, CATALOG)
    history = load_seed_catalog(REPO_SCENARIOS)
    seed = history.find(SCENARIO_IDS[0], "sensor_and_staff_reports")
    assert seed is not None
    doc = seed.base.model_dump(mode="python", exclude_unset=True)
    doc["events"][0]["evidence_input"]["payload"] = {"reading": "changed source content"}
    changed_base = seed.base.model_copy(
        update={"events": type(seed.base).model_validate(doc).events}
    )
    object.__setattr__(seed, "base", changed_base)
    (after,) = build_evidence_run_settings(plan, history)
    assert before.config_id == after.config_id
    assert before.scenario.scenario_id == after.scenario.scenario_id
    assert before.scenario.scenario_input_id == after.scenario.scenario_input_id
    assert before.scenario.event_sequence_identity != after.scenario.event_sequence_identity
    assert before.config_hash != after.config_hash
    assert before.comparison_inputs_hash != after.comparison_inputs_hash


@pytest.mark.parametrize(
    ("field", "value", "versions"),
    [
        ("scenario_id", "another-base", []),
        ("scenario_input_id", "unlisted_reports", ["unlisted_reports"]),
    ],
)
def test_inconsistent_selected_source_identity_cannot_replace_planned_base(
    field: str,
    value: str,
    versions: list[str],
) -> None:
    history = load_seed_catalog(REPO_SCENARIOS)
    seed = history.find(SCENARIO_IDS[0], "sensor_and_staff_reports")
    assert seed is not None
    object.__setattr__(seed, "base", seed.base.model_copy(update={field: value}))
    with pytest.raises(ScenarioInputSelectionError) as caught:
        build_evidence_run_settings(make_plan_with_replay_start(), history)
    assert caught.value.code == "SCENARIO_INPUT_NOT_FOUND"
    assert caught.value.detail["available_input_ids"] == versions


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ({"replay_origin": None}, INVALID_TIMESTAMP),
        ({"replay_origin": "2026-10-22T02:00:00"}, INVALID_TIMESTAMP),
        ({"origin_policy": "current-clock"}, "literal_error"),
    ],
)
def test_required_replay_factor_is_never_defaulted(change: Doc, code: str) -> None:
    plan = make_plan_with_replay_start()
    factor = plan.common_factors.replay.model_copy(update=change)
    unsafe = plan.model_copy(
        update={"common_factors": plan.common_factors.model_copy(update={"replay": factor})}
    )
    assert code in rejection_codes(lambda: build_evidence_run_settings(unsafe, CATALOG))


def test_out_of_range_start_time_fails_before_settings_are_built(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    doc = make_plan_with_replay_start().model_dump(mode="python", exclude_unset=True)
    doc["common_factors"]["replay"]["replay_origin"] = "9999-12-31T23:59:59.999999Z"
    plan = EvidenceRunPlan.model_validate(doc)

    def unexpected_hash(*args: object, **kwargs: object) -> None:
        pytest.fail("out-of-range planned timestamps reached config hashing")

    monkeypatch.setattr(batch_module, "hash_event_sequence", unexpected_hash)
    assert "TIMESTAMP_OUT_OF_RANGE" in rejection_codes(lambda: build_evidence_run_settings(plan, CATALOG))


def test_plan_time_check_does_not_compare_the_running_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_actual_environment(*args: object, **kwargs: object) -> None:
        pytest.fail("pure config production attempted an actual environment verification")

    monkeypatch.setattr(identities_module, "verify_replay_origin", no_actual_environment)
    assert len(build_evidence_run_settings(make_plan_with_replay_start(), CATALOG)) == 1
    source = parse_scenario(source_doc(single=True))
    factor = ReplayFactor(origin_policy="fixed-utc-start", replay_origin="2026-10-22T09:00:00+07:00")
    assert validate_planned_replay_timestamps(factor, source) == "2026-10-22T02:00:00.000000Z"
    bad = factor.model_copy(update={"replay_origin": None})
    assert INVALID_TIMESTAMP in rejection_codes(
        lambda: validate_planned_replay_timestamps(bad, source)
    )


def test_seed_policy_remains_absent_when_not_set() -> None:
    plan = make_plan_with_replay_start()
    before = plan.model_dump(mode="python", exclude_unset=True)
    (without_seed,) = build_evidence_run_settings(plan, CATALOG)
    explicit_doc = copy.deepcopy(before)
    explicit_doc["common_factors"]["inference"]["seed_policy"] = plan.seed_policy
    explicit_plan = EvidenceRunPlan.model_validate(explicit_doc)
    (explicit,) = build_evidence_run_settings(explicit_plan, CATALOG)
    assert "seed_policy" not in dump_evidence_run_settings(without_seed)["common_factors"]["inference"]
    assert explicit.common_factors.inference.seed_policy == plan.seed_policy
    assert explicit.comparison_inputs_hash == without_seed.comparison_inputs_hash
    assert explicit.config_hash != without_seed.config_hash
    assert plan.model_dump(mode="python", exclude_unset=True) == before


@pytest.mark.parametrize(
    ("policy", "seed", "allowed"),
    [
        (SEED_SUPPORTED, 11, True),
        (SEED_UNSUPPORTED, None, True),
        ("unknown", 11, True),
        ("provider_managed", 11, True),
        (SEED_UNSUPPORTED, 11, False),
    ],
)
def test_requested_seed_semantics_do_not_invent_provider_observations(
    policy: str,
    seed: int | None,
    allowed: bool,
) -> None:
    plan = make_plan_with_replay_start(declared_seed_support=policy, seeds=(seed,))
    if allowed:
        (config,) = build_evidence_run_settings(plan, CATALOG)
        assert config.randomness.declared_seed_support == policy
        assert config.randomness.requested_seed == seed
    else:
        assert "SEED_NOT_SUPPORTED" in rejection_codes(lambda: build_evidence_run_settings(plan, CATALOG))



@pytest.mark.parametrize("upper", [False, True])
def test_ambiguous_or_casefold_colliding_config_ids_are_rejected(
    tmp_path: Path, upper: bool
) -> None:
    base = json.loads((REPO_SCENARIOS / "fire/smoke_in_room/sensor_and_staff_reports.json").read_text("utf-8"))
    planned = []
    for scenario_id, revision in (("smoke_in_hall", "sensor.Reports" if upper else "sensor.reports"),
                                  ("smoke_in_hall.sensor", "reports")):
        folder = tmp_path / "fire" / scenario_id
        folder.mkdir(parents=True)
        (folder / f"{revision}.json").write_text(
            json.dumps(base | {"scenario_id": scenario_id, "scenario_input_id": revision}),
            encoding="utf-8",
        )
        planned.append(
            PlannedInstance(
                scenario_id=scenario_id, scenario_input_id=revision, evidence_variant=BASE_REPORTS
            )
        )
    with pytest.raises(ValueError, match="share the config identity"):
        build_evidence_run_settings(make_plan_with_replay_start(instances=tuple(planned)), load_seed_catalog(tmp_path))


def test_long_case_ids_get_distinct_short_hash_names(tmp_path: Path) -> None:
    base = json.loads((REPO_SCENARIOS / "fire/smoke_in_room/sensor_and_staff_reports.json").read_text("utf-8"))
    scenario_id = "fire-" + "x" * 106
    folder = tmp_path / "fire" / scenario_id
    folder.mkdir(parents=True)
    (folder / "sensor_and_staff_reports.json").write_text(
        json.dumps(base | {"scenario_id": scenario_id}), encoding="utf-8"
    )
    instances = (
        PlannedInstance(
            scenario_id=scenario_id, scenario_input_id="sensor_and_staff_reports", evidence_variant="stale_irrelevant"
        ),
    )
    history = load_seed_catalog(tmp_path)
    plan = make_plan_with_replay_start(instances=instances, repetitions=2, seeds=(None, None))
    configs = build_evidence_run_settings(plan, history)
    assert configs[0].config_id.startswith("cfg-") and len(configs[0].config_id) == 44
    assert configs[0].config_id != configs[1].config_id


def test_run_factory_rejects_extra_plan_fields() -> None:
    class PermissivePlan(EvidenceRunPlan):
        model_config = ConfigDict(extra="allow", frozen=True)

    doc = make_plan_with_replay_start().model_dump(mode="python", exclude_unset=True)
    source = PermissivePlan.model_validate(doc | {"expected_answer": "must-not-enter-config"})
    with pytest.raises(ExperimentRecordError) as caught:
        build_evidence_run_settings(source, CATALOG)
    assert any(v.code == "extra_forbidden" and v.loc == ("expected_answer",) for v in caught.value.violations)


@pytest.mark.parametrize("kind", ["instance", "inference"])
@pytest.mark.parametrize("excluded", [False, True])
@pytest.mark.parametrize("explicit", [False, True])
def test_nested_subclass_plan_fields_reach_the_exact_reader(
    kind: str, excluded: bool, explicit: bool
) -> None:
    class ExtendedInstance(PlannedInstance):
        unregistered_policy: str = Field(default="cannot-drop", exclude=excluded)

    class ExtendedInference(RunInferenceFactor):
        unregistered_policy: str = Field(default="cannot-drop", exclude=excluded)

    plan = make_plan_with_replay_start()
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
        EvidenceRunPlan.model_validate(mapping)
    with pytest.raises(ExperimentRecordError) as caught:
        build_evidence_run_settings(unsafe, CATALOG)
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
    seed = history.find(SCENARIO_IDS[0], "sensor_and_staff_reports")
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
        build_evidence_run_settings(make_plan_with_replay_start(), history)
    assert any(v.code == "extra_forbidden" and v.loc == loc for v in caught.value.violations)


def test_private_cache_keeps_absent_fields_and_hashes() -> None:
    class CachedInference(RunInferenceFactor):
        _cache: dict[str, object] = PrivateAttr(default_factory=dict)

    plan = make_plan_with_replay_start()
    raw = plan.common_factors.inference.model_dump(mode="python", exclude_unset=True)
    inference = CachedInference.model_validate(raw)
    inference._cache["self"] = inference._cache
    inference._cache["example_note"] = "must-not-enter-config"
    cached = plan.model_copy(
        update={"common_factors": plan.common_factors.model_copy(update={"inference": inference})}
    )
    expected = build_evidence_run_settings(plan, CATALOG)
    actual = build_evidence_run_settings(cached, CATALOG)
    assert actual == expected
    assert "seed_policy" not in dump_evidence_run_settings(actual[0])["common_factors"]["inference"]
    assert "seed_policy" not in inference.model_fields_set
    assert inference._cache["self"] is inference._cache
    assert inference._cache["example_note"] == "must-not-enter-config"


@pytest.mark.parametrize(
    ("attribute", "value", "code"),
    [
        ("__pydantic_fields_set__", ["timeout_ms"], INVALID_JSON_VALUE),
        ("__pydantic_fields_set__", {"unknown"}, INVALID_JSON_VALUE),
        ("__pydantic_extra__", ["arbitrary"], INVALID_JSON_VALUE),
        ("__pydantic_extra__", {1: "arbitrary"}, INVALID_JSON_VALUE),
        ("__pydantic_private__", ["arbitrary"], INVALID_JSON_VALUE),
        ("__pydantic_private__", {"_injected": "unregistered"}, "extra_forbidden"),
    ],
)
def test_malformed_or_injected_pydantic_metadata_is_rejected(
    attribute: str,
    value: object,
    code: str,
) -> None:
    plan = make_plan_with_replay_start()
    inference = plan.common_factors.inference.model_copy()
    object.__setattr__(inference, attribute, value)
    unsafe = plan.model_copy(
        update={"common_factors": plan.common_factors.model_copy(update={"inference": inference})}
    )
    assert code in rejection_codes(lambda: build_evidence_run_settings(unsafe, CATALOG))


def test_model_serializer_cannot_replace_explicit_null_with_a_valid_seed_policy() -> None:
    class MaskingInference(RunInferenceFactor):
        @field_serializer("seed_policy")
        def _hide_null(self, value: object) -> str:
            return "fixed_test_seeds"

    plan = make_plan_with_replay_start()
    inference = MaskingInference.model_validate(
        plan.common_factors.inference.model_dump(mode="python", exclude_unset=True)
    )
    unsafe_inference = inference.model_copy(update={"seed_policy": None})
    unsafe = plan.model_copy(
        update={
            "common_factors": plan.common_factors.model_copy(update={"inference": unsafe_inference})
        }
    )
    assert NULL_NOT_ALLOWED in rejection_codes(lambda: build_evidence_run_settings(unsafe, CATALOG))


def test_valid_list_plan_inputs_remain_detached_and_keep_hashes() -> None:
    plan = make_plan_with_replay_start()
    original_list = list(plan.instances)
    unsafe = plan.model_copy(update={"instances": original_list})
    assert build_evidence_run_settings(unsafe, CATALOG) == build_evidence_run_settings(plan, CATALOG)
    assert original_list == list(plan.instances)
    assert unsafe.instances is original_list


@pytest.mark.parametrize(
    "attribute", ["__pydantic_fields_set__", "__pydantic_extra__", "__pydantic_private__"]
)
def test_missing_model_metadata_is_a_structured_rejection(attribute: str) -> None:
    plan = make_plan_with_replay_start()
    inference = plan.common_factors.inference.model_copy()
    object.__delattr__(inference, attribute)
    unsafe = plan.model_copy(
        update={"common_factors": plan.common_factors.model_copy(update={"inference": inference})}
    )
    assert INVALID_JSON_VALUE in rejection_codes(lambda: build_evidence_run_settings(unsafe, CATALOG))


@pytest.mark.parametrize(
    "tamper", ["stored-unset", "present-missing", "missing-unset", "required-unset"]
)
def test_inconsistent_original_seed_policy_presence_cannot_produce_clean_configs(
    tamper: str,
) -> None:
    plan = make_plan_with_replay_start()
    original = plan.model_dump(mode="python", exclude_unset=True)
    expected = build_evidence_run_settings(plan, CATALOG)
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
        build_evidence_run_settings(unsafe, CATALOG)
    field = (
        "__pydantic_fields_set__"
        if tamper == "present-missing"
        else "timeout_ms"
        if tamper == "required-unset"
        else "seed_policy"
    )
    assert any(
        v.code == INVALID_JSON_VALUE and v.loc == ("common_factors", "inference", field)
        for v in caught.value.violations
    )
    assert vars(inference) == stored
    assert inference.model_fields_set == present
    assert plan.model_dump(mode="python", exclude_unset=True) == original
    assert build_evidence_run_settings(plan, CATALOG) == expected


def test_subclass_registered_seed_default_cannot_override_registered_unset_default() -> None:
    class ChangedDefaultInference(RunInferenceFactor):
        seed_policy: str | None = "changed-policy"

    plan = make_plan_with_replay_start()
    inference = ChangedDefaultInference.model_validate(
        plan.common_factors.inference.model_dump(mode="python", exclude_unset=True)
    )
    assert "seed_policy" not in inference.model_fields_set
    unsafe = plan.model_copy(
        update={"common_factors": plan.common_factors.model_copy(update={"inference": inference})}
    )
    assert INVALID_JSON_VALUE in rejection_codes(lambda: build_evidence_run_settings(unsafe, CATALOG))
    assert inference.seed_policy == "changed-policy"


def test_selected_source_quality_cannot_be_hidden_by_unset_presence_metadata() -> None:
    history = load_seed_catalog(REPO_SCENARIOS)
    seed = history.find(SCENARIO_IDS[0], "sensor_and_staff_reports")
    assert seed is not None
    original = seed.base.model_dump(mode="python", exclude_unset=True)
    event = seed.base.events[0]
    evidence = event.evidence_input.model_copy(update={"quality": {"source_note": "source"}})
    evidence.model_fields_set.remove("quality")
    copied = seed.base.model_copy(
        update={
            "events": (event.model_copy(update={"evidence_input": evidence}), *seed.base.events[1:])
        }
    )
    object.__setattr__(seed, "base", copied)
    assert INVALID_JSON_VALUE in rejection_codes(lambda: build_evidence_run_settings(make_plan_with_replay_start(), history))
    assert evidence.quality == {"source_note": "source"}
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

    plan = make_plan_with_replay_start()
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
        build_evidence_run_settings(unsafe, CATALOG)
    assert any(v.code == INVALID_JSON_VALUE for v in caught.value.violations)
    assert "private-callback-message" not in str(caught.value.to_dict())
    assert calls == []
    assert getattr(inference, attribute) is hostile
