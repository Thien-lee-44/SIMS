"""Build the input settings for a first B1 comparison."""

from pydantic import ValidationError

from incident_platform.contracts.baselines import B1
from incident_platform.contracts.errors import violations_from_pydantic
from incident_platform.experiments.inputs.case_inputs import copy_scenario_base
from incident_platform.experiments.inputs.check_records import copy_model_fields
from incident_platform.experiments.inputs.evidence_run_records import (
    EVIDENCE_RUN_SETTINGS_KIND,
    EvidenceRunFactors,
    EvidenceRunSettings,
    dump_evidence_run_settings,
    parse_evidence_run_settings,
)
from incident_platform.experiments.inputs.input_hashes import (
    hash_comparison_factors,
    hash_event_sequence,
    hash_experiment_config,
    validate_planned_replay_timestamps,
)
from incident_platform.experiments.runs.evidence_batch import (
    EvidenceBatchPlan,
    _config_id,
    _planned_scenario_inputs,
)
from incident_platform.experiments.storage.run_records import (
    EVIDENCE_CHECK_BATCH,
    ExperimentRecordError,
    MissingHash,
)
from incident_platform.scenario.catalog import (
    SCENARIO_INPUT_NOT_FOUND,
    ScenarioInputSelectionError,
    ValidatedCatalog,
    select_scenario_inputs,
)
from incident_platform.scenario.variants import ScenarioBaseArtifact, generate_variant


class EvidenceRunPlan(EvidenceBatchPlan):
    """Plan the cases and settings needed to replay an evidence check."""

    common_factors: EvidenceRunFactors


def _copy_checked_evidence_plan(plan: EvidenceRunPlan) -> EvidenceRunPlan:
    try:
        return EvidenceRunPlan.model_validate(
            copy_model_fields(plan, EVIDENCE_RUN_SETTINGS_KIND, EvidenceRunPlan)
        )
    except ValidationError as exc:
        raise ExperimentRecordError(
            EVIDENCE_RUN_SETTINGS_KIND, tuple(violations_from_pydantic(exc))
        ) from exc


def _selected_sources(
    plan: EvidenceRunPlan, catalog: ValidatedCatalog
) -> dict[tuple[str, str], ScenarioBaseArtifact]:
    selected = select_scenario_inputs(catalog, _planned_scenario_inputs(plan))
    sources: dict[tuple[str, str], ScenarioBaseArtifact] = {}
    for selected_seed in selected:
        base = copy_scenario_base(selected_seed.base)
        sources[(base.scenario_id, base.scenario_input_id)] = base
    return sources


def build_evidence_run_settings(
    plan: EvidenceRunPlan, catalog: ValidatedCatalog
) -> tuple[EvidenceRunSettings, ...]:
    """Build settings for each planned case and repeat.

    Sources and origin representability are checked once per planned instance; the
    hash functions still copy and check each configuration before using it.
    """
    checked_plan = _copy_checked_evidence_plan(plan)
    sources = _selected_sources(checked_plan, catalog)
    configs: list[EvidenceRunSettings] = []
    seen: set[str] = set()
    for planned in checked_plan.instances:
        key = (planned.scenario_id, planned.scenario_input_id)
        if key not in sources:
            # A corrupted source cannot silently replace the explicitly selected base.
            raise ScenarioInputSelectionError(
                SCENARIO_INPUT_NOT_FOUND,
                {
                    "scenario_id": planned.scenario_id,
                    "scenario_input_id": planned.scenario_input_id,
                    "available_input_ids": sorted(
                        input_id
                        for scenario_id, input_id in sources
                        if scenario_id == planned.scenario_id
                    ),
                },
            )
        source = generate_variant(sources[key], planned.evidence_variant).instance
        validate_planned_replay_timestamps(checked_plan.common_factors.replay, source)
        event_identity = hash_event_sequence(source)
        for repetition, seed in enumerate(checked_plan.seeds, start=1):
            config_id = _config_id(planned, repetition)
            if config_id.casefold() in seen:
                raise ValueError(f"two planned runs share the config identity {config_id!r}")
            seen.add(config_id.casefold())
            # The record under construction has no hash yet. No incomplete record is
            # returned or persisted; both result identities are replaced below.
            hash_not_calculated = MissingHash.unavailable("configuration construction in progress")
            initial = parse_evidence_run_settings(
                {
                    "schema_id": EVIDENCE_RUN_SETTINGS_KIND,
                    "config_id": config_id,
                    "suite_id": checked_plan.suite_id,
                    "batch_id": checked_plan.batch_id,
                    "batch_kind": EVIDENCE_CHECK_BATCH,
                    "configuration": B1,
                    "repetition_index": repetition,
                    "common_factors": checked_plan.common_factors.model_dump(
                        mode="python", exclude_unset=True
                    ),
                    "scenario": {
                        "scenario_id": source.scenario_id,
                        "scenario_input_id": source.scenario_input_id,
                        "scenario_instance_id": source.scenario_instance_id,
                        "evidence_variant": source.evidence_variant,
                        "event_sequence_identity": event_identity.model_dump(),
                    },
                    "randomness": {
                        "seed_policy": checked_plan.seed_policy,
                        "declared_seed_support": checked_plan.declared_seed_support,
                        "requested_seed": seed,
                    },
                    "configuration_specific": {
                        "reasoning_input": "normalized_evidence_sequence",
                        "agent": "b1-single-agent",
                        "orchestration": "single_agent",
                        "prompt": checked_plan.prompt.model_dump(),
                    },
                    "config_hash": hash_not_calculated.model_dump(),
                    "comparison_inputs_hash": hash_not_calculated.model_dump(),
                }
            )
            document = dump_evidence_run_settings(initial)
            document["config_hash"] = hash_experiment_config(initial, source).model_dump(
                mode="json"
            )
            document["comparison_inputs_hash"] = hash_comparison_factors(
                initial, source
            ).model_dump(mode="json")
            configs.append(parse_evidence_run_settings(document))
    return tuple(configs)
