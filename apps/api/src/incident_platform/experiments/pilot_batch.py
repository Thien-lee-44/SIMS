"""Pure DEV-pilot v2 batch configuration production (REPRO-01 / ADR 0010).

The v1 runner/export APIs remain separate. These records describe planned inputs,
not an executed or controlled-comparable batch; later consumers must reverify them.
"""

from pydantic import ValidationError

from incident_platform.contracts.errors import violations_from_pydantic
from incident_platform.experiments._validation import detached_model
from incident_platform.experiments.batch import (
    PilotBatchPlan,
    _config_id,
    _planned_release_selections,
)
from incident_platform.experiments.identities import (
    hash_event_sequence,
    hash_experiment_config,
    hash_shared_factors,
    validate_planned_replay_timestamps,
)
from incident_platform.experiments.pilot_records import (
    V2_RECORD_SCHEMA_VERSION,
    CommonFactorsV2,
    ExperimentConfigV2,
    dump_experiment_config_v2,
    parse_experiment_config_v2,
)
from incident_platform.experiments.records import (
    EXPERIMENT_CONFIG_SCHEMA_ID,
    DerivedIdentity,
    ExperimentRecordError,
)
from incident_platform.experiments.scenario_inputs import snapshot_scenario_base
from incident_platform.scenario.catalog import (
    ReleaseSelectionError,
    ValidatedCatalog,
    select_catalog_release,
)
from incident_platform.scenario.variants import ScenarioBaseArtifact, generate_variant


class PilotBatchPlanV2(PilotBatchPlan):
    """The same pilot schedule, with required frozen v2 replay factors."""

    common_factors: CommonFactorsV2


def _plan_snapshot(plan: PilotBatchPlanV2) -> PilotBatchPlanV2:
    try:
        return PilotBatchPlanV2.model_validate(
            detached_model(plan, EXPERIMENT_CONFIG_SCHEMA_ID, PilotBatchPlanV2)
        )
    except ValidationError as exc:
        raise ExperimentRecordError(
            EXPERIMENT_CONFIG_SCHEMA_ID, tuple(violations_from_pydantic(exc))
        ) from exc


def _selected_sources(
    plan: PilotBatchPlanV2, catalog: ValidatedCatalog
) -> dict[tuple[str, str], ScenarioBaseArtifact]:
    selected = select_catalog_release(catalog, _planned_release_selections(plan))
    sources: dict[tuple[str, str], ScenarioBaseArtifact] = {}
    for selected_seed in selected:
        base = snapshot_scenario_base(selected_seed.base)
        sources[(base.scenario_id, base.scenario_version)] = base
    return sources


def plan_configs_v2(
    plan: PilotBatchPlanV2, catalog: ValidatedCatalog
) -> tuple[ExperimentConfigV2, ...]:
    """Finalize one v2 config per planned instance/repetition, without running it.

    Sources and origin representability are checked once per planned instance; the
    public hash APIs retain their detached/revalidation trust boundaries per config.
    """
    checked_plan = _plan_snapshot(plan)
    sources = _selected_sources(checked_plan, catalog)
    configs: list[ExperimentConfigV2] = []
    seen: set[str] = set()
    for planned in checked_plan.instances:
        key = (planned.scenario_id, planned.scenario_version)
        if key not in sources:
            # A corrupted source cannot silently replace the explicitly selected base.
            raise ReleaseSelectionError(
                "RELEASE_SCENARIO_NOT_FOUND",
                {
                    "scenario_id": planned.scenario_id,
                    "scenario_version": planned.scenario_version,
                    "available_versions": sorted(
                        version
                        for scenario_id, version in sources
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
            # Only a local staging record is unavailable. No incomplete record is
            # returned or persisted; both result identities are replaced below.
            pending = DerivedIdentity.unavailable("configuration construction in progress")
            initial = parse_experiment_config_v2(
                {
                    "schema_id": EXPERIMENT_CONFIG_SCHEMA_ID,
                    "schema_version": V2_RECORD_SCHEMA_VERSION,
                    "config_id": config_id,
                    "suite_id": checked_plan.suite_id,
                    "batch_id": checked_plan.batch_id,
                    "batch_kind": "dev_pilot",
                    "configuration": "B1",
                    "repetition_index": repetition,
                    "common_factors": checked_plan.common_factors.model_dump(
                        mode="python", exclude_unset=True
                    ),
                    "scenario": {
                        "scenario_id": source.scenario_id,
                        "scenario_version": source.scenario_version,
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
                    "config_hash": pending.model_dump(),
                    "shared_factors_fingerprint": pending.model_dump(),
                }
            )
            document = dump_experiment_config_v2(initial)
            document["config_hash"] = hash_experiment_config(initial, source).model_dump(
                mode="json"
            )
            document["shared_factors_fingerprint"] = hash_shared_factors(
                initial, source
            ).model_dump(mode="json")
            configs.append(parse_experiment_config_v2(document))
    return tuple(configs)
