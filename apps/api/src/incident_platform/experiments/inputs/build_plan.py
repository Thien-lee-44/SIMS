"""Build run plans from campaign settings, selected cases and repeat counts."""

from collections.abc import Callable
from pathlib import Path
from typing import Final, Literal, Self, get_args

from pydantic import Field, JsonValue, model_validator

from incident_platform.agents.role_settings import get_role_settings
from incident_platform.agents.roles import RoleProfile
from incident_platform.agents.router import AdaptivePolicy
from incident_platform.agents.workflow import FixedWorkflowPolicy
from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.baselines import B1, B2, B3, B4, BASELINES, Baseline
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.run_names import (
    SELECTED_B4_PREFIX,
    SPLIT_CLAIMS_SUFFIX,
)
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.text import NonBlankText
from incident_platform.experiments.inputs.digital_twin_conditions import (
    DIGITAL_TWIN_CONDITIONS,
    DIGITAL_TWIN_OFF,
    DIGITAL_TWIN_ON,
    DigitalTwinCondition,
)
from incident_platform.experiments.inputs.input_hashes import hash_event_sequence
from incident_platform.experiments.inputs.reasoning_input import (
    RUN_INPUT_INCIDENT_STATE,
    RUN_INPUT_RAW_EVIDENCE,
)
from incident_platform.experiments.inputs.settings import (
    COMPARISON_PLAN,
    CampaignFactors,
    ObservedNativeConfig,
    ObservedNativePlan,
    ObservedRoleConfiguration,
    ObservedSingleConfiguration,
    add_run_settings_hashes,
)
from incident_platform.experiments.runs import b4_wait_for_context as b4_deferred_sop
from incident_platform.experiments.runs.b4_claim_parts import (
    B4_CLAIM_UNITS_SUFFIX,
    B4_CLAIM_UNITS_VERSION,
)
from incident_platform.experiments.runs.check_role_state_reply import (
    B4_ROLE_BASIS_ECHO_SUFFIX,
    B4_ROLE_BASIS_ECHO_VERSION,
)
from incident_platform.experiments.sources.case_catalog import (
    ComparisonCase,
    comparison_cases_for_sources,
    load_comparison_cases,
)
from incident_platform.experiments.sources.case_sources import (
    CaseSources,
    load_case_sources,
)
from incident_platform.experiments.sources.source_reads import build_case_read_settings
from incident_platform.experiments.storage.paired_records import InitialStateDeclarations
from incident_platform.experiments.storage.publish_files import save_archive_files
from incident_platform.experiments.storage.run_records import (
    FactorReference,
    RandomnessFactor,
    path_safe_id,
)
from incident_platform.inference.model import PositiveInt, PromptReference
from incident_platform.output.check_source_claims import (
    ObservedVerifierProfile,
    observed_verifier_identity,
)
from incident_platform.output.full_model import FullRecord
from incident_platform.output.source_output_settings import observed_policy_version
from incident_platform.persistence.roles.source_role_records import (
    PLANNING_CITATION_ARRAYS_PROMPT,
    PLANNING_COPY_FINDINGS_PROMPT,
    PLANNING_FINISH_PROMPT,
    PLANNING_LOCATION_CITATION_PROMPT,
    PLANNING_STRICT_REPLY_PROMPT,
    ROLE_STATE_REPLY_PROMPT,
    observed_roles,
)
from incident_platform.sop.source_profile import SOURCE_CHECK, install_case_sources
from incident_platform.tools.source_settings import SourceToolSettings

PlanProgress = Callable[[str, int, int], None]

_B4_CHECK_PREFIX = "b4-case-check-"


def read_campaign_scope(suite_id: str) -> Literal["all_cases", "b4_case_check"]:
    return "b4_case_check" if suite_id.startswith(_B4_CHECK_PREFIX) else "all_cases"


def _check_scope(suite_id: str, *batch_ids: str) -> bool:
    prefix = suite_id.startswith(_B4_CHECK_PREFIX)
    if any(batch_id.startswith(_B4_CHECK_PREFIX) != prefix for batch_id in batch_ids):
        raise ValueError("the suite and batches must use the same set of B4 check cases")
    return prefix


def _scoped_cases(root: Path, case_check: bool) -> tuple[tuple[int, ComparisonCase], ...]:
    all_cases = tuple(enumerate(load_comparison_cases(root), start=1))
    if not case_check:
        return all_cases
    selected = tuple((index, case) for index, case in all_cases if case.in_b4_check)
    if not selected:
        raise ValueError("The profile has no cases for the B4 routing check.")
    return selected


def _read_routing_cases(root: Path) -> tuple[tuple[int, ComparisonCase], ...]:
    installed = install_case_sources(root)
    if installed.document.purpose == SOURCE_CHECK:
        raise ValueError("Use the approved campaign path to run B4 with these sources.")
    return tuple(enumerate(comparison_cases_for_sources(installed), start=1))



def _report_progress(
    progress: PlanProgress | None, phase: str, completed: int, total: int,
) -> None:
    # Report the number of completed items at regular intervals.
    if progress is not None and (
        completed in (0, total) or completed % max(1, (total + 9) // 10) == 0
    ):
        progress(phase, completed, total)


class ObservedRepetition(FullRecord):
    repetition_index: PositiveInt
    randomness: RandomnessFactor


ComparisonTemplateKind = Literal["comparison_template"]
COMPARISON_TEMPLATE: Final = get_args(ComparisonTemplateKind)[0]


class ObservedCampaignTemplate(FullRecord):
    """Explicit inputs only: this document does not choose a model, seed or budget."""

    schema_id: ComparisonTemplateKind
    suite_id: StableId
    dt_on_batch_id: StableId
    dt_off_batch_id: StableId
    common_factors: CampaignFactors
    single_agent_prompt: PromptReference
    single_agent_instructions: NonBlankText
    initial_state_declarations: InitialStateDeclarations
    planning_instruction_set: Literal[
        RoleProfile.CHECK_SOURCES, "reply-with-state-id", "finish-with-output",
        "copy-source-findings", "cite-location-sources",
        "include-citation-lists", "check-reply-and-procedure",
    ]
    fixed_policy: FixedWorkflowPolicy
    adaptive_policy: AdaptivePolicy
    repetitions: tuple[ObservedRepetition, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _explicit(self) -> Self:
        if self.dt_on_batch_id == self.dt_off_batch_id:
            raise ValueError("Use a separate batch ID for each Digital Twin setting.")
        case_check = _check_scope(self.suite_id, self.dt_on_batch_id, self.dt_off_batch_id)
        if case_check and self.planning_instruction_set in {
            PLANNING_LOCATION_CITATION_PROMPT, PLANNING_CITATION_ARRAYS_PROMPT, PLANNING_STRICT_REPLY_PROMPT,
        }:
            raise ValueError("B4 case checks use the standard planning rules")
        if case_check and len(self.repetitions) != 1:
            raise ValueError("the B4 case check runs each case once")
        indices = tuple(item.repetition_index for item in self.repetitions)
        if len(set(indices)) != len(indices):
            raise ValueError("Give each repetition a different number.")
        if self.planning_instruction_set not in {
            RoleProfile.CHECK_SOURCES, ROLE_STATE_REPLY_PROMPT, PLANNING_FINISH_PROMPT,
            PLANNING_COPY_FINDINGS_PROMPT, PLANNING_LOCATION_CITATION_PROMPT,
            PLANNING_CITATION_ARRAYS_PROMPT, PLANNING_STRICT_REPLY_PROMPT,
        }:
            raise ValueError("requested observed role profile is not installed")
        return self


def select_b4_check_cases(template: ObservedCampaignTemplate) -> ObservedCampaignTemplate:
    """Assign new suite and batch IDs to the B4 check."""
    template = ObservedCampaignTemplate.model_validate(template.model_dump())
    if read_campaign_scope(template.suite_id) == "b4_case_check":
        return template
    origin = hash_bytes(write_stable_json(template.model_dump(mode="json")))[:24]
    suite = _B4_CHECK_PREFIX + origin
    data = template.model_dump()
    data.update(suite_id=suite, dt_on_batch_id=f"{suite}-on", dt_off_batch_id=f"{suite}-off")
    return ObservedCampaignTemplate.model_validate(data)


def load_observed_template(raw: str | bytes) -> ObservedCampaignTemplate:
    document = strict_json_loads(raw)
    if not isinstance(document, dict):
        raise TypeError("observed campaign template must be a JSON object")
    return ObservedCampaignTemplate.model_validate(document)


from incident_platform.experiments.runs.check_reported_locations import (
    REPORTED_LOCATION_COVERAGE_SUFFIX,
    REPORTED_LOCATION_COVERAGE_VERSION,
)
from incident_platform.experiments.runs.plan_summary import (
    B4_SUMMARY_FACTS_SUFFIX,
)
from incident_platform.output.planning_evidence import (
    PLANNING_EVIDENCE_HANDLES_SUFFIX,
)


def build_observed_plans(
    root: Path, template: ObservedCampaignTemplate, *, progress: PlanProgress | None = None,
) -> tuple[ObservedNativePlan, ObservedNativePlan]:
    return _build_observed_plans(root, template, progress=progress)


def build_selected_b4_plans(
    root: Path, template: ObservedCampaignTemplate, case_ids: frozenset[str] | None,
    *, progress: PlanProgress | None = None, atomic_claims: bool = False, planning_evidence_handles: bool = False,
    reported_location_coverage: bool = False, summarize_cited_facts: bool = False,
    role_basis_echo: bool = False, deferred_sop: bool = False, claim_units: bool = False,
) -> tuple[ObservedCampaignTemplate, tuple[ObservedNativePlan, ObservedNativePlan]]:
    """Build B4 plans for the selected cases and Digital Twin settings."""
    cases = _read_routing_cases(root)
    available = {case.case_id for _, case in cases}
    requested = available if case_ids is None else case_ids
    if not requested or not requested <= available:
        raise ValueError("choose case IDs from the saved case set")
    if len(template.repetitions) != 1:
        raise ValueError("a selected B4 run requires exactly one repetition")
    settings_to_hash: dict[str, JsonValue] = {
        "template": template.model_dump(mode="json"),
        "cases": [*sorted(requested)],
    }
    if atomic_claims:
        settings_to_hash["split_planning_claims"] = True
    if planning_evidence_handles:
        settings_to_hash["use_evidence_labels"] = True
    if reported_location_coverage:
        settings_to_hash["reported_location_coverage"] = REPORTED_LOCATION_COVERAGE_VERSION
    if summarize_cited_facts:
        settings_to_hash["summarize_cited_facts"] = True
    if role_basis_echo:
        settings_to_hash["role_basis_echo"] = B4_ROLE_BASIS_ECHO_VERSION
    if deferred_sop:
        settings_to_hash["deferred_sop"] = b4_deferred_sop.VERSION
    if claim_units:
        settings_to_hash["claim_evidence_units"] = B4_CLAIM_UNITS_VERSION
    digest = hash_bytes(write_stable_json(settings_to_hash))
    behavior_markers = ((b4_deferred_sop.MARKER if deferred_sop else "")
                        + (B4_CLAIM_UNITS_SUFFIX if claim_units else ""))
    suite = SELECTED_B4_PREFIX + digest[:24 - len(behavior_markers)] + behavior_markers
    if role_basis_echo:
        suite += B4_ROLE_BASIS_ECHO_SUFFIX
    if summarize_cited_facts:
        suite += B4_SUMMARY_FACTS_SUFFIX
    if reported_location_coverage:
        suite += REPORTED_LOCATION_COVERAGE_SUFFIX
    if planning_evidence_handles:
        suite += PLANNING_EVIDENCE_HANDLES_SUFFIX
    if atomic_claims:
        suite += SPLIT_CLAIMS_SUFFIX
    scoped = ObservedCampaignTemplate.model_validate(template.model_dump() | {
        "suite_id": suite, "dt_on_batch_id": suite + "-on", "dt_off_batch_id": suite + "-off",
    })
    selected = tuple((index, case) for index, case in cases if case.case_id in requested)
    return scoped, _build_observed_plans(root, scoped, progress=progress, b4_cases=selected)


def rebuild_b4_case_plans(
    root: Path, template: ObservedCampaignTemplate, case_ids: frozenset[str],
) -> tuple[ObservedNativePlan, ObservedNativePlan]:
    """Rebuild the plans for checking saved results from selected B4 cases."""
    if not template.suite_id.startswith(SELECTED_B4_PREFIX):
        raise ValueError("The template must name a run for selected B4 cases.")
    cases = tuple((index, case) for index, case in _read_routing_cases(root)
                  if case.case_id in case_ids)
    if not cases or {case.case_id for _, case in cases} != case_ids:
        raise ValueError("The saved plans must select known cases.")
    return _build_observed_plans(root, template, b4_cases=cases)


def _build_observed_plans(
    root: Path, template: ObservedCampaignTemplate, *, progress: PlanProgress | None = None,
    b4_cases: tuple[tuple[int, ComparisonCase], ...] | None = None,
) -> tuple[ObservedNativePlan, ObservedNativePlan]:
    """Link each run to its checked case sources and model settings."""
    selected = ObservedCampaignTemplate.model_validate(template)
    _report_progress(progress, "catalog", 0, 1)
    cases = (_scoped_cases(root, read_campaign_scope(selected.suite_id) == "b4_case_check")
             if b4_cases is None else b4_cases)
    baselines: tuple[Baseline, ...] = (
        BASELINES if b4_cases is None else (B4,)
    )
    _report_progress(progress, "catalog", 1, 1)
    roles = tuple(get_role_settings(role) for role in observed_roles(
        require_state_binding=selected.planning_instruction_set in {
            ROLE_STATE_REPLY_PROMPT, PLANNING_FINISH_PROMPT,
            PLANNING_COPY_FINDINGS_PROMPT, PLANNING_LOCATION_CITATION_PROMPT,
            PLANNING_CITATION_ARRAYS_PROMPT, PLANNING_STRICT_REPLY_PROMPT,
        },
        require_final_output=selected.planning_instruction_set == PLANNING_FINISH_PROMPT,
        copy_source_findings=selected.planning_instruction_set == PLANNING_COPY_FINDINGS_PROMPT,
        require_location_sources=selected.planning_instruction_set == PLANNING_LOCATION_CITATION_PROMPT,
        require_citation_arrays=selected.planning_instruction_set == PLANNING_CITATION_ARRAYS_PROMPT,
        check_reply_and_sop_id=selected.planning_instruction_set == PLANNING_STRICT_REPLY_PROMPT))
    plans = []
    batches: tuple[tuple[DigitalTwinCondition, str], ...] = ((DIGITAL_TWIN_ON, selected.dt_on_batch_id), (DIGITAL_TWIN_OFF, selected.dt_off_batch_id))
    total = len(batches) * len(cases) * len(selected.repetitions) * len(baselines)
    completed = 0
    _report_progress(progress, "build_case_settings", completed, total)
    for condition, batch_id in batches:
        configs = []
        for _, case in cases:
            binding = load_case_sources(root, case.case_id, condition)
            source_profile = build_case_read_settings(binding)
            for repetition in selected.repetitions:
                common = selected.common_factors.model_dump(mode="json")
                effective = selected.common_factors.inference.settings.model_copy(update={
                    "seed": repetition.randomness.requested_seed,
                })
                verifier = ObservedVerifierProfile.model_validate(
                    selected.common_factors.verifier.model_copy(update={"settings": effective}))
                acceptance = selected.common_factors.acceptance.model_copy(update={
                    "assessor": observed_verifier_identity(verifier),
                })
                common["resources"]["source_profile"] = source_profile.model_dump(mode="json")
                common["resources"]["settings"] = effective.model_dump(mode="json")
                common["verifier"] = verifier.model_dump(mode="json")
                common["acceptance"] = acceptance.model_dump(mode="json")
                common["validator"] = FactorReference.resolved("observed-output-acceptance", observed_policy_version(acceptance)).model_dump(mode="json")
                common["sop"] = FactorReference.resolved(binding.sop.sop_id, binding.sop.step_set).model_dump(mode="json")
                common["digital_twin"] = (
                    FactorReference.resolved(binding.map_identity.map_id, binding.map_identity.map_revision)
                    if condition == DIGITAL_TWIN_ON else FactorReference.not_applicable("Digital Twin is off. The SOP is still available.")
                ).model_dump(mode="json")
                common["source_profile_sha256"] = binding.source_profile_sha256
                common["replay"]["replay_origin"] = binding.replay_origin
                # This is source binding, not permission to replace a requested seed policy.
                if common["inference"]["seed_policy"] != repetition.randomness.seed_policy:
                    raise ValueError("explicit repetition seed policy differs from public common factors")
                case_factors = CampaignFactors.model_validate(common)
                scenario = {name: getattr(case.scenario, name) for name in (
                    "scenario_id", "scenario_input_id", "scenario_instance_id", "evidence_variant",
                )}
                scenario["event_sequence_identity"] = hash_event_sequence(case.scenario)
                for baseline in baselines:
                    specific: ObservedSingleConfiguration | ObservedRoleConfiguration
                    if baseline in (B1, B2):
                        specific = ObservedSingleConfiguration(
                            kind="single_agent", reasoning_input=RUN_INPUT_RAW_EVIDENCE if baseline == B1 else RUN_INPUT_INCIDENT_STATE,
                            prompt=selected.single_agent_prompt, instructions=selected.single_agent_instructions,
                            initial_state_declarations=None if baseline == B1 else selected.initial_state_declarations,
                        )
                    else:
                        specific = ObservedRoleConfiguration(kind="roles", roles=roles,
                            initial_state_declarations=selected.initial_state_declarations,
                            orchestration=selected.fixed_policy if baseline == B3 else selected.adaptive_policy)
                    repeat = repetition.repetition_index
                    config_id = path_safe_id(f"dt-{condition}-{case.case_id}-repeat-{repeat}-{baseline.lower()}")
                    config = add_run_settings_hashes({
                        "config_id": config_id,
                        "suite_id": selected.suite_id, "batch_id": batch_id,
                        "batch_kind": "comparison_run", "configuration": baseline,
                        "dt_condition": condition, "repetition_index": repetition.repetition_index,
                        "common_factors": case_factors, "scenario": scenario, "randomness": repetition.randomness,
                        "configuration_specific": specific,
                    })
                    configs.append(config)
                    completed += 1
                    _report_progress(progress, "build_case_settings", completed, total)
        plans.append(ObservedNativePlan(schema_id=COMPARISON_PLAN, configs=tuple(configs)))
    result = (plans[0], plans[1])
    if b4_cases is not None:
        _validate_observed_plans(root, result, progress=progress, b4_cases=b4_cases,
                                 b4_suite=selected.suite_id)
    elif progress is None:
        validate_observed_plans(root, result)
    else:
        validate_observed_plans(root, result, progress=progress)
    return result


def _settings_except_map(config: ObservedNativeConfig) -> bytes:
    common = config.common_factors.model_dump(mode="json")
    common.pop("digital_twin")
    common["resources"]["source_profile"].pop("digital_twin")
    return write_stable_json({"common": common, "scenario": config.scenario.model_dump(mode="json"),
                         "randomness": config.randomness.model_dump(mode="json"),
                         "configuration": config.configuration,
                         "specific": config.configuration_specific.model_dump(mode="json")})


def _settings_fixed_across_cases(config: ObservedNativeConfig) -> bytes:
    """Only independently checked case sources and explicit per-repetition seeds vary."""
    common = config.common_factors.model_dump(mode="json")
    for name in ("sop", "digital_twin", "source_profile_sha256"):
        common.pop(name)
    common["resources"].pop("source_profile")
    common["replay"].pop("replay_origin")
    common["resources"]["settings"]["seed"] = None
    common["verifier"]["settings"]["seed"] = None
    # These hashes include the planned seed, which each run checks separately.
    common["acceptance"].pop("assessor")
    common.pop("validator")
    return write_stable_json(common)


def validate_observed_plans(
    root: Path, plans: tuple[ObservedNativePlan, ...], *, progress: PlanProgress | None = None,
) -> None:
    """Check that the Digital Twin comparison has every planned case, the original sources and matching agent settings."""
    _validate_observed_plans(root, plans, progress=progress)


def _validate_observed_plans(
    root: Path, plans: tuple[ObservedNativePlan, ...], *, progress: PlanProgress | None = None,
    b4_cases: tuple[tuple[int, ComparisonCase], ...] | None = None,
    b4_suite: str | None = None,
) -> None:
    if len(plans) != 2:
        raise ValueError("The run needs exactly two saved Digital Twin batches.")
    _report_progress(progress, "validate-batches", 0, len(plans))
    checked = []
    for completed, plan in enumerate(plans, start=1):
        checked.append(ObservedNativePlan.model_validate(plan))
        _report_progress(progress, "validate-batches", completed, len(plans))
    indexed = {plan.configs[0].dt_condition: plan for plan in checked}
    if set(indexed) != {DIGITAL_TWIN_ON, DIGITAL_TWIN_OFF}:
        raise ValueError("The run needs one batch with Digital Twin on and one with it off.")
    if (len({plan.configs[0].suite_id for plan in checked}) != 1
            or len({plan.configs[0].batch_id for plan in checked}) != 2):
        raise ValueError("The Digital Twin batches need different IDs in the same run.")
    suite = checked[0].configs[0].suite_id
    case_check = _check_scope(suite, *(plan.configs[0].batch_id for plan in checked))
    baselines: tuple[Baseline, ...] = BASELINES
    if b4_cases is not None:
        if (b4_suite != suite or not suite.startswith(SELECTED_B4_PREFIX)
                or any(plan.configs[0].batch_id != suite + "-" + condition
                       for condition, plan in indexed.items())):
            raise ValueError("the plan does not match the selected B4 cases")
        cases = {case.case_id: case for _, case in b4_cases}
        baselines = (B4,)
    else:
        if suite.startswith(SELECTED_B4_PREFIX):
            raise ValueError("a selected B4 run requires the selected-case command")
        cases = {case.case_id: case for _, case in _scoped_cases(root, case_check)}
    repetitions = {config.repetition_index for config in indexed[DIGITAL_TWIN_ON].configs}
    if (case_check or b4_cases is not None) and len(repetitions) != 1:
        raise ValueError("these B4 cases must run once")
    expected = {(case_id, repetition, baseline) for case_id in cases for repetition in repetitions
                for baseline in baselines}
    inventories = []
    models = set()
    batch_resources: bytes | None = None
    baseline_specific: dict[str, bytes] = {}
    repetition_randomness: dict[int, bytes] = {}
    total = len(DIGITAL_TWIN_CONDITIONS) * len(expected)
    completed = 0
    _report_progress(progress, "validate", completed, total)
    for condition in DIGITAL_TWIN_CONDITIONS:
        # Read and check source files once per case and Digital Twin setting.
        # The app checks access again when the run uses a source.
        sources: dict[str, tuple[CaseSources, SourceToolSettings]] = {}
        inventory = {(config.scenario.scenario_instance_id, config.repetition_index, config.configuration): config
                     for config in indexed[condition].configs}
        if set(inventory) != expected:
            raise ValueError("the plan must include each selected case, repeat and workflow")
        for config in inventory.values():
            fixed_settings = _settings_fixed_across_cases(config)
            if batch_resources is None:
                batch_resources = fixed_settings
            elif fixed_settings != batch_resources:
                raise ValueError("observed batch changed fixed inference/transport/verifier/tool resources across cases")
            specific = write_stable_json(config.configuration_specific.model_dump(mode="json"))
            if baseline_specific.setdefault(config.configuration, specific) != specific:
                raise ValueError("observed batch changed a baseline prompt/role/policy across cases")
            randomness = write_stable_json(config.randomness.model_dump(mode="json"))
            if repetition_randomness.setdefault(config.repetition_index, randomness) != randomness:
                raise ValueError("observed cases do not share the explicit repetition seed schedule")
            case = cases[config.scenario.scenario_instance_id]
            if case.case_id not in sources:
                binding = load_case_sources(root, case.case_id, condition)
                sources[case.case_id] = (binding, build_case_read_settings(binding))
            binding, source_profile = sources[case.case_id]
            if config.scenario.event_sequence_identity != hash_event_sequence(case.scenario):
                raise ValueError("the scenario in the plan differs from the saved events")
            if any(getattr(config.scenario, name) != getattr(case.scenario, name)
                   for name in ("scenario_id", "scenario_input_id", "evidence_variant")):
                raise ValueError("observed scenario selection differs from independent original case")
            if (config.common_factors.resources.source_profile != source_profile
                    or config.common_factors.source_profile_sha256 != binding.source_profile_sha256
                    or config.common_factors.replay.replay_origin != binding.replay_origin):
                raise ValueError("the plan sources do not match the selected case files")
            if config.common_factors.sop != FactorReference.resolved(binding.sop.sop_id, binding.sop.step_set):
                raise ValueError("observed SOP factor differs from independently pinned case source")
            if condition == DIGITAL_TWIN_ON and config.common_factors.digital_twin != FactorReference.resolved(
                binding.map_identity.map_id, binding.map_identity.map_revision,
            ):
                raise ValueError("the plan map does not match the original case map")
            models.add(write_stable_json(config.common_factors.model.model_dump(mode="json")))
            completed += 1
            _report_progress(progress, "validate", completed, total)
        inventories.append(inventory)
    if len(models) != 1:
        raise ValueError("models must remain separate observed campaigns")
    _report_progress(progress, "pair", 0, len(expected))
    for completed, key in enumerate(expected, start=1):
        if _settings_except_map(inventories[0][key]) != _settings_except_map(inventories[1][key]):
            raise ValueError("The agent, case, settings and SOP must match across Digital Twin settings.")
        _report_progress(progress, "pair", completed, len(expected))


def read_observed_plans(
    directory: Path, *, progress: PlanProgress | None = None,
) -> tuple[ObservedNativePlan, ObservedNativePlan]:
    plans = []
    _report_progress(progress, "read", 0, len(DIGITAL_TWIN_CONDITIONS))
    for completed, condition in enumerate(DIGITAL_TWIN_CONDITIONS, start=1):
        document = strict_json_loads((directory / ("dt-" + condition) / "plan.json").read_bytes())
        if not isinstance(document, dict):
            raise TypeError("observed native plan must be a JSON object")
        plan = ObservedNativePlan.model_validate(document)
        if plan.configs[0].dt_condition != condition:
            raise ValueError("The plan folder does not match the saved Digital Twin setting.")
        plans.append(plan)
        _report_progress(progress, "read", completed, len(DIGITAL_TWIN_CONDITIONS))
    return plans[0], plans[1]


def write_observed_plans(directory: Path, *, root: Path, plans: tuple[ObservedNativePlan, ObservedNativePlan]) -> None:
    validate_observed_plans(root, plans)
    files = {"dt-" + plan.configs[0].dt_condition + "/plan.json": write_stable_json(plan.model_dump(mode="json")) for plan in plans}

    def verify(path: Path) -> None:
        actual = read_observed_plans(path)
        if actual != plans:
            raise ValueError("the saved plans differ from the files that were written")
        validate_observed_plans(root, actual)

    save_archive_files(directory, files, verify)
