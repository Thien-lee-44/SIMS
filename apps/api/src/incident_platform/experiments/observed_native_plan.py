"""DEV30 native8 planning from explicit public factors and repetition choices."""

from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from typing import Literal, Self

import rfc8785
from pydantic import Field, model_validator

from incident_platform.experiments import b4_deferred_sop
from incident_platform.experiments.observed_role_basis_echo import B4_ROLE_BASIS_ECHO_SUFFIX, B4_ROLE_BASIS_ECHO_VERSION
from incident_platform.agents.router import AdaptivePolicy
from incident_platform.agents.workflow import FixedWorkflowPolicy
from incident_platform.contracts.envelope import check_envelope
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.text import NonBlankText
from incident_platform.experiments.dev30_catalog import Dev30Case, load_dev30_catalog
from incident_platform.experiments.dev30_source_binding import (
    Dev30SourceBinding,
    bind_dev30_sources,
)
from incident_platform.experiments.dev30_source_observations import dev30_source_profile
from incident_platform.experiments.identities import hash_event_sequence
from incident_platform.experiments.observed_b4_claim_units import B4_CLAIM_UNITS_SUFFIX, B4_CLAIM_UNITS_VERSION
from incident_platform.experiments.observed_native_records import (
    B4_ATOMIC_CLAIMS_PROJECTION_VERSION,
    B4_ATOMIC_CLAIMS_SUITE_SUFFIX,
    ObservedCommonFactorsV8,
    ObservedNativeConfig,
    ObservedNativePlan,
    ObservedRoleConfiguration,
    ObservedSingleConfiguration,
    freeze_observed_config,
)
from incident_platform.experiments.paired_archive import _publish
from incident_platform.experiments.paired_records import InitialStateDeclarations
from incident_platform.experiments.records import FactorReference, RandomnessFactor
from incident_platform.experiments.role_configuration import freeze_role
from incident_platform.experiments.source_tool_profile import SourceToolProfileV2
from incident_platform.inference.model import PositiveInt, PromptReference
from incident_platform.output.full_model import FullRecord
from incident_platform.output.observed_context import observed_policy_version
from incident_platform.output.observed_verifier import (
    ObservedVerifierProfile,
    observed_verifier_identity,
)
from incident_platform.persistence.observed_role_records import (
    OBSERVED_PLANNING_FINISH_R7,
    OBSERVED_PLANNING_FINISH_R8,
    OBSERVED_PLANNING_FINISH_R9,
    OBSERVED_PLANNING_FINISH_R10,
    OBSERVED_PLANNING_FINISH_R11,
    OBSERVED_ROLE_CONTRACT_R5,
    OBSERVED_ROLE_VERSION,
    observed_roles,
)

CONDITIONS: tuple[Literal["on", "off"], ...] = ("on", "off")

PlanProgress = Callable[[str, int, int], None]

_SCOPE_B4_PILOT = "dev30-b4-pilot-r1"
_SCOPE_PREFIX = _SCOPE_B4_PILOT + "-"
DEV30_B4_PILOT_CASES = frozenset((
    "fire-corridor-smoke-01.clean",
    "equipment-ups-power-01.missing",
    "equipment-coupled-power-cooling-01.conflicting",
))


def dev30_campaign_scope(suite_id: str) -> Literal["dev30", "dev30-b4-pilot-r1"]:
    return _SCOPE_B4_PILOT if suite_id.startswith(_SCOPE_PREFIX) else "dev30"


def _check_scope(suite_id: str, *batch_ids: str) -> bool:
    pilot = dev30_campaign_scope(suite_id) == _SCOPE_B4_PILOT
    if any(batch_id.startswith(_SCOPE_PREFIX) != pilot for batch_id in batch_ids):
        raise ValueError("observed suite and batches must agree on the frozen B4 pilot scope")
    return pilot


def _scoped_cases(root: Path, pilot: bool) -> tuple[tuple[int, Dev30Case], ...]:
    all_cases = tuple(enumerate(load_dev30_catalog(root), start=1))
    if not pilot:
        return all_cases
    selected = tuple((index, case) for index, case in all_cases if case.case_id in DEV30_B4_PILOT_CASES)
    if len(selected) != len(DEV30_B4_PILOT_CASES):
        raise ValueError("frozen B4 pilot cases are missing from the original DEV30 catalog")
    return selected



def _report_progress(
    progress: PlanProgress | None, phase: str, completed: int, total: int,
) -> None:
    # Report real completed units at bounded intervals; no case data is exposed.
    if progress is not None and (
        completed in (0, total) or completed % max(1, (total + 9) // 10) == 0
    ):
        progress(phase, completed, total)


class ObservedRepetition(FullRecord):
    repetition_index: PositiveInt
    randomness: RandomnessFactor


class ObservedCampaignTemplate(FullRecord):
    """Explicit inputs only: this document does not choose a model, seed or budget."""

    schema_id: Literal["observed_campaign_template"]
    schema_version: Literal["1.0.0"]
    suite_id: StableId
    dt_on_batch_id: StableId
    dt_off_batch_id: StableId
    common_factors: ObservedCommonFactorsV8
    single_agent_prompt: PromptReference
    single_agent_instructions: NonBlankText
    initial_state_declarations: InitialStateDeclarations
    role_profile_version: Literal[
        "observed-output4-roles-r1", "observed-output4-role-contract-r5", "observed-output4-planning-finish-r7",
        "observed-output4-planning-finish-r8", "observed-output4-planning-finish-r9",
        "observed-output4-planning-finish-r10", "observed-output4-planning-finish-r11",
    ]
    fixed_policy: FixedWorkflowPolicy
    adaptive_policy: AdaptivePolicy
    repetitions: tuple[ObservedRepetition, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _explicit(self) -> Self:
        if self.dt_on_batch_id == self.dt_off_batch_id:
            raise ValueError("DT conditions require separately immutable batch identities")
        pilot = _check_scope(self.suite_id, self.dt_on_batch_id, self.dt_off_batch_id)
        if pilot and self.role_profile_version in {
            OBSERVED_PLANNING_FINISH_R9, OBSERVED_PLANNING_FINISH_R10, OBSERVED_PLANNING_FINISH_R11,
        }:
            raise ValueError("grounded planning role profile is not available for the B4 pilot")
        if pilot and len(self.repetitions) != 1:
            raise ValueError("the frozen B4 pilot requires exactly one repetition")
        indices = tuple(item.repetition_index for item in self.repetitions)
        if len(set(indices)) != len(indices):
            raise ValueError("original repetition indices cannot repeat or encode DT condition")
        if self.role_profile_version not in {
            OBSERVED_ROLE_VERSION, OBSERVED_ROLE_CONTRACT_R5, OBSERVED_PLANNING_FINISH_R7,
            OBSERVED_PLANNING_FINISH_R8, OBSERVED_PLANNING_FINISH_R9,
            OBSERVED_PLANNING_FINISH_R10, OBSERVED_PLANNING_FINISH_R11,
        }:
            raise ValueError("requested observed role profile is not installed")
        return self


def apply_dev30_b4_pilot_scope(template: ObservedCampaignTemplate) -> ObservedCampaignTemplate:
    """Freeze the preset through suite/batch IDs already covered by config and plan hashes."""
    template = ObservedCampaignTemplate.model_validate(template.model_dump())
    if dev30_campaign_scope(template.suite_id) == _SCOPE_B4_PILOT:
        return template
    origin = sha256(rfc8785.dumps(template.model_dump(mode="json"))).hexdigest()[:24]
    suite = _SCOPE_PREFIX + origin
    data = template.model_dump()
    data.update(suite_id=suite, dt_on_batch_id=f"{suite}-on", dt_off_batch_id=f"{suite}-off")
    return ObservedCampaignTemplate.model_validate(data)


def load_observed_template(raw: str | bytes) -> ObservedCampaignTemplate:
    document = strict_json_loads(raw)
    if not isinstance(document, dict):
        raise TypeError("observed campaign template must be a JSON object")
    check_envelope(document, "observed_campaign_template", frozenset({"1.0.0"}))
    return ObservedCampaignTemplate.model_validate(document)


from incident_platform.experiments.dev30_reported_location_coverage import REPORTED_LOCATION_COVERAGE_SUFFIX, REPORTED_LOCATION_COVERAGE_VERSION
from incident_platform.experiments.observed_planning_summary import B4_SUMMARY_FACTS_SUFFIX, B4_SUMMARY_FACTS_VERSION
from incident_platform.experiments.observed_planning_evidence import PLANNING_EVIDENCE_HANDLES_SUFFIX, PLANNING_EVIDENCE_HANDLES_VERSION


_B4_DIAGNOSTIC_SUITE_PREFIX = "dev30-b4-diagnostic-plan-r1-"


def build_observed_plans(
    root: Path, template: ObservedCampaignTemplate, *, progress: PlanProgress | None = None,
) -> tuple[ObservedNativePlan, ObservedNativePlan]:
    return _build_observed_plans(root, template, progress=progress)


def build_b4_diagnostic_plans(
    root: Path, template: ObservedCampaignTemplate, case_ids: frozenset[str] | None,
    *, progress: PlanProgress | None = None, atomic_claims: bool = False, planning_evidence_handles: bool = False,
    reported_location_coverage: bool = False, summary_facts_only: bool = False,
    role_basis_echo: bool = False, deferred_sop: bool = False, claim_units: bool = False,
) -> tuple[ObservedCampaignTemplate, tuple[ObservedNativePlan, ObservedNativePlan]]:
    """Freeze only B4 and its exact B3 config metadata, without a B3 run."""
    cases = tuple(enumerate(load_dev30_catalog(root), start=1))
    available = {case.case_id for _, case in cases}
    requested = available if case_ids is None else case_ids
    if not requested or not requested <= available:
        raise ValueError("choose exact case IDs in the frozen DEV30 catalog")
    if len(template.repetitions) != 1:
        raise ValueError("standalone B4 diagnostics require exactly one repetition")
    material = {"template": template.model_dump(mode="json"), "cases": sorted(requested)}
    if atomic_claims:
        material["planning_input_projection"] = B4_ATOMIC_CLAIMS_PROJECTION_VERSION
    if planning_evidence_handles:
        material["planning_evidence_projection"] = PLANNING_EVIDENCE_HANDLES_VERSION
    if reported_location_coverage:
        material["reported_location_coverage"] = REPORTED_LOCATION_COVERAGE_VERSION
    if summary_facts_only:
        material["summary_facts_projection"] = B4_SUMMARY_FACTS_VERSION
    if role_basis_echo:
        material["role_basis_echo"] = B4_ROLE_BASIS_ECHO_VERSION
    if deferred_sop:
        material["deferred_sop"] = b4_deferred_sop.VERSION
    if claim_units:
        material["claim_evidence_units"] = B4_CLAIM_UNITS_VERSION
    digest = sha256(rfc8785.dumps(material)).hexdigest()
    behavior_markers = ((b4_deferred_sop.MARKER if deferred_sop else "")
                        + (B4_CLAIM_UNITS_SUFFIX if claim_units else ""))
    suite = _B4_DIAGNOSTIC_SUITE_PREFIX + digest[:24 - len(behavior_markers)] + behavior_markers
    if role_basis_echo:
        suite += B4_ROLE_BASIS_ECHO_SUFFIX
    if summary_facts_only:
        suite += B4_SUMMARY_FACTS_SUFFIX
    if reported_location_coverage:
        suite += REPORTED_LOCATION_COVERAGE_SUFFIX
    if planning_evidence_handles:
        suite += PLANNING_EVIDENCE_HANDLES_SUFFIX
    if atomic_claims:
        suite += B4_ATOMIC_CLAIMS_SUITE_SUFFIX
    scoped = ObservedCampaignTemplate.model_validate(template.model_dump() | {
        "suite_id": suite, "dt_on_batch_id": suite + "-on", "dt_off_batch_id": suite + "-off",
    })
    selected = tuple((index, case) for index, case in cases if case.case_id in requested)
    return scoped, _build_observed_plans(root, scoped, progress=progress, diagnostic_cases=selected)


def _build_observed_plans(
    root: Path, template: ObservedCampaignTemplate, *, progress: PlanProgress | None = None,
    diagnostic_cases: tuple[tuple[int, Dev30Case], ...] | None = None,
) -> tuple[ObservedNativePlan, ObservedNativePlan]:
    """Bind 240 original cells/repetition to pinned cases, preserving explicit settings."""
    selected = ObservedCampaignTemplate.model_validate(template)
    _report_progress(progress, "catalog", 0, 1)
    cases = (_scoped_cases(root, dev30_campaign_scope(selected.suite_id) == _SCOPE_B4_PILOT)
             if diagnostic_cases is None else diagnostic_cases)
    baselines: tuple[Literal["B1", "B2", "B3", "B4"], ...] = (
        ("B1", "B2", "B3", "B4") if diagnostic_cases is None else ("B3", "B4")
    )
    _report_progress(progress, "catalog", 1, 1)
    roles = tuple(freeze_role(role) for role in observed_roles(
        contract_r5=selected.role_profile_version in {
            OBSERVED_ROLE_CONTRACT_R5, OBSERVED_PLANNING_FINISH_R7,
            OBSERVED_PLANNING_FINISH_R8, OBSERVED_PLANNING_FINISH_R9,
            OBSERVED_PLANNING_FINISH_R10, OBSERVED_PLANNING_FINISH_R11,
        },
        planning_finish_r7=selected.role_profile_version == OBSERVED_PLANNING_FINISH_R7,
        copy_source_findings_r8=selected.role_profile_version == OBSERVED_PLANNING_FINISH_R8,
        grounded_planning_r9=selected.role_profile_version == OBSERVED_PLANNING_FINISH_R9,
        explicit_citation_arrays_r10=selected.role_profile_version == OBSERVED_PLANNING_FINISH_R10,
        strict_output_and_sop_r11=selected.role_profile_version == OBSERVED_PLANNING_FINISH_R11))
    plans = []
    batches: tuple[tuple[Literal["on", "off"], str], ...] = (("on", selected.dt_on_batch_id), ("off", selected.dt_off_batch_id))
    total = len(batches) * len(cases) * len(selected.repetitions) * len(baselines)
    completed = 0
    _report_progress(progress, "freeze", completed, total)
    for condition, batch_id in batches:
        configs = []
        for case_index, case in cases:
            binding = bind_dev30_sources(root, case.case_id, condition)
            source_profile = dev30_source_profile(binding)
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
                common["sop"] = FactorReference.resolved(binding.sop.sop_id, binding.sop.sop_data_version).model_dump(mode="json")
                common["digital_twin"] = (
                    FactorReference.resolved(binding.snapshot.dt_snapshot_id, binding.snapshot.dt_snapshot_version)
                    if condition == "on" else FactorReference.not_applicable("explicit DT-off intervention; SOP remains available")
                ).model_dump(mode="json")
                common["source_profile_sha256"] = binding.source_profile_sha256
                common["replay"]["replay_origin"] = binding.replay_origin
                # This is source binding, not permission to replace a requested seed policy.
                if common["inference"]["seed_policy"] != repetition.randomness.seed_policy:
                    raise ValueError("explicit repetition seed policy differs from public common factors")
                shared = ObservedCommonFactorsV8.model_validate(common)
                scenario = {name: getattr(case.scenario, name) for name in (
                    "scenario_id", "scenario_version", "scenario_instance_id", "evidence_variant",
                )}
                scenario["event_sequence_identity"] = hash_event_sequence(case.scenario)
                b3 = None
                for baseline in baselines:
                    specific: ObservedSingleConfiguration | ObservedRoleConfiguration
                    if baseline in ("B1", "B2"):
                        specific = ObservedSingleConfiguration(
                            kind="single_agent", reasoning_input="raw_evidence" if baseline == "B1" else "canonical_incident_state",
                            prompt=selected.single_agent_prompt, instructions=selected.single_agent_instructions,
                            initial_state_declarations=None if baseline == "B1" else selected.initial_state_declarations,
                        )
                    else:
                        specific = ObservedRoleConfiguration(kind="roles", roles=roles,
                            initial_state_declarations=selected.initial_state_declarations,
                            orchestration=selected.fixed_policy if baseline == "B3" else selected.adaptive_policy)
                    config = freeze_observed_config({
                        "config_id": f"dev30-{condition}-case{case_index}-rep{repetition.repetition_index}-{baseline.lower()}",
                        "suite_id": selected.suite_id, "batch_id": batch_id,
                        "batch_kind": "development_execution", "configuration": baseline,
                        "dt_condition": condition, "repetition_index": repetition.repetition_index,
                        "common_factors": shared, "scenario": scenario, "randomness": repetition.randomness,
                        "configuration_specific": specific, "reference_b3": b3 if baseline == "B4" else None,
                    })
                    if baseline == "B3":
                        b3 = config
                    configs.append(config)
                    completed += 1
                    _report_progress(progress, "freeze", completed, total)
        plans.append(ObservedNativePlan(schema_id="observed_native_plan", schema_version="1.0.0", configs=tuple(configs)))
    result = (plans[0], plans[1])
    if diagnostic_cases is not None:
        _validate_observed_plans(root, result, progress=progress, diagnostic_cases=diagnostic_cases,
                                 diagnostic_suite=selected.suite_id)
    elif progress is None:
        validate_observed_plans(root, result)
    else:
        validate_observed_plans(root, result, progress=progress)
    return result


def _dt_projection(config: ObservedNativeConfig) -> bytes:
    common = config.common_factors.model_dump(mode="json")
    common.pop("digital_twin")
    common["resources"]["source_profile"].pop("digital_twin")
    return rfc8785.dumps({"common": common, "scenario": config.scenario.model_dump(mode="json"),
                         "randomness": config.randomness.model_dump(mode="json"),
                         "configuration": config.configuration,
                         "specific": config.configuration_specific.model_dump(mode="json")})


def _batch_projection(config: ObservedNativeConfig) -> bytes:
    """Only independently checked case sources and explicit per-repetition seeds vary."""
    common = config.common_factors.model_dump(mode="json")
    for name in ("sop", "digital_twin", "source_profile_sha256"):
        common.pop(name)
    common["resources"].pop("source_profile")
    common["replay"].pop("replay_origin")
    common["resources"]["settings"]["seed"] = None
    common["verifier"]["settings"]["seed"] = None
    # These two identities include the explicitly scheduled seed. Everything
    # they cover is compared directly above/below and validated by config8.
    common["acceptance"].pop("assessor")
    common.pop("validator")
    return rfc8785.dumps(common)


def validate_observed_plans(
    root: Path, plans: tuple[ObservedNativePlan, ...], *, progress: PlanProgress | None = None,
) -> None:
    """Independent full-matrix, original-source and fixed-agent DT comparison admission."""
    _validate_observed_plans(root, plans, progress=progress)


def _validate_observed_plans(
    root: Path, plans: tuple[ObservedNativePlan, ...], *, progress: PlanProgress | None = None,
    diagnostic_cases: tuple[tuple[int, Dev30Case], ...] | None = None,
    diagnostic_suite: str | None = None,
) -> None:
    if len(plans) != 2:
        raise ValueError("observed campaign requires exactly two immutable DT batches")
    _report_progress(progress, "validate-batches", 0, len(plans))
    checked = []
    for completed, plan in enumerate(plans, start=1):
        checked.append(ObservedNativePlan.model_validate(plan))
        _report_progress(progress, "validate-batches", completed, len(plans))
    indexed = {plan.configs[0].dt_condition: plan for plan in checked}
    if set(indexed) != {"on", "off"}:
        raise ValueError("observed campaign needs DT-on and DT-off")
    if (len({plan.configs[0].suite_id for plan in checked}) != 1
            or len({plan.configs[0].batch_id for plan in checked}) != 2):
        raise ValueError("observed DT batches must have distinct immutable identities")
    suite = checked[0].configs[0].suite_id
    pilot = _check_scope(suite, *(plan.configs[0].batch_id for plan in checked))
    baselines: tuple[Literal["B1", "B2", "B3", "B4"], ...] = ("B1", "B2", "B3", "B4")
    if diagnostic_cases is not None:
        if (diagnostic_suite != suite or not suite.startswith(_B4_DIAGNOSTIC_SUITE_PREFIX)
                or any(plan.configs[0].batch_id != suite + "-" + condition
                       for condition, plan in indexed.items())):
            raise ValueError("diagnostic plan does not match its frozen case scope")
        cases = {case.case_id: case for _, case in diagnostic_cases}
        baselines = ("B3", "B4")
    else:
        if suite.startswith(_B4_DIAGNOSTIC_SUITE_PREFIX):
            raise ValueError("a standalone B4 diagnostic is not an official observed campaign")
        cases = {case.case_id: case for _, case in _scoped_cases(root, pilot)}
    repetitions = {config.repetition_index for config in indexed["on"].configs}
    if (pilot or diagnostic_cases is not None) and len(repetitions) != 1:
        raise ValueError("the frozen B4 scope requires exactly one repetition")
    expected = {(case_id, repetition, baseline) for case_id in cases for repetition in repetitions
                for baseline in baselines}
    inventories = []
    models = set()
    batch_resources: bytes | None = None
    baseline_specific: dict[str, bytes] = {}
    repetition_randomness: dict[int, bytes] = {}
    total = len(CONDITIONS) * len(expected)
    completed = 0
    _report_progress(progress, "validate", completed, total)
    for condition in CONDITIONS:
        # Share one independently verified immutable source snapshot across the
        # baselines/repetitions of a case in this invocation only. Every new
        # validation re-reads the source files; this grants no runtime authority.
        sources: dict[str, tuple[Dev30SourceBinding, SourceToolProfileV2]] = {}
        inventory = {(config.scenario.scenario_instance_id, config.repetition_index, config.configuration): config
                     for config in indexed[condition].configs}
        if set(inventory) != expected:
            raise ValueError("observed campaign must retain every case/repetition/B1-B4 cell for its frozen scope")
        for config in inventory.values():
            projection = _batch_projection(config)
            if batch_resources is None:
                batch_resources = projection
            elif projection != batch_resources:
                raise ValueError("observed batch changed fixed inference/transport/verifier/tool resources across cases")
            specific = rfc8785.dumps(config.configuration_specific.model_dump(mode="json"))
            if baseline_specific.setdefault(config.configuration, specific) != specific:
                raise ValueError("observed batch changed a baseline prompt/role/policy across cases")
            randomness = rfc8785.dumps(config.randomness.model_dump(mode="json"))
            if repetition_randomness.setdefault(config.repetition_index, randomness) != randomness:
                raise ValueError("observed cases do not share the explicit repetition seed schedule")
            case = cases[config.scenario.scenario_instance_id]
            if case.case_id not in sources:
                binding = bind_dev30_sources(root, case.case_id, condition)
                sources[case.case_id] = (binding, dev30_source_profile(binding))
            binding, source_profile = sources[case.case_id]
            if config.scenario.event_sequence_identity != hash_event_sequence(case.scenario):
                raise ValueError("observed frozen scenario differs from independent original events")
            if any(getattr(config.scenario, name) != getattr(case.scenario, name)
                   for name in ("scenario_id", "scenario_version", "evidence_variant")):
                raise ValueError("observed scenario selection differs from independent original case")
            if (config.common_factors.resources.source_profile != source_profile
                    or config.common_factors.source_profile_sha256 != binding.source_profile_sha256
                    or config.common_factors.replay.replay_origin != binding.replay_origin):
                raise ValueError("observed frozen sources differ from pinned case source selection")
            if config.common_factors.sop != FactorReference.resolved(binding.sop.sop_id, binding.sop.sop_data_version):
                raise ValueError("observed SOP factor differs from independently pinned case source")
            if condition == "on" and config.common_factors.digital_twin != FactorReference.resolved(
                binding.snapshot.dt_snapshot_id, binding.snapshot.dt_snapshot_version,
            ):
                raise ValueError("observed DT factor differs from independently pinned case snapshot")
            models.add(rfc8785.dumps(config.common_factors.model.model_dump(mode="json")))
            completed += 1
            _report_progress(progress, "validate", completed, total)
        inventories.append(inventory)
    if len(models) != 1:
        raise ValueError("models must remain separate observed campaigns")
    _report_progress(progress, "pair", 0, len(expected))
    for completed, key in enumerate(expected, start=1):
        if _dt_projection(inventories[0][key]) != _dt_projection(inventories[1][key]):
            raise ValueError("observed paired comparison changed an agent/scenario/settings/SOP factor beyond DT")
        _report_progress(progress, "pair", completed, len(expected))


def read_observed_plans(
    directory: Path, *, progress: PlanProgress | None = None,
) -> tuple[ObservedNativePlan, ObservedNativePlan]:
    plans = []
    _report_progress(progress, "read", 0, len(CONDITIONS))
    for completed, condition in enumerate(CONDITIONS, start=1):
        document = strict_json_loads((directory / ("dt-" + condition) / "plan.json").read_bytes())
        if not isinstance(document, dict):
            raise TypeError("observed native plan must be a JSON object")
        check_envelope(document, "observed_native_plan", frozenset({"1.0.0"}))
        plan = ObservedNativePlan.model_validate(document)
        if plan.configs[0].dt_condition != condition:
            raise ValueError("observed plan directory differs from original DT condition")
        plans.append(plan)
        _report_progress(progress, "read", completed, len(CONDITIONS))
    return plans[0], plans[1]


def write_observed_plans(directory: Path, *, root: Path, plans: tuple[ObservedNativePlan, ObservedNativePlan]) -> None:
    validate_observed_plans(root, plans)
    files = {"dt-" + plan.configs[0].dt_condition + "/plan.json": rfc8785.dumps(plan.model_dump(mode="json")) for plan in plans}

    def verify(path: Path) -> None:
        actual = read_observed_plans(path)
        if actual != plans:
            raise ValueError("published observed plans differ from their original frozen bytes")
        validate_observed_plans(root, actual)

    _publish(directory, files, verify)
