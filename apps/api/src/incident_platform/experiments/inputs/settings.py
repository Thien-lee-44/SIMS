"""Settings and saved results for the current B1–B4 experiment."""

import json
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from sys import getsizeof
from typing import Annotated, Final, Literal, Self, get_args

from pydantic import Field, JsonValue, ValidationError, model_validator

from incident_platform.agents.role_ids import ROLE_PLANNING, ROLE_SOP_CONTEXT_RETRIEVAL
from incident_platform.agents.role_settings import SavedRoleDefinition
from incident_platform.agents.roles import ROLE_SET
from incident_platform.agents.router import AdaptivePolicy
from incident_platform.agents.workflow import FixedWorkflowPolicy
from incident_platform.common.content_hash import hash_json
from incident_platform.common.validation import build_rule_pipeline
from incident_platform.contracts.artifact_references import JSON_FORMAT_RFC8785, SHA256_ALGORITHM
from incident_platform.contracts.baselines import B1, B2, B3, B4
from incident_platform.contracts.errors import violations_from_pydantic
from incident_platform.contracts.experiment_hashes import (
    COMPARISON_RUN_HASH_RULE,
    COMPARISON_SHARED_HASH_RULE,
    RunConfigHash,
    RunSharedSettingsHash,
)
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.incident_reply import POLICY_HANDOFF, RunOutcome
from incident_platform.contracts.source_copy import copy_source_values
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.text import NonBlankText
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.experiments.inputs.digital_twin_conditions import (
    DIGITAL_TWIN_ON,
    DigitalTwinCondition,
)
from incident_platform.experiments.inputs.evidence_run_records import (
    EvidenceCaseSettings,
    EvidenceRunFactors,
)
from incident_platform.experiments.inputs.reasoning_input import RUN_INPUT_RAW_EVIDENCE
from incident_platform.experiments.inputs.transport_settings import (
    INSTALLED_MODEL_WORKER,
    OPENAI_DEFAULTS_POLICY,
    OPENAI_MODEL_DEFAULTS_POLICY,
    OPENAI_PAIRED_SOURCE_BUDGET,
    OPENAI_REQUIRED_CLAIMS_POLICY,
    ObservedGeminiTransport,
    ObservedModalTransport,
    ObservedResponsesTransport,
    ObservedTransportDeclaration,
)
from incident_platform.experiments.runs.model_calls import ObservedCallResources
from incident_platform.experiments.storage.paired_records import InitialStateDeclarations
from incident_platform.experiments.storage.run_records import (
    FACTOR_NOT_USED,
    FACTOR_RESOLVED,
    NO_STATE_TO_SAVE,
    RUN_CANCELLED,
    RUN_COMPLETED,
    RUN_FAILED,
    RUN_FAILURE_CANCELLED,
    RUN_FAILURE_TIMEOUT,
    RUN_TIMED_OUT,
    RUN_UNRESOLVED,
    SEED_SUPPORTED,
    STATE_SAVE_UNCONFIRMED,
    STATE_SAVED,
    ExperimentRecordError,
    FactorReference,
    FailureClass,
    MissingHash,
    RandomnessFactor,
    RunUsage,
    SeedSupport,
    Sha256Hex,
)
from incident_platform.inference.model import NonNegativeInt, PositiveInt, PromptReference
from incident_platform.output.check_source_claims import (
    GEMINI_REQUEST_VERIFIER,
    OPENAI_COMPACT_BASIS_ECHO_VERIFIER,
    OPENAI_COMPACT_CLAIMS_VERIFIER,
    OPENAI_COMPACT_EVIDENCE_ALIASES_VERIFIER,
    OPENAI_DEFAULTS_VERIFIER,
    OPENAI_MODEL_DEFAULTS_VERIFIER,
    OPENAI_REQUIRED_CLAIMS_VERIFIER,
    VERIFIER_VERSION,
    ObservedVerifierProfile,
    observed_verifier_identity,
)
from incident_platform.output.full_model import FullRecord
from incident_platform.output.model import OutputKind
from incident_platform.output.reference_output import CommonBasis, RawEvidenceScopeBasis
from incident_platform.output.source_output_settings import (
    ObservedAcceptancePolicy,
    observed_policy_version,
)
from incident_platform.scenario.model import EvidenceVariant
from incident_platform.tracing.model import TraceLimits

B1_WIRE_SUITE_SUFFIX = "-claim-ids"
B1_WIRE_GUIDANCE_VERSION = "model-claim-ids"
B1_WIRE_GUIDANCE = (
    " For each new assessment.claims[].claim_id you author, use a short unique ID: "
    "claim-01, claim-02, etc. Do not alter IDs supplied by any source. "
    "Emit each JSON key exactly once per object, including nested objects."
)

# Three characters so B3 batch IDs stay within the existing 128-character contract.
IMPACT_QUESTION_SUITE_MARKER = "-impact-questions"
IMPACT_QUESTION_GUIDANCE_VERSION = "ask-about-impact"
IMPACT_QUESTION_GUIDANCE = (
    "When impact is material to the decision, name the affected service, load, or operational "
    "function only if supported by supplied evidence, SOP findings, or allowed State. "
    "If unknown, ask which service, load, or operational function is affected. Put that check "
    "in the handoff if authorized review is independently required."
)


OPENAI_STRICT_OUTPUT_AND_SOP_PROMPT = "strict-output-and-sop"
NESTED_CITATION_INPUT = "nested-citations"
NESTED_CITATION_SUITE_SUFFIX = "-" + NESTED_CITATION_INPUT
B1_RAW_SOP_REFERENCE_SUITE_PREFIX = "b1-raw-sop-"
B2_STATE_EVIDENCE_SUITE_PREFIX = "b2-state-evidence-"
B1_B2_EVIDENCE_SUITE_PREFIX = "b1-b2-evidence-"
B2_STATE_EVIDENCE_INPUT = "state-evidence-list"
B1_RAW_SOP_REFERENCE_INPUT = "raw-sop-reference"
B1_RAW_SOP_REFERENCE_GUIDANCE = (
    " On raw evidence, each supplied source_findings[i].evaluation is the complete raw SOP reference "
    "object, not a string, a wrapper, the full SOP result, or a State SOP reference. Copy each "
    "entire evaluation object literally, including its schema_id, evaluation_id, "
    "artifact_sha256, hash_algorithm, json_format, and hash_fields. Do not assemble it "
    "from separately named observations or edit a value. For a supported SOP citation, use that "
    "same delivered raw reference with the corresponding step_ref. Do not fabricate any reference."
)


def has_impact_question_guidance(suite_id: str) -> bool:
    return f"{IMPACT_QUESTION_SUITE_MARKER}-" in f"{suite_id}-"


class CampaignFactors(EvidenceRunFactors):
    transport: ObservedTransportDeclaration
    resources: ObservedCallResources
    acceptance: ObservedAcceptancePolicy
    verifier: ObservedVerifierProfile
    trace_limits: TraceLimits
    source_profile_sha256: Sha256Hex
    source_read_policy: Literal["case-source-reads"]

    @model_validator(mode="after")
    def _effective(self) -> Self:
        expected_provider = {
            "modal_chat": "modal",
            "openai_responses": "openai",
            "gemini_generate_content": "google-gemini",
            INSTALLED_MODEL_WORKER: "transformers-worker",
        }[self.transport.kind]
        expected_verifier = VERIFIER_VERSION
        if isinstance(self.transport, ObservedGeminiTransport):
            expected_verifier = GEMINI_REQUEST_VERIFIER
        elif isinstance(self.transport, ObservedResponsesTransport) and (
            self.transport.settings_evidence_policy == OPENAI_DEFAULTS_POLICY
        ):
            expected_verifier = OPENAI_DEFAULTS_VERIFIER
        elif isinstance(self.transport, ObservedResponsesTransport) and (
            self.transport.settings_evidence_policy == OPENAI_MODEL_DEFAULTS_POLICY
        ):
            expected_verifier = OPENAI_MODEL_DEFAULTS_VERIFIER
        elif isinstance(self.transport, ObservedResponsesTransport) and (
            self.transport.settings_evidence_policy == OPENAI_REQUIRED_CLAIMS_POLICY
        ):
            expected_verifier = (
                self.verifier.implementation if self.verifier.implementation in (
                    OPENAI_COMPACT_CLAIMS_VERIFIER, OPENAI_COMPACT_BASIS_ECHO_VERIFIER,
                    OPENAI_COMPACT_EVIDENCE_ALIASES_VERIFIER,
                ) else OPENAI_REQUIRED_CLAIMS_VERIFIER
            )
        if self.verifier.implementation != expected_verifier:
            raise ValueError("verifier evidence policy differs from saved transport")
        if isinstance(self.transport, ObservedGeminiTransport) and (
            self.verifier.expected_resolved_model_id != self.transport.expected_resolved_model_id
        ):
            raise ValueError("Gemini verifier resolution differs from the transport")
        if self.model.provider != expected_provider:
            raise ValueError("observed model provider differs from explicit transport")
        if (self.transport.limits.max_request_bytes < self.inference.limits.max_input_chars
                or self.transport.limits.max_response_bytes < self.inference.limits.max_output_chars):
            raise ValueError("observed HTTP byte limits are smaller than the content limits")
        if isinstance(self.transport, ObservedModalTransport):
            tokens = self.inference.settings.max_output_tokens
            if tokens is not None and tokens > self.transport.limits.max_output_tokens:
                raise ValueError("observed transport would cap requested output tokens")
        for field, expected in (("model", self.model), ("limits", self.inference.limits)):
            if getattr(self.resources, field) != expected or getattr(self.verifier, field) != expected:
                raise ValueError("observed reasoning/verifier common resources differ")
        if self.resources.settings != self.verifier.settings:
            raise ValueError("observed reasoning and verification effective settings differ")
        if self.resources.timeout_ms != self.inference.timeout_ms or self.verifier.timeout_ms != self.inference.timeout_ms:
            raise ValueError("observed reasoning and verification timeouts differ")
        if self.resources.max_calls != self.acceptance.policy.max_agent_calls:
            raise ValueError("The model call limit does not match the output check's call limit.")
        if self.acceptance.assessor != observed_verifier_identity(self.verifier):
            raise ValueError("observed verifier identity differs from exact acceptance")
        if self.output != OutputKind.WITH_SOURCE_FINDINGS:
            raise ValueError("The campaign requires output with source findings.")
        if self.validator != FactorReference.resolved("observed-output-acceptance", observed_policy_version(self.acceptance)):
            raise ValueError("The saved validator does not match the output review rules.")
        tool_digest = hash_json([tool.model_dump(mode="json") for tool in self.resources.tools])
        if self.tool_registry != FactorReference.resolved("observed-read-only-tools", "sha256-" + tool_digest):
            raise ValueError("observed tool factor differs from complete saved registry")
        if not self.resources.source_profile.sop:
            raise ValueError("Each Digital Twin setting needs the SOP.")
        return self


class ObservedSingleConfiguration(FullRecord):
    kind: Literal["single_agent"]
    reasoning_input: Literal["raw_evidence", "incident_state"]
    prompt: PromptReference
    instructions: NonBlankText
    initial_state_declarations: InitialStateDeclarations | None

    @model_validator(mode="after")
    def _representation(self) -> Self:
        if (self.reasoning_input == RUN_INPUT_RAW_EVIDENCE) != (self.initial_state_declarations is None):
            raise ValueError("B1 uses raw evidence. B2 needs the incident state settings.")
        return self


class ObservedRoleConfiguration(FullRecord):
    kind: Literal["roles"]
    roles: tuple[SavedRoleDefinition, ...]
    initial_state_declarations: InitialStateDeclarations
    orchestration: Annotated[FixedWorkflowPolicy | AdaptivePolicy, Field(discriminator="policy_id")]

    @model_validator(mode="after")
    def _roles(self) -> Self:
        if tuple(role.role_id for role in self.roles) != tuple(role.role_id for role in ROLE_SET):
            raise ValueError("observed role configuration requires the original five-role order")
        from incident_platform.persistence.roles.source_role_records import (
            is_installed_observed_role_profile,
        )

        if not is_installed_observed_role_profile(self.roles):
            raise ValueError("The role settings must match the installed tools and the rules for reading sources.")
        return self


ComparisonSettingsSchema = Literal["comparison_settings"]
COMPARISON_SETTINGS_SCHEMA: Final = get_args(ComparisonSettingsSchema)[0]


class ObservedNativeConfig(FullRecord):
    schema_id: ComparisonSettingsSchema
    config_id: StableId
    suite_id: StableId
    batch_id: StableId
    batch_kind: Literal["comparison_run", "workflow_check"]
    configuration: Literal["B1", "B2", "B3", "B4"]
    dt_condition: DigitalTwinCondition
    repetition_index: PositiveInt
    common_factors: CampaignFactors
    scenario: EvidenceCaseSettings
    randomness: RandomnessFactor
    configuration_specific: Annotated[ObservedSingleConfiguration | ObservedRoleConfiguration, Field(discriminator="kind")]
    config_hash: Annotated[RunConfigHash | MissingHash, Field(discriminator="status")]
    comparison_inputs_hash: Annotated[RunSharedSettingsHash | MissingHash, Field(discriminator="status")]

    @model_validator(mode="after")
    def _effective(self) -> Self:
        issues = _check_run_settings(self, None)
        if issues:
            raise ValueError(issues[0])
        return self

    @property
    def uses_paired_source_budget(self) -> bool:
        transport = self.common_factors.transport
        return (isinstance(transport, ObservedResponsesTransport)
                and transport.source_budget_policy == OPENAI_PAIRED_SOURCE_BUDGET)

    @property
    def source_tool_attempt_limit(self) -> int:
        if self.uses_paired_source_budget:
            # Reserve a current-basis SOP reevaluation for role pipelines that
            # legitimately advance State after their initial source reads.
            return 2 if self.configuration in (B1, B2) else 3
        return self.common_factors.resources.tool_limits.max_attempts


def _check_randomness(config: ObservedNativeConfig, _context: None) -> tuple[str, ...]:
    common, randomness = config.common_factors, config.randomness
    if (
        common.inference.settings.seed is not None
        or common.inference.seed_policy != randomness.seed_policy
    ):
        return ("observed requested seed belongs only to explicit randomness",)
    if common.inference.settings.model_copy(
        update={"seed": randomness.requested_seed}
    ) != common.resources.settings:
        return ("observed effective settings differ from explicit repetition seed",)
    return ()


def _check_building_map(config: ObservedNativeConfig, _context: None) -> tuple[str, ...]:
    common = config.common_factors
    has_map = bool(common.resources.source_profile.digital_twin)
    if has_map != (config.dt_condition == DIGITAL_TWIN_ON) or common.digital_twin.status != (
        FACTOR_RESOLVED if has_map else FACTOR_NOT_USED
    ):
        return ("The saved source settings do not match the Digital Twin setting.",)
    return ()


def _check_single_agent(
    config: ObservedNativeConfig, specific: ObservedSingleConfiguration
) -> tuple[str, ...]:
    expected = B1 if specific.reasoning_input == RUN_INPUT_RAW_EVIDENCE else B2
    if config.configuration != expected:
        return ("The agent input does not match the selected baseline.",)
    return ()


def _check_roles(
    config: ObservedNativeConfig, specific: ObservedRoleConfiguration
) -> tuple[str, ...]:
    common = config.common_factors
    expected = B3 if isinstance(specific.orchestration, FixedWorkflowPolicy) else B4
    if config.configuration != expected:
        return ("The baseline does not match how the roles run.",)
    allowed = tuple(tool.declaration for tool in common.resources.tools)
    if any(tool not in allowed for role in specific.roles for tool in role.allowed_tools):
        return ("A role uses a tool that is missing from the checked tool list.",)
    if isinstance(specific.orchestration, AdaptivePolicy) and any(
        getattr(specific.orchestration, field) != getattr(common.acceptance.policy, field)
        for field in ("max_retrievals", "max_replans", "max_agent_calls")
    ):
        return ("observed B4 routing limits differ from common acceptance resources",)
    return ()


def _check_run_kind(config: ObservedNativeConfig, _context: None) -> tuple[str, ...]:
    specific = config.configuration_specific
    if isinstance(specific, ObservedSingleConfiguration):
        return _check_single_agent(config, specific)
    return _check_roles(config, specific)


def _check_saved_hashes(config: ObservedNativeConfig, _context: None) -> tuple[str, ...]:
    if (
        isinstance(config.config_hash, RunConfigHash)
        and config.config_hash != hash_run_settings(config)
    ):
        return ("observed config hash differs from checked effective values",)
    if (
        isinstance(config.comparison_inputs_hash, RunSharedSettingsHash)
        and config.comparison_inputs_hash != hash_comparison_settings(config)
    ):
        return ("The comparison settings hash differs from the effective settings.",)
    return ()


_check_run_settings = build_rule_pipeline(
    _check_randomness, _check_building_map, _check_run_kind, _check_saved_hashes, stop_on_error=True
)


class _RunHashCache:
    def __init__(self) -> None:
        self.digests: dict[str, str] = {}
        self.key_bytes = 0

    def digest(self, fields: dict[str, object]) -> str:
        # The cache key keeps strings and numeric types from the model dump.
        key = json.dumps(fields, ensure_ascii=False, separators=(",", ":"))
        prior = self.digests.get(key)
        if prior is not None:
            return prior
        digest = hash_json(fields)
        key_bytes = getsizeof(key)
        if len(self.digests) < 1024 and self.key_bytes + key_bytes <= 16 * 1024 * 1024:
            self.digests[key] = digest
            self.key_bytes += key_bytes
        return digest


_run_hash_cache: ContextVar[_RunHashCache | None] = ContextVar(
    "run_hash_cache", default=None,
)


@contextmanager
def reuse_run_hashes() -> Iterator[None]:
    """Reuse hashes within one save. Source and permission checks still run."""
    memo = _RunHashCache()
    token = _run_hash_cache.set(memo)
    try:
        yield
    finally:
        memo.digests.clear()
        _run_hash_cache.reset(token)


type RunHashFields = Callable[[ObservedNativeConfig], dict[str, object]]


def _hash_selected_fields(config: ObservedNativeConfig, select_fields: RunHashFields) -> str:
    fields = select_fields(config)
    memo = _run_hash_cache.get()
    return memo.digest(fields) if memo is not None else hash_json(fields)


def role_source_usage_guidance(config: ObservedNativeConfig, role_id: str | None) -> str | None:
    """Add source rules for the two roles that read evidence."""
    if not config.uses_paired_source_budget or role_id not in (ROLE_SOP_CONTEXT_RETRIEVAL, ROLE_PLANNING):
        return None
    guidance = (
        "A real source.sop.evaluate observation is mandatory on the final State basis. "
        "Read relevant Digital Twin data before checking the SOP so that its checks can use the data. "
        "Reserve a call to evaluate SOP again if a legitimate State advance invalidates the earlier basis. "
        "Never invent observations or State IDs."
    )
    if role_id == ROLE_SOP_CONTEXT_RETRIEVAL:
        guidance += (
            "Source reads alone do not require State mutations. Return proposals=[] unless an independently "
            "grounded State change is necessary; keep existing conflicts and unknowns."
        )
    else:
        guidance += "Do not provide the final planning JSON until current-basis SOP is available."
    return guidance


def _select_run_settings(config: ObservedNativeConfig) -> dict[str, object]:
    return config.model_dump(mode="json", include={
        "common_factors", "scenario", "randomness", "configuration", "configuration_specific",
        "dt_condition",
    })


def _select_comparison_fields(config: ObservedNativeConfig) -> dict[str, object]:
    return config.model_dump(mode="json", include={"common_factors", "scenario", "dt_condition"})


def hash_run_settings(config: ObservedNativeConfig) -> RunConfigHash:
    return RunConfigHash(status="computed", value=_hash_selected_fields(config, _select_run_settings),
                               hash_algorithm=SHA256_ALGORITHM, json_format=JSON_FORMAT_RFC8785,
                               hash_fields=COMPARISON_RUN_HASH_RULE)


def hash_comparison_settings(config: ObservedNativeConfig) -> RunSharedSettingsHash:
    return RunSharedSettingsHash(
        status="computed", value=_hash_selected_fields(config, _select_comparison_fields),
        hash_algorithm=SHA256_ALGORITHM, json_format=JSON_FORMAT_RFC8785,
        hash_fields=COMPARISON_SHARED_HASH_RULE,
    )


def check_run_settings_hashes(config: ObservedNativeConfig) -> RunConfigHash:
    config_hash = hash_run_settings(config)
    if config.config_hash != config_hash:
        raise ValueError("The run settings do not match their saved hash.")
    if config.comparison_inputs_hash != hash_comparison_settings(config):
        raise ValueError("The settings used to compare runs do not match their saved hash.")
    return config_hash


def add_run_settings_hashes(document: Mapping[str, object]) -> ObservedNativeConfig:
    candidate = dict(document)
    candidate.update(schema_id=COMPARISON_SETTINGS_SCHEMA,
                     config_hash=MissingHash.unavailable("hash_not_calculated"),
                     comparison_inputs_hash=MissingHash.unavailable("hash_not_calculated"))
    checked = ObservedNativeConfig.model_validate(candidate)
    return ObservedNativeConfig.model_validate(checked.model_copy(update={
        "config_hash": hash_run_settings(checked), "comparison_inputs_hash": hash_comparison_settings(checked),
    }))


def parse_observed_config(value: object) -> ObservedNativeConfig:
    document = copy_source_values(value)
    if not isinstance(document, Mapping):
        raise TypeError("observed configuration must be an object")
    config = ObservedNativeConfig.model_validate(document)
    check_run_settings_hashes(config)
    return config


def load_observed_config(raw: str | bytes) -> ObservedNativeConfig:
    return parse_observed_config(strict_json_loads(raw))


ComparisonPlanKind = Literal["comparison_plan"]
COMPARISON_PLAN: Final = get_args(ComparisonPlanKind)[0]


class ObservedNativePlan(FullRecord):
    schema_id: ComparisonPlanKind
    configs: Annotated[tuple[ObservedNativeConfig, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def _matrix(self) -> Self:
        first = self.configs[0]
        ids, cells = set(), set()
        groups: dict[tuple[str, int], list[ObservedNativeConfig]] = {}
        for config in self.configs:
            check_run_settings_hashes(config)
            if (config.suite_id, config.batch_id, config.dt_condition) != (first.suite_id, first.batch_id, first.dt_condition):
                raise ValueError("Use one Digital Twin setting for the entire batch.")
            cell = (config.scenario.scenario_instance_id, config.repetition_index, config.configuration)
            if config.config_id in ids or cell in cells:
                raise ValueError("observed native configuration/cell cannot repeat")
            ids.add(config.config_id)
            cells.add(cell)
            groups.setdefault(cell[:2], []).append(config)
        for group in groups.values():
            common = group[0].common_factors
            if any(config.common_factors != common or config.randomness != group[0].randomness for config in group):
                raise ValueError("observed matched cell differs in common effective factors")
            selected = {config.configuration: config for config in group}
            if B1 in selected and B2 in selected:
                a, b = selected[B1].configuration_specific, selected[B2].configuration_specific
                if not isinstance(a, ObservedSingleConfiguration) or not isinstance(b, ObservedSingleConfiguration) or (a.prompt, a.instructions) != (b.prompt, b.instructions):
                    raise ValueError("observed B1/B2 differ beyond input representation")
        return self


class _SavedRunFields(FullRecord):
    run_id: StableId
    config_id: StableId
    config_hash: RunConfigHash
    comparison_inputs_hash: RunSharedSettingsHash
    suite_id: StableId
    batch_id: StableId
    configuration: Literal["B1", "B2", "B3", "B4"]
    dt_condition: DigitalTwinCondition
    scenario_id: StableId
    scenario_input_id: StableId
    scenario_instance_id: StableId
    evidence_variant: EvidenceVariant
    repetition_index: PositiveInt
    trace_id: StableId
    ingestion_trace_id: StableId
    incident_id: StableId
    role_execution_id: StableId | None
    decision_command_id: StableId | None
    retry_of_run_id: StableId | None
    seed: NonNegativeInt | None
    seed_support: SeedSupport
    started_at: UtcTimestamp
    finished_at: UtcTimestamp
    duration_ms: NonNegativeInt
    execution_status: Literal["completed", "failed", "timeout", "cancelled", "unresolved"]
    failure_class: FailureClass | None
    failure_details: dict[str, JsonValue] | None
    final_outcome: RunOutcome | None
    state_commit_status: Literal["not_applicable", "not_started", "confirmed_durable", "unresolved"]
    final_basis: CommonBasis | None
    acceptance_basis: CommonBasis | None
    usage: RunUsage

    @model_validator(mode="after")
    def _outcome(self) -> Self:
        completed = self.execution_status == RUN_COMPLETED
        if self.finished_at < self.started_at:
            raise ValueError("observed attempt finished before its original start")
        if self.retry_of_run_id == self.run_id or self.trace_id == self.ingestion_trace_id:
            raise ValueError("observed attempt requires distinct retry and trace identities")
        if completed != (self.final_outcome is not None):
            raise ValueError("observed final outcome requires completed original execution")
        if completed and (self.failure_class is not None or self.failure_details is not None):
            raise ValueError("completed observed attempt cannot contain failure metadata")
        if not completed and (self.failure_class is None or self.failure_details is None):
            raise ValueError("failed/unresolved observed attempt requires original failure metadata")
        if self.execution_status != RUN_UNRESOLVED and self.failure_class is not None and {
            RUN_FAILURE_TIMEOUT: RUN_TIMED_OUT, RUN_FAILURE_CANCELLED: RUN_CANCELLED,
        }.get(self.failure_class, RUN_FAILED) != self.execution_status:
            raise ValueError("observed failure class differs from actual execution status")
        if self.seed is not None and self.seed_support != SEED_SUPPORTED:
            raise ValueError("observed effective seed cannot be fabricated")
        raw = self.configuration == B1
        if raw and (self.role_execution_id is not None or self.decision_command_id is not None):
            raise ValueError("B1 uses raw evidence and cannot include a state decision ID or role run ID.")
        if raw != (self.state_commit_status == NO_STATE_TO_SAVE):
            raise ValueError("Only B1 runs without saving incident state.")
        if self.final_basis is not None:
            basis = self.final_basis
            identity = ((basis.run_id, basis.incident_id) if isinstance(basis, RawEvidenceScopeBasis)
                        else (basis.state.run_id, basis.state.incident_id))
            if isinstance(basis, RawEvidenceScopeBasis) != raw or identity != (self.run_id, self.incident_id):
                raise ValueError("The saved evidence or incident state belongs to a different run or input type.")
        if completed and (self.final_basis is None or (not raw and self.state_commit_status != STATE_SAVED)):
            raise ValueError("A finished run needs its original evidence selection or its saved incident state.")
        if (self.acceptance_basis is not None and self.final_basis is not None
                and self.acceptance_basis != self.final_basis and self.final_outcome != POLICY_HANDOFF):
            raise ValueError("observed acceptance basis differs from original final active basis")
        if self.acceptance_basis is not None:
            basis = self.acceptance_basis
            identity = ((basis.run_id, basis.incident_id) if isinstance(basis, RawEvidenceScopeBasis)
                        else (basis.state.run_id, basis.state.incident_id))
            if isinstance(basis, RawEvidenceScopeBasis) != raw or identity != (self.run_id, self.incident_id):
                raise ValueError("observed acceptance basis differs from original attempt")
        if self.state_commit_status == STATE_SAVE_UNCONFIRMED and self.final_basis is not None:
            raise ValueError("unresolved State cannot claim a confirmed final basis")
        return self


ComparisonRunSchema = Literal["comparison_run"]
SelectedRunKind = Literal["selected_b4_run"]
COMPARISON_RUN_SCHEMA: Final = get_args(ComparisonRunSchema)[0]
SELECTED_B4_RUN: Final = get_args(SelectedRunKind)[0]


class ObservedNativeRun(_SavedRunFields):
    schema_id: ComparisonRunSchema


class SelectedB4Run(_SavedRunFields):
    """Save the result of a B4 case selected for comparison."""

    schema_id: SelectedRunKind

    @model_validator(mode="after")
    def _independent(self) -> Self:
        if self.configuration != B4:
            raise ValueError("a selected B4 result requires B4 settings")
        return self


def parse_observed_run(value: object) -> ObservedNativeRun:
    document = copy_source_values(value)
    if not isinstance(document, Mapping):
        raise TypeError("observed run must be an object")
    try:
        return ObservedNativeRun.model_validate(document)
    except ValidationError as exc:
        raise ExperimentRecordError(
            COMPARISON_RUN_SCHEMA, tuple(violations_from_pydantic(exc)),
        ) from exc
