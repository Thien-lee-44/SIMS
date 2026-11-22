"""Exact output4/source2 native configuration, attempt and immutable-plan companions.

Config6/run6 and B4 config7 retain their original readers. This family freezes
observation-only sources, shared acceptance and the original role/router policy;
neither a parsed configuration nor an archive grants runtime ownership.
"""

import json
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
from sys import getsizeof
from typing import Annotated, Literal, Self

import rfc8785
from pydantic import Field, JsonValue, model_validator

from incident_platform.agents.roles import ROLE_SET
from incident_platform.agents.router import AdaptivePolicy
from incident_platform.agents.workflow import FixedWorkflowPolicy, RoleExecutionPolicy
from incident_platform.contracts.envelope import check_envelope
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.source_snapshot import source_snapshot
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.text import NonBlankText
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.experiments.observed_call_integration import ObservedCallResources
from incident_platform.experiments.observed_native_hash import (
    ObservedConfigHashV8,
    ObservedSharedHashV8,
)
from incident_platform.experiments.observed_transport import (
    OPENAI_DEFAULTS_POLICY,
    OPENAI_MODEL_DEFAULTS_POLICY,
    OPENAI_PAIRED_SOURCE_BUDGET,
    OPENAI_REQUIRED_CLAIMS_POLICY,
    ObservedGeminiTransport,
    ObservedModalTransport,
    ObservedResponsesTransport,
    ObservedTransportDeclaration,
)
from incident_platform.experiments.paired_records import InitialStateDeclarations
from incident_platform.experiments.pilot_records import CommonFactorsV2, ScenarioFactorV2
from incident_platform.experiments.records import (
    DerivedIdentity,
    FactorReference,
    FailureClass,
    RandomnessFactor,
    RunUsage,
    SeedSupport,
    Sha256Hex,
)
from incident_platform.experiments.role_configuration import FrozenRole
from incident_platform.inference.model import NonNegativeInt, PositiveInt, PromptReference
from incident_platform.output.common_model import BoundRawBasis, CommonBasis
from incident_platform.output.full_model import FullRecord
from incident_platform.output.observed_context import (
    ObservedAcceptancePolicy,
    observed_policy_version,
)
from incident_platform.output.observed_verifier import (
    GEMINI_REQUEST_VERIFIER,
    OPENAI_DEFAULTS_VERIFIER,
    OPENAI_MODEL_DEFAULTS_VERIFIER,
    OPENAI_REQUIRED_CLAIMS_VERIFIER,
    OPENAI_COMPACT_BASIS_ECHO_VERIFIER,
    OPENAI_COMPACT_CLAIMS_VERIFIER,
    OPENAI_COMPACT_EVIDENCE_ALIASES_VERIFIER,
    VERIFIER_VERSION,
    ObservedVerifierProfile,
    observed_verifier_identity,
)
from incident_platform.scenario.model import EvidenceVariant
from incident_platform.tracing.model import TraceLimits


def exact(value: FullRecord) -> bytes:
    return rfc8785.dumps(value.model_dump(mode="json"))


B1_WIRE_SUITE_SUFFIX = "-b1wire-r1"
B1_WIRE_GUIDANCE_VERSION = "b1-model-authored-wire-r1"
B1_WIRE_GUIDANCE = (
    " For each new assessment.claims[].claim_id you author, use a short unique ID: "
    "claim-01, claim-02, etc. Do not alter IDs supplied by any source. "
    "Emit each JSON key exactly once per object, including nested objects."
)

# Three characters so B3 batch IDs stay within the existing 128-character contract.
IMPACT_QUESTION_SUITE_MARKER = "-q1"
IMPACT_QUESTION_GUIDANCE_VERSION = "affected-impact-question-r1"
IMPACT_QUESTION_GUIDANCE = (
    "When impact is material to the decision, name the affected service, load, or operational "
    "function only if supported by supplied evidence, SOP findings, or allowed State. "
    "If unknown, ask which service, load, or operational function is affected. Put that check "
    "in the handoff if authorized review is independently required."
)


OPENAI_STRICT_OUTPUT_AND_SOP_PROMPT = "openai-defaults-r13"
B4_ATOMIC_CLAIMS_PROJECTION_VERSION = "b4-atomic-claims-r1"
B4_ATOMIC_CLAIMS_SUITE_SUFFIX = "-" + B4_ATOMIC_CLAIMS_PROJECTION_VERSION
ATOMIC_B1_B3_PROJECTION_VERSION = "atomic-b1-b3-claims-r1"
ATOMIC_B1_B3_SUITE_SUFFIX = "-" + ATOMIC_B1_B3_PROJECTION_VERSION
NESTED_CITATION_PROJECTION_VERSION = "nested-citations-r1"
NESTED_CITATION_SUITE_SUFFIX = "-" + NESTED_CITATION_PROJECTION_VERSION
B1_RAW_SOP_REFERENCE_SUITE_PREFIX = "dev30-openai-raw-sop-r2-"
B2_CANONICAL_EVIDENCE_SUITE_PREFIX = "dev30-openai-canonical-b2-r1-"
B1_B2_EVIDENCE_SUITE_PREFIX = "dev30-openai-evidence-b1-b2-r1-"
B2_CANONICAL_EVIDENCE_PROJECTION_VERSION = "b2-canonical-evidence-r1"
B1_RAW_SOP_REFERENCE_PROJECTION_VERSION = "raw-sop-reference-v2"
B1_RAW_SOP_REFERENCE_GUIDANCE = (
    " On raw evidence, each supplied source_findings[i].evaluation is the complete raw SOP reference "
    "object, not a string, a wrapper, the full SOP result, or a State SOP reference. Copy each "
    "entire evaluation object literally, including its schema_id, schema_version, evaluation_id, "
    "artifact_sha256, hash_algorithm, canonicalization_id, and projection_id. Do not assemble it "
    "from separately named observations or edit a value. For a supported SOP citation, use that "
    "same delivered raw reference with the corresponding step_ref. Do not fabricate any reference."
)


class ObservedCommonFactorsV8(CommonFactorsV2):
    transport: ObservedTransportDeclaration
    projection_version: Literal["shared-observed-projections-r1"]
    resources: ObservedCallResources
    acceptance: ObservedAcceptancePolicy
    verifier: ObservedVerifierProfile
    trace_limits: TraceLimits
    source_profile_sha256: Sha256Hex
    source_read_policy: Literal["dev30-owned-observation-only-r1"]

    @model_validator(mode="after")
    def _effective(self) -> Self:
        expected_provider = {
            "modal_chat": "modal",
            "openai_responses": "openai",
            "gemini_generate_content": "google-gemini",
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
            raise ValueError("verifier evidence policy differs from frozen transport")
        if isinstance(self.transport, ObservedGeminiTransport) and (
            self.verifier.expected_resolved_model_id != self.transport.expected_resolved_model_id
        ):
            raise ValueError("Gemini verifier resolution differs from the transport")
        if self.model.provider != expected_provider:
            raise ValueError("observed model provider differs from explicit transport")
        if (self.transport.limits.max_request_bytes < self.inference.limits.max_input_chars
                or self.transport.limits.max_response_bytes < self.inference.limits.max_output_chars):
            raise ValueError("observed HTTP byte bounds are smaller than common content bounds")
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
            raise ValueError("observed physical call bound differs from acceptance bound")
        if self.acceptance.assessor != observed_verifier_identity(self.verifier):
            raise ValueError("observed verifier identity differs from exact acceptance")
        if self.output != FactorReference.resolved("structured_output", "4.0.0"):
            raise ValueError("observed native configuration requires output4")
        if self.validator != FactorReference.resolved("observed-output-acceptance", observed_policy_version(self.acceptance)):
            raise ValueError("observed validator factor differs from effective policy3")
        tool_digest = sha256(rfc8785.dumps([tool.model_dump(mode="json") for tool in self.resources.tools])).hexdigest()
        if self.tool_registry != FactorReference.resolved("observed-read-only-tools", "sha256-" + tool_digest):
            raise ValueError("observed tool factor differs from complete frozen registry")
        if not self.resources.source_profile.sop:
            raise ValueError("observed native comparison requires SOP in every DT condition")
        return self


class ObservedSingleConfiguration(FullRecord):
    kind: Literal["single_agent"]
    reasoning_input: Literal["raw_evidence", "canonical_incident_state"]
    prompt: PromptReference
    instructions: NonBlankText
    initial_state_declarations: InitialStateDeclarations | None

    @model_validator(mode="after")
    def _representation(self) -> Self:
        if (self.reasoning_input == "raw_evidence") != (self.initial_state_declarations is None):
            raise ValueError("raw B1 has no State declarations; State B2 requires explicit declarations")
        return self


class ObservedRoleConfiguration(FullRecord):
    kind: Literal["roles"]
    roles: tuple[FrozenRole, ...]
    initial_state_declarations: InitialStateDeclarations
    orchestration: Annotated[FixedWorkflowPolicy | AdaptivePolicy, Field(discriminator="policy_id")]

    @model_validator(mode="after")
    def _roles(self) -> Self:
        if tuple(role.role_id for role in self.roles) != tuple(role.role_id for role in ROLE_SET):
            raise ValueError("observed role configuration requires the original five-role order")
        from incident_platform.persistence.observed_role_records import (
            is_installed_observed_role_profile,
        )

        if not is_installed_observed_role_profile(self.roles):
            raise ValueError("observed role resources differ from the installed observation-only profile")
        return self


class ObservedNativeConfig(FullRecord):
    schema_id: Literal["experiment_config"]
    schema_version: Literal["8.0.0"]
    config_id: StableId
    suite_id: StableId
    batch_id: StableId
    batch_kind: Literal["development_execution"]
    configuration: Literal["B1", "B2", "B3", "B4"]
    dt_condition: Literal["on", "off"]
    repetition_index: PositiveInt
    common_factors: ObservedCommonFactorsV8
    scenario: ScenarioFactorV2
    randomness: RandomnessFactor
    configuration_specific: Annotated[ObservedSingleConfiguration | ObservedRoleConfiguration, Field(discriminator="kind")]
    reference_b3: "ObservedNativeConfig | None"
    config_hash: Annotated[ObservedConfigHashV8 | DerivedIdentity, Field(discriminator="status")]
    shared_factors_fingerprint: Annotated[ObservedSharedHashV8 | DerivedIdentity, Field(discriminator="status")]

    @model_validator(mode="after")
    def _effective(self) -> Self:
        common, specific = self.common_factors, self.configuration_specific
        if common.inference.settings.seed is not None or common.inference.seed_policy != self.randomness.seed_policy:
            raise ValueError("observed requested seed belongs only to explicit randomness")
        if common.inference.settings.model_copy(update={"seed": self.randomness.requested_seed}) != common.resources.settings:
            raise ValueError("observed effective settings differ from explicit repetition seed")
        has_dt = bool(common.resources.source_profile.digital_twin)
        if has_dt != (self.dt_condition == "on") or common.digital_twin.status != ("resolved" if has_dt else "not_applicable"):
            raise ValueError("observed DT factor and frozen selectors differ from condition")
        if isinstance(specific, ObservedSingleConfiguration):
            if self.configuration != ("B1" if specific.reasoning_input == "raw_evidence" else "B2"):
                raise ValueError("observed single-agent baseline differs from representation")
        else:
            expected = "B3" if isinstance(specific.orchestration, FixedWorkflowPolicy) else "B4"
            if self.configuration != expected:
                raise ValueError("observed role baseline differs from actual orchestration")
            allowed = tuple(tool.declaration for tool in common.resources.tools)
            if any(tool not in allowed for role in specific.roles for tool in role.allowed_tools):
                raise ValueError("observed role tools exceed frozen physical catalog")
            if isinstance(specific.orchestration, AdaptivePolicy) and any(
                getattr(specific.orchestration, field) != getattr(common.acceptance.policy, field)
                for field in ("max_retrievals", "max_replans", "max_agent_calls")
            ):
                raise ValueError("observed B4 routing bounds differ from common acceptance resources")
        if (self.configuration == "B4") != (self.reference_b3 is not None):
            raise ValueError("exactly B4 requires an original B3 reference")
        if self.reference_b3 is not None:
            original = self.reference_b3
            if original.configuration != "B3" or original.reference_b3 is not None:
                raise ValueError("observed B4 reference is not original B3")
            for field in ("suite_id", "batch_id", "dt_condition", "repetition_index", "common_factors", "scenario", "randomness"):
                if getattr(self, field) != getattr(original, field):
                    raise ValueError("observed B4 reference differs from same-condition B3 factors")
            if not isinstance(specific, ObservedRoleConfiguration) or not isinstance(original.configuration_specific, ObservedRoleConfiguration):
                raise ValueError("observed B3/B4 requires actual role resources")
            first = original.configuration_specific
            if specific.roles != first.roles or specific.initial_state_declarations != first.initial_state_declarations:
                raise ValueError("observed B3/B4 role resources differ")
            if any(getattr(specific.orchestration, key) != getattr(first.orchestration, key)
                   for key in RoleExecutionPolicy.model_fields):
                raise ValueError("observed B3/B4 role bounds differ")
            require_frozen_config(original)
        if isinstance(self.config_hash, ObservedConfigHashV8) and self.config_hash != config_hash(self):
            raise ValueError("observed config hash differs from frozen effective values")
        if isinstance(self.shared_factors_fingerprint, ObservedSharedHashV8) and self.shared_factors_fingerprint != shared_hash(self):
            raise ValueError("observed shared fingerprint differs from effective values")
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
            return 2 if self.configuration in ("B1", "B2") else 3
        return self.common_factors.resources.tool_limits.max_attempts


class _ProjectionDigests:
    def __init__(self) -> None:
        self.digests: dict[str, str] = {}
        self.key_bytes = 0

    def digest(self, projection: dict[str, object]) -> str:
        # Model dumps produce string-keyed JSON trees. The stdlib encoding keeps
        # exact strings (including surrogate distinctions) and numeric types;
        # it is only an equality key, never the bytes used for a fingerprint.
        key = json.dumps(projection, ensure_ascii=False, separators=(",", ":"))
        prior = self.digests.get(key)
        if prior is not None:
            return prior
        digest = sha256(rfc8785.dumps(projection)).hexdigest()
        key_bytes = getsizeof(key)
        if len(self.digests) < 1024 and self.key_bytes + key_bytes <= 16 * 1024 * 1024:
            self.digests[key] = digest
            self.key_bytes += key_bytes
        return digest


_projection_digests: ContextVar[_ProjectionDigests | None] = ContextVar(
    "observed_projection_digests", default=None,
)


@contextmanager
def memoize_observed_projection_digests() -> Iterator[None]:
    """Bound reuse to one publication; never cache an archive/owner check."""
    memo = _ProjectionDigests()
    token = _projection_digests.set(memo)
    try:
        yield
    finally:
        memo.digests.clear()
        _projection_digests.reset(token)


def _projection_digest(projection: dict[str, object]) -> str:
    memo = _projection_digests.get()
    return memo.digest(projection) if memo is not None else sha256(rfc8785.dumps(projection)).hexdigest()


def role_source_usage_guidance(config: ObservedNativeConfig, role_id: str | None) -> str | None:
    """Additional owned input for the two source-capable roles in this version."""
    if not config.uses_paired_source_budget or role_id not in ("sop_context_retrieval", "planning"):
        return None
    guidance = (
        "A real source.sop.evaluate observation is mandatory on the final State basis. "
        "If relevant DT is available, retrieve it before evaluating SOP so SOP can use it. "
        "Reserve a call to evaluate SOP again if a legitimate State advance invalidates the earlier basis. "
        "Never invent observations or State IDs."
    )
    if role_id == "sop_context_retrieval":
        guidance += (
            "Source reads alone do not require State mutations. Return proposals=[] unless an independently "
            "grounded State change is necessary; preserve existing conflicts and unknowns."
        )
    else:
        guidance += "Do not provide the final planning JSON until current-basis SOP is available."
    return guidance


def config_hash(config: ObservedNativeConfig) -> ObservedConfigHashV8:
    document = config.model_dump(mode="json")
    projection = {key: document[key] for key in (
        "common_factors", "scenario", "randomness", "configuration", "configuration_specific",
        "dt_condition", "reference_b3",
    )}
    return ObservedConfigHashV8(status="computed", value=_projection_digest(projection),
                               hash_algorithm="sha-256", canonicalization_id="plan04-jcs-rfc8785-v1",
                               projection_id="experiment-config-observed-r1")


def shared_hash(config: ObservedNativeConfig) -> ObservedSharedHashV8:
    return ObservedSharedHashV8(status="computed", value=_projection_digest({
        "common_factors": config.common_factors.model_dump(mode="json"),
        "scenario": config.scenario.model_dump(mode="json"), "dt_condition": config.dt_condition,
    }), hash_algorithm="sha-256", canonicalization_id="plan04-jcs-rfc8785-v1",
        projection_id="shared-factors-observed-r1")


def require_frozen_config(config: ObservedNativeConfig) -> None:
    if not isinstance(config.config_hash, ObservedConfigHashV8) or config.config_hash != config_hash(config):
        raise ValueError("observed configuration is not independently frozen")
    if not isinstance(config.shared_factors_fingerprint, ObservedSharedHashV8) or config.shared_factors_fingerprint != shared_hash(config):
        raise ValueError("observed common factors are not independently frozen")


def freeze_observed_config(document: Mapping[str, object]) -> ObservedNativeConfig:
    candidate = dict(document)
    candidate.update(schema_id="experiment_config", schema_version="8.0.0",
                     config_hash=DerivedIdentity.unavailable("not-yet-frozen"),
                     shared_factors_fingerprint=DerivedIdentity.unavailable("not-yet-frozen"))
    checked = ObservedNativeConfig.model_validate(candidate)
    return ObservedNativeConfig.model_validate(checked.model_copy(update={
        "config_hash": config_hash(checked), "shared_factors_fingerprint": shared_hash(checked),
    }))


def parse_observed_config(value: object) -> ObservedNativeConfig:
    document = source_snapshot(value)
    if not isinstance(document, Mapping):
        raise TypeError("observed configuration must be an object")
    check_envelope(document, "experiment_config", frozenset({"8.0.0"}))
    config = ObservedNativeConfig.model_validate(document)
    require_frozen_config(config)
    return config


def load_observed_config(raw: str | bytes) -> ObservedNativeConfig:
    return parse_observed_config(strict_json_loads(raw))


class ObservedNativePlan(FullRecord):
    schema_id: Literal["observed_native_plan"]
    schema_version: Literal["1.0.0"]
    configs: Annotated[tuple[ObservedNativeConfig, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def _matrix(self) -> Self:
        first = self.configs[0]
        ids, cells = set(), set()
        groups: dict[tuple[str, int], list[ObservedNativeConfig]] = {}
        for config in self.configs:
            require_frozen_config(config)
            if (config.suite_id, config.batch_id, config.dt_condition) != (first.suite_id, first.batch_id, first.dt_condition):
                raise ValueError("one immutable observed batch has exactly one DT condition")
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
            if "B4" in selected and ("B3" not in selected or selected["B4"].reference_b3 != selected["B3"]):
                raise ValueError("observed B4 must reference the exact B3 in the same plan")
            if "B1" in selected and "B2" in selected:
                a, b = selected["B1"].configuration_specific, selected["B2"].configuration_specific
                if not isinstance(a, ObservedSingleConfiguration) or not isinstance(b, ObservedSingleConfiguration) or (a.prompt, a.instructions) != (b.prompt, b.instructions):
                    raise ValueError("observed B1/B2 differ beyond input representation")
        return self


class _ObservedRunCapture(FullRecord):
    run_id: StableId
    config_id: StableId
    config_hash: ObservedConfigHashV8
    shared_factors_fingerprint: ObservedSharedHashV8
    suite_id: StableId
    batch_id: StableId
    configuration: Literal["B1", "B2", "B3", "B4"]
    dt_condition: Literal["on", "off"]
    scenario_id: StableId
    scenario_version: StableId
    scenario_instance_id: StableId
    evidence_variant: EvidenceVariant
    repetition_index: PositiveInt
    trace_id: StableId
    ingestion_trace_id: StableId
    incident_id: StableId
    role_execution_id: StableId | None
    terminal_command_id: StableId | None
    reference_b3_run_id: StableId | None
    retry_of_run_id: StableId | None
    seed: NonNegativeInt | None
    seed_support: SeedSupport
    started_at: UtcTimestamp
    finished_at: UtcTimestamp
    duration_ms: NonNegativeInt
    execution_status: Literal["completed", "failed", "timeout", "cancelled", "unresolved"]
    failure_class: FailureClass | None
    failure_details: dict[str, JsonValue] | None
    terminal_outcome: Literal["accepted_recommendation", "information_required", "human_handoff", "policy_handoff"] | None
    state_commit_status: Literal["not_applicable", "not_started", "confirmed_durable", "unresolved"]
    final_basis: CommonBasis | None
    acceptance_basis: CommonBasis | None
    usage: RunUsage

    @model_validator(mode="after")
    def _outcome(self) -> Self:
        completed = self.execution_status == "completed"
        if self.finished_at < self.started_at:
            raise ValueError("observed attempt finished before its original start")
        if self.retry_of_run_id == self.run_id or self.trace_id == self.ingestion_trace_id:
            raise ValueError("observed attempt requires distinct retry and trace identities")
        if completed != (self.terminal_outcome is not None):
            raise ValueError("observed terminal outcome requires completed original execution")
        if completed and (self.failure_class is not None or self.failure_details is not None):
            raise ValueError("completed observed attempt cannot contain failure metadata")
        if not completed and (self.failure_class is None or self.failure_details is None):
            raise ValueError("failed/unresolved observed attempt requires original failure metadata")
        if self.execution_status != "unresolved" and self.failure_class is not None and {
            "timeout": "timeout", "cancelled": "cancelled",
        }.get(self.failure_class, "failed") != self.execution_status:
            raise ValueError("observed failure class differs from actual execution status")
        if self.seed is not None and self.seed_support != "supported":
            raise ValueError("observed effective seed cannot be fabricated")
        raw = self.configuration == "B1"
        if raw and (self.role_execution_id is not None or self.terminal_command_id is not None):
            raise ValueError("raw B1 cannot acquire a State/terminal execution identity")
        if raw != (self.state_commit_status == "not_applicable"):
            raise ValueError("only raw B1 has no State commit boundary")
        if self.final_basis is not None:
            basis = self.final_basis
            identity = ((basis.run_id, basis.incident_id) if isinstance(basis, BoundRawBasis)
                        else (basis.state.run_id, basis.state.incident_id))
            if isinstance(basis, BoundRawBasis) != raw or identity != (self.run_id, self.incident_id):
                raise ValueError("observed final basis differs from run representation")
        if completed and (self.final_basis is None or (not raw and self.state_commit_status != "confirmed_durable")):
            raise ValueError("observed completion needs actual original durable State/raw basis")
        if (self.acceptance_basis is not None and self.final_basis is not None
                and self.acceptance_basis != self.final_basis and self.terminal_outcome != "policy_handoff"):
            raise ValueError("observed acceptance basis differs from original final active basis")
        if self.acceptance_basis is not None:
            basis = self.acceptance_basis
            identity = ((basis.run_id, basis.incident_id) if isinstance(basis, BoundRawBasis)
                        else (basis.state.run_id, basis.state.incident_id))
            if isinstance(basis, BoundRawBasis) != raw or identity != (self.run_id, self.incident_id):
                raise ValueError("observed acceptance basis differs from original attempt")
        if self.state_commit_status == "unresolved" and self.final_basis is not None:
            raise ValueError("unresolved State cannot claim a confirmed final basis")
        return self


class ObservedNativeRun(_ObservedRunCapture):
    schema_id: Literal["run_record"]
    schema_version: Literal["8.0.0"]

    @model_validator(mode="after")
    def _original_b3(self) -> Self:
        if self.configuration != "B4" and self.reference_b3_run_id is not None:
            raise ValueError("only B4 may bind an original B3 attempt")
        if self.configuration == "B4" and self.reference_b3_run_id is None:
            raise ValueError("B4 must retain its original same-condition B3 attempt")
        return self


class ObservedB4DiagnosticRun(_ObservedRunCapture):
    """Separate benchmark-only capture; never an official native export record."""

    schema_id: Literal["observed_b4_diagnostic_run"]
    schema_version: Literal["1.0.0"]

    @model_validator(mode="after")
    def _independent(self) -> Self:
        if self.configuration != "B4" or self.reference_b3_run_id is not None:
            raise ValueError("independent B4 diagnostic cannot bind a B3 run")
        return self


def parse_observed_run(value: object) -> ObservedNativeRun:
    document = source_snapshot(value)
    if not isinstance(document, Mapping):
        raise TypeError("observed run must be an object")
    check_envelope(document, "run_record", frozenset({"8.0.0"}))
    return ObservedNativeRun.model_validate(document)
