"""Draft, exact-version native B4 configuration and result records.

Version 7 is intentionally separate from the released B1/B2/B3 v6 readers.
The frozen B3 template supplies common physical factors, not the run label.
See docs/plans/b4-native-benchmark-adoption-proposal.md.
"""

from collections.abc import Mapping
from hashlib import sha256
from typing import Literal, Self

import rfc8785
from pydantic import JsonValue, model_validator

from incident_platform.contracts.envelope import check_envelope
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.source_snapshot import source_snapshot
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.experiments.adaptive_parity import check_b3_b4_role_parity
from incident_platform.experiments.b4_config_hash import B4ConfigHashV7
from incident_platform.experiments.benchmark_config import (
    ExperimentConfigV6,
    FixedRoleConfigurationV6,
)
from incident_platform.experiments.benchmark_config_hash import ConfigHashV6, SharedHashV6
from incident_platform.experiments.benchmark_config_identity import config_hash_v6, shared_hash_v6
from incident_platform.experiments.records import RunUsage
from incident_platform.output.full_model import FullRecord
from incident_platform.persistence.adaptive_workflow import OwnedAdaptiveWorkflowProfile
from incident_platform.state.binding import StateBinding, StateHashRef
from incident_platform.state.policy_terminal import PolicyTerminalBinding
from incident_platform.state.terminal import TerminalBinding


def _hash_config(
    config_id: str, template: ExperimentConfigV6, profile: OwnedAdaptiveWorkflowProfile
) -> B4ConfigHashV7:
    effective: dict[str, JsonValue] = {
        "schema_id": "experiment_config",
        "schema_version": "7.0.0",
        "configuration": "B4",
        "config_id": config_id,
        "reference_b3": template.model_dump(mode="json"),
        "workflow_profile": profile.model_dump(mode="json"),
    }
    return B4ConfigHashV7(
        status="computed",
        value=sha256(rfc8785.dumps(effective)).hexdigest(),
        hash_algorithm="sha-256",
        canonicalization_id="plan04-jcs-rfc8785-v1",
        projection_id="b4-native-effective-r1",
    )


class B4NativeConfigV7(FullRecord):
    """No B3-as-B4 reinterpretation: a separate frozen orchestration config."""

    schema_id: Literal["experiment_config"]
    schema_version: Literal["7.0.0"]
    configuration: Literal["B4"]
    config_id: StableId
    reference_b3: ExperimentConfigV6
    workflow_profile: OwnedAdaptiveWorkflowProfile
    config_hash: B4ConfigHashV7
    shared_factors_fingerprint: SharedHashV6

    @model_validator(mode="after")
    def _check(self) -> Self:
        b3 = self.reference_b3
        if b3.configuration != "B3" or not isinstance(
            b3.configuration_specific, FixedRoleConfigurationV6
        ):
            raise ValueError("B4 must reference an actual frozen B3 resource configuration")
        parity = check_b3_b4_role_parity(
            b3.configuration_specific.profile, self.workflow_profile.adaptive
        )
        if parity.status != "shared_resources_equal":
            raise ValueError("B4 physical role resources differ from its B3 reference")
        if (
            not isinstance(b3.config_hash, ConfigHashV6)
            or b3.config_hash != config_hash_v6(b3)
            or not isinstance(b3.shared_factors_fingerprint, SharedHashV6)
            or b3.shared_factors_fingerprint != shared_hash_v6(b3)
        ):
            raise ValueError("B4 original B3 reference has unfrozen effective identities")
        if self.shared_factors_fingerprint != b3.shared_factors_fingerprint:
            raise ValueError("B4 shared-factors fingerprint differs from original B3")
        if self.config_hash != _hash_config(self.config_id, b3, self.workflow_profile):
            raise ValueError("B4 config hash differs from frozen effective values")
        return self


def freeze_b4_native_config(
    *, config_id: str, reference_b3: ExperimentConfigV6,
    workflow_profile: OwnedAdaptiveWorkflowProfile,
) -> B4NativeConfigV7:
    template = ExperimentConfigV6.model_validate(reference_b3)
    profile = OwnedAdaptiveWorkflowProfile.model_validate(workflow_profile)
    if (
        not isinstance(template.config_hash, ConfigHashV6)
        or template.config_hash != config_hash_v6(template)
        or not isinstance(template.shared_factors_fingerprint, SharedHashV6)
        or template.shared_factors_fingerprint != shared_hash_v6(template)
    ):
        raise ValueError("B4 requires a computed and frozen original B3 config")
    return B4NativeConfigV7(
        schema_id="experiment_config",
        schema_version="7.0.0",
        configuration="B4",
        config_id=config_id,
        reference_b3=template,
        workflow_profile=profile,
        config_hash=_hash_config(config_id, template, profile),
        shared_factors_fingerprint=template.shared_factors_fingerprint,
    )


class B4NativeRunV7(FullRecord):
    """One B4 owned attempt, including nonterminal, failure or cancellation."""

    schema_id: Literal["run_record"]
    schema_version: Literal["7.0.0"]
    configuration: Literal["B4"]
    config_id: StableId
    config_hash: B4ConfigHashV7
    run_id: StableId
    trace_id: StableId
    incident_id: StableId
    workflow_id: StableId | None
    retry_of_run_id: StableId | None
    workflow_disposition: Literal[
        "ready", "nonterminal", "failed", "cancelled", "unresolved",
        "assessed_terminal", "policy_terminal", "ingestion_failed", "ingestion_unresolved",
    ]
    original_basis: StateBinding | None
    final_active_basis: StateBinding | None
    terminal_state: TerminalBinding | PolicyTerminalBinding | None
    usage: RunUsage
    routing_retrieval_admissions: int
    routing_replan_admissions: int
    action_event_count: int | None
    original_journal_hash: StateHashRef | None
    ingestion_failure_code: Literal[
        "scenario-run-failed", "ingestion-rejected-events", "commit-outcome-unknown"
    ] | None = None

    @model_validator(mode="after")
    def _valid(self) -> Self:
        if self.retry_of_run_id == self.run_id:
            raise ValueError("B4 retry cannot refer to itself")
        if self.workflow_disposition in ("ingestion_failed", "ingestion_unresolved"):
            expected_code = (
                "commit-outcome-unknown"
                if self.workflow_disposition == "ingestion_unresolved" else None
            )
            if self.ingestion_failure_code is None or (
                expected_code is not None and self.ingestion_failure_code != expected_code
            ) or (
                expected_code is None and self.ingestion_failure_code == "commit-outcome-unknown"
            ):
                raise ValueError("original B4 ingestion failure requires a safe category")
            if any(value is not None for value in (
                self.workflow_id, self.original_basis, self.final_active_basis,
                self.original_journal_hash, self.terminal_state,
            )):
                raise ValueError("failed pre-workflow ingestion cannot invent owner State")
            if (
                self.action_event_count != (
                    None if self.workflow_disposition == "ingestion_unresolved" else 0
                )
                or self.routing_retrieval_admissions
                or self.routing_replan_admissions
            ):
                raise ValueError("unsettled ingestion cannot invent B4 routing")
            if self.workflow_disposition == "ingestion_unresolved":
                usage = self.usage
                if (
                    any(measured.value is not None for measured in (
                        usage.agent_calls, usage.llm_calls, usage.tool_calls,
                        usage.retrieval_calls, usage.input_tokens,
                        usage.output_tokens, usage.provider_latency_ms,
                    ))
                    or usage.provider_cost.amount is not None
                ):
                    raise ValueError(
                        "commit-uncertain B4 ingestion cannot report measured usage"
                    )
            return self
        if self.ingestion_failure_code is not None:
            raise ValueError("owned B4 execution cannot carry a pre-workflow failure")
        if (
            self.original_basis is None or self.final_active_basis is None
            or self.workflow_id is None or self.original_journal_hash is None
        ):
            raise ValueError("original B4 workflow identity and State are required")
        scope = self.original_basis.run_id, self.original_basis.incident_id
        if scope != (self.run_id, self.incident_id):
            raise ValueError("B4 original State belongs to another attempt")
        if (self.final_active_basis.run_id, self.final_active_basis.incident_id) != scope:
            raise ValueError("B4 final active basis belongs to another attempt")
        terminal = self.workflow_disposition in ("assessed_terminal", "policy_terminal")
        if terminal != (self.terminal_state is not None):
            raise ValueError("only a committed B4 terminal outcome has terminal State")
        if self.terminal_state is not None:
            expected = "2.0.0" if self.workflow_disposition == "assessed_terminal" else "3.0.0"
            if (
                self.terminal_state.schema_version != expected
                or self.terminal_state.state_version != self.final_active_basis.state_version + 1
                or (self.terminal_state.run_id, self.terminal_state.incident_id) != scope
            ):
                raise ValueError("B4 terminal State differs from its original owner")
        if self.workflow_disposition == "unresolved" and self.action_event_count is not None:
            raise ValueError("unresolved B4 action count cannot be fabricated")
        if self.workflow_disposition != "unresolved" and self.action_event_count is None:
            raise ValueError("observed B4 action inventory cannot be omitted")
        if (min(self.routing_retrieval_admissions, self.routing_replan_admissions) < 0
            or self.action_event_count is not None and self.action_event_count < 0):
            raise ValueError("B4 observed counters must be nonnegative")
        return self


def parse_b4_native_config_json(data: str | bytes) -> B4NativeConfigV7:
    doc = strict_json_loads(data)
    if not isinstance(doc, Mapping):
        raise TypeError("B4 configuration must contain a JSON object")
    check_envelope(doc, "experiment_config", frozenset({"7.0.0"}))
    return B4NativeConfigV7.model_validate(source_snapshot(doc))


def parse_b4_native_run_json(data: str | bytes) -> B4NativeRunV7:
    doc = strict_json_loads(data)
    if not isinstance(doc, Mapping):
        raise TypeError("B4 run record must contain a JSON object")
    check_envelope(doc, "run_record", frozenset({"7.0.0"}))
    return B4NativeRunV7.model_validate(source_snapshot(doc))
