"""Construct the existing B3 callable from checked frozen resources.

This proves configuration/runtime installation parity, not scenario ingestion
lineage or a benchmark attempt. Those require the subsequent scenario-run adapter.
"""

from collections.abc import Callable
from typing import Literal

from incident_platform.agents.state_session import RoleStateSession
from incident_platform.agents.workflow import (
    FixedWorkflow,
    FixedWorkflowPolicy,
    FixedWorkflowResult,
    WorkflowInference,
    WorkflowRecorder,
    WorkflowTools,
)
from incident_platform.experiments.fixed_role_config import (
    ExperimentConfigV4,
    RoleConfigurationSpecific,
)
from incident_platform.experiments.fixed_role_identities import _reject, verify_identities_v4
from incident_platform.experiments.identities import _canonical
from incident_platform.experiments.role_configuration import freeze_role_resources
from incident_platform.inference.model import GenerationSettings
from incident_platform.inference.port import InferencePort
from incident_platform.output.full_validator import ExecutionCounts, FullOutputContext
from incident_platform.output.policy import AssessorIdentity
from incident_platform.scenario.model import ScenarioDefinition
from incident_platform.state.model import IncidentState
from incident_platform.tracing.model import TraceRecordV4
from incident_platform.tracing.session import TraceSession


class _FrozenFixedWorkflow(FixedWorkflow):
    """Seal only the installation; progress and accepted State remain run-owned.

    This prevents supported application attribute replacement, not deliberate
    modification of private storage, class methods or dependency implementation.
    The ordinary FixedWorkflow remains mutable for existing applications.
    """

    _installation_fields = frozenset({
        "state_session", "inference", "policy", "port", "trace", "tools",
        "output_context", "new_call_id", "recorder", "before_inference",
        "assessor_timeout_ms", "max_agent_calls", "before_publication",
    })
    _installation_sealed = False

    def __setattr__(self, name: str, value: object) -> None:
        if self._installation_sealed and name in self._installation_fields:
            raise AttributeError("frozen workflow installation cannot be replaced")
        super().__setattr__(name, value)

    def __delattr__(self, name: str) -> None:
        if self._installation_sealed and name in self._installation_fields:
            raise AttributeError("frozen workflow installation cannot be removed")
        super().__delattr__(name)

    def _snapshot(self, status: Literal["completed", "failed", "cancelled"]) -> FixedWorkflowResult:
        if status == "completed":
            try:
                assert self.before_publication is not None
                self.before_publication()
            except Exception:  # noqa: BLE001 - drift cannot publish accepted workflow semantics
                status = "failed"
                self._acceptance = None
                self._progress[-1].status = "error"
                self._progress[-1].error_code = "ACCEPTANCE_DEPENDENCY_FAILURE"
        return super()._snapshot(status)


def verification_role_identity(config: ExperimentConfigV4) -> AssessorIdentity:
    specific = config.configuration_specific
    if not isinstance(specific, RoleConfigurationSpecific):
        raise _reject("configuration_specific")
    role = specific.resources.roles[-1]
    return AssessorIdentity(
        kind="verification_role", implementation_id="fixed-role-verification",
        implementation_version=role.version,
        settings={
            "role": role.model_dump(mode="json"),
            "model": config.common_factors.model.model_dump(mode="json"),
            "settings": config.common_factors.inference.settings.model_dump(mode="json"),
            "timeout_ms": config.common_factors.inference.timeout_ms,
        },
    )


def build_frozen_fixed_workflow(
    config: ExperimentConfigV4, scenario: ScenarioDefinition, *, replay_origin: object,
    state_session: RoleStateSession, port: InferencePort, trace: TraceSession,
    tools: WorkflowTools,
    output_context: Callable[[IncidentState, ExecutionCounts], FullOutputContext],
    new_call_id: Callable[[], str], recorder: WorkflowRecorder,
) -> FixedWorkflow:
    """Fail before role/provider dispatch on drift; recheck dynamic context at each use.

    The accepted session remains application-owned. This constructor does not
    certify it came from the supplied planned scenario, create RunRecord, grant
    source permissions, or produce a controlled-comparison result.
    """
    checked = verify_identities_v4(config, scenario, replay_origin=replay_origin)
    specific = checked.configuration_specific
    if checked.configuration != "B3" or not isinstance(specific, RoleConfigurationSpecific):
        raise _reject("configuration")
    if not isinstance(specific.orchestration, FixedWorkflowPolicy):
        raise _reject("orchestration")
    template = trace.snapshot()
    if (
        not isinstance(template, TraceRecordV4)
        or template.config.config_id != checked.config_id
        or template.config.config_hash != checked.config_hash
        or template.events or template.capture_status != "open"
    ):
        raise _reject("trace")
    common = checked.common_factors
    source_factory = state_session.source_factory
    owners = (
        state_session.source_reader, state_session.evaluation_owner, state_session.context_service,
        source_factory.source_reader, source_factory.evaluation_owner, source_factory.context_service,
    )

    def check_installation(*, inspect_trace: bool = True) -> None:
        if port.provider != common.model.provider or port.limits != common.inference.limits:
            raise _reject("inference")
        current_owners = (
            state_session.source_reader, state_session.evaluation_owner, state_session.context_service,
            source_factory.source_reader, source_factory.evaluation_owner, source_factory.context_service,
        )
        if state_session.source_factory is not source_factory or any(
            actual is not installed for actual, installed in zip(current_owners, owners, strict=True)
        ):
            raise _reject("source_owners")
        # Publication checks also run under TraceSession's append lock, after
        # injected timing/ID callbacks. Never reenter that session from its guard.
        current_trace = trace.snapshot() if inspect_trace else template
        if current_trace.config != template.config or current_trace.limits != template.limits:
            raise _reject("trace")
        if specific.resources != freeze_role_resources(tools, state_session, current_trace.limits):
            raise _reject("resources")

    check_installation()
    if _canonical({"assessor": common.acceptance.assessor.model_dump(mode="json")}) != _canonical(
        {"assessor": verification_role_identity(checked).model_dump(mode="json")}
    ):
        raise _reject("acceptance.assessor")

    def context(state: IncidentState, counts: ExecutionCounts) -> FullOutputContext:
        supplied = FullOutputContext.model_validate(output_context(state, counts))
        check_installation()
        if (
            supplied.policy != common.acceptance.policy
            or supplied.handoff_decision_requested != common.acceptance.handoff_decision_requested
            or supplied.counts != counts
        ):
            raise _reject("acceptance.context")
        if (
            supplied.sop_evaluations and common.sop.status == "not_applicable"
        ) or (supplied.dt_contexts and common.digital_twin.status == "not_applicable"):
            raise _reject("source_factors")
        return supplied

    settings = GenerationSettings.model_validate({
        **common.inference.settings.model_dump(), "seed": checked.randomness.requested_seed,
    })
    workflow = _FrozenFixedWorkflow(
        state_session, inference=WorkflowInference(
            model=common.model, settings=settings, timeout_ms=common.inference.timeout_ms,
        ), policy=specific.orchestration, port=port, trace=trace, tools=tools,
        output_context=context, new_call_id=new_call_id, recorder=recorder,
        assessor_timeout_ms=common.acceptance.assessor_timeout_ms,
        before_inference=check_installation,
        before_publication=lambda: check_installation(inspect_trace=False),
    )
    # Existing workflow context validation checks State binding as well as counts.
    workflow._output_context()
    workflow._installation_sealed = True
    return workflow
