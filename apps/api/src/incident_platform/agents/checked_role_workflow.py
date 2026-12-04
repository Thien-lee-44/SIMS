"""Construct the existing B3 callable from checked run resources.

This proves configuration/runtime installation parity, not scenario ingestion
lineage or a benchmark attempt. Those require the subsequent scenario-run adapter.
"""

from collections.abc import Callable

from incident_platform.agents.role_settings import read_role_resources
from incident_platform.agents.state_session import RoleStateSession
from incident_platform.agents.workflow import (
    FixedWorkflow,
    FixedWorkflowPolicy,
    RoleExecutor,
    WorkflowInference,
    WorkflowRecorder,
    WorkflowTools,
)
from incident_platform.contracts.baselines import B3
from incident_platform.experiments.inputs.input_hashes import check_and_encode_hash_input
from incident_platform.experiments.inputs.role_hashes import _reject, check_five_role_hashes
from incident_platform.experiments.inputs.role_settings import (
    FiveRoleRunSettings,
    RoleConfigurationSpecific,
)
from incident_platform.experiments.storage.run_records import FACTOR_NOT_USED
from incident_platform.inference.model import GenerationSettings
from incident_platform.inference.port import InferencePort
from incident_platform.output.full_validator import FullOutputContext
from incident_platform.output.policy import AssessorIdentity, ExecutionCounts
from incident_platform.scenario.model import ScenarioDefinition
from incident_platform.state.model import IncidentState
from incident_platform.tracing.model import FiveRoleTrace
from incident_platform.tracing.session import TraceSession


def verification_role_identity(config: FiveRoleRunSettings) -> AssessorIdentity:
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


def build_checked_role_workflow(
    config: FiveRoleRunSettings, scenario: ScenarioDefinition, *, replay_origin: object,
    state_session: RoleStateSession, port: InferencePort, trace: TraceSession,
    tools: WorkflowTools,
    output_context: Callable[[IncidentState, ExecutionCounts], FullOutputContext],
    new_call_id: Callable[[], str], recorder: WorkflowRecorder,
) -> FixedWorkflow:
    """Fail before role/provider dispatch on drift; recheck dynamic context at each use.

    The application supplies the checked session and source services.
    """
    checked = check_five_role_hashes(config, scenario, replay_origin=replay_origin)
    specific = checked.configuration_specific
    if checked.configuration != B3 or not isinstance(specific, RoleConfigurationSpecific):
        raise _reject("configuration")
    if not isinstance(specific.orchestration, FixedWorkflowPolicy):
        raise _reject("orchestration")
    template = trace.read_trace()
    if (
        not isinstance(template, FiveRoleTrace)
        or template.config.config_id != checked.config_id
        or template.config.config_hash != checked.config_hash
        or template.events or template.trace_status != "open"
    ):
        raise _reject("trace")
    common = checked.common_factors
    source_factory = state_session.source_factory
    source_services = (
        state_session.source_reader, state_session.evaluation_reader, state_session.context_service,
        source_factory.source_reader, source_factory.evaluation_reader, source_factory.context_service,
    )

    def check_installation(*, inspect_trace: bool = True) -> None:
        if port.provider != common.model.provider or port.limits != common.inference.limits:
            raise _reject("inference")
        current_source_services = (
            state_session.source_reader, state_session.evaluation_reader, state_session.context_service,
            source_factory.source_reader, source_factory.evaluation_reader, source_factory.context_service,
        )
        if state_session.source_factory is not source_factory or any(
            actual is not installed for actual, installed in zip(current_source_services, source_services, strict=True)
        ):
            raise _reject("source_services")
        # Publication checks also run under TraceSession's append lock, after
        # injected timing/ID callbacks. Never reenter that session from its guard.
        current_trace = trace.read_trace() if inspect_trace else template
        if current_trace.config != template.config or current_trace.limits != template.limits:
            raise _reject("trace")
        if specific.resources != read_role_resources(tools, state_session, current_trace.limits):
            raise _reject("resources")

    check_installation()
    if check_and_encode_hash_input({"assessor": common.acceptance.assessor.model_dump(mode="json")}) != check_and_encode_hash_input(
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
            supplied.sop_evaluations and common.sop.status == FACTOR_NOT_USED
        ) or (supplied.dt_contexts and common.digital_twin.status == FACTOR_NOT_USED):
            raise _reject("source_factors")
        return supplied

    settings = GenerationSettings.model_validate({
        **common.inference.settings.model_dump(), "seed": checked.randomness.requested_seed,
    })
    executor = RoleExecutor(
        state_session, inference=WorkflowInference(
            model=common.model, settings=settings, timeout_ms=common.inference.timeout_ms,
        ), policy=specific.orchestration, port=port, trace=trace, tools=tools,
        output_context=context, new_call_id=new_call_id,
        assessor_timeout_ms=common.acceptance.assessor_timeout_ms,
        before_inference=check_installation,
        before_publication=lambda: check_installation(inspect_trace=False),
        keep_settings=True,
    )
    # Existing workflow context validation checks State binding as well as counts.
    executor.build_output_context()
    return FixedWorkflow(
        executor, policy=specific.orchestration, recorder=recorder,
        check_result=lambda: check_installation(inspect_trace=False),
    )
