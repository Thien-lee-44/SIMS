"""Read call and tool records from a saved fixed-role run."""



from pydantic import JsonValue

from incident_platform.agents.role_ids import ROLE_VERIFICATION
from incident_platform.experiments.runs.call_history import ModelCallRecord
from incident_platform.experiments.runs.verified_tool_run import (
    MODEL_TEST_RUN_DETAILS,
    BenchmarkExecutionRecord,
    RequestPayloadScope,
)
from incident_platform.experiments.storage.run_records import FIXED_ROLES_WITH_SOURCES
from incident_platform.experiments.storage.tool_run_records import ObservedToolExecution
from incident_platform.persistence.roles.five_role_records import (
    FiveRoleCallReserved,
)
from incident_platform.persistence.roles.role_tool_history import ToolEpisodeHistory
from incident_platform.persistence.roles.role_tool_records import (
    SourceToolObserved,
    ToolCallObserved,
)
from incident_platform.persistence.roles.shared_verifier_run_records import (
    NeutralAcceptanceObserved,
    NeutralRoleEvent,
    NeutralRoleExecution,
)
from incident_platform.tracing.inference import InferenceTraceScope
from incident_platform.tracing.model import (
    INCIDENT_STATE_TRACE_BASIS,
    AgentActor,
    AvailableInput,
    FinishedEvent,
    InputRef,
    StateBasis,
    ToolResult,
)


def role_execution_record(history: ToolEpisodeHistory, scenario: dict[str, JsonValue]) -> BenchmarkExecutionRecord:
    if not isinstance(history.execution, NeutralRoleExecution):
        raise TypeError("Use the history store for the shared verifier role.")
    calls = []
    tools = []
    scopes = []
    verifier = None
    for event in history.events:
        observed = event.observation
        if isinstance(observed, FiveRoleCallReserved):
            request = observed.request
            role = next(role for role in history.execution.profile.roles if role.role_id == request.context.role)
            scope = InferenceTraceScope(actor=AgentActor.for_role(role.role_id, role.version),
                basis=StateBasis(kind=INCIDENT_STATE_TRACE_BASIS, state=observed.material.selection.state),
                request_input=AvailableInput(status="available", reference=InputRef(input_id=request.call_id, representation="inference_request")),
                parent_action_id=None, retry_of_action_id=None)
            calls.append(ModelCallRecord(request=request, scope=scope, result=None))
            scopes.append(RequestPayloadScope(call_id=request.call_id, scope=observed.payload_scope))
            if request.context.role == ROLE_VERIFICATION:
                verifier = request.call_id
        elif isinstance(observed, ToolCallObserved):
            if not calls or calls[-1].request.call_id != observed.result.call_id:
                raise ValueError("observed role call has no original reservation")
            calls[-1] = calls[-1].model_copy(update={"result": observed.result})
        elif isinstance(observed, SourceToolObserved):
            references = [event.details.result.output.reference for event in observed.events
                if isinstance(event, FinishedEvent) and isinstance(event.details.result, ToolResult)
                and isinstance(event.details.result.output, AvailableInput)]
            tools.append(ObservedToolExecution(action_id=observed.action_id, status=observed.status,
                result_ref=references[0] if len(references) == 1 else None,
                error_code=observed.error_code, handler_invoked=observed.handler_invoked))
    completion = history.completion
    if completion is not None and not isinstance(completion, NeutralAcceptanceObserved):
        raise ValueError("A finished role run needs the output check saved during that run.")
    return BenchmarkExecutionRecord(schema_id=MODEL_TEST_RUN_DETAILS,
        run_id=history.execution.initial_basis.run_id, trace_id=history.execution.trace_id,
        incident_id=history.execution.initial_basis.incident_id, run_method=FIXED_ROLES_WITH_SOURCES,
        scenario_run=scenario, call_prefix=tuple(calls), payload_scopes=tuple(scopes),
        planning_call_id=history.acceptance.planning_call_id if history.acceptance else None,
        payload_adaptation=None, candidate=history.acceptance.candidate if history.acceptance else None,
        verifier_call_id=verifier, acceptance=completion.original_acceptance if completion else None,
        tools=tuple(tools), tool_updates=(), role_execution=history.execution,
        role_events=tuple(NeutralRoleEvent.model_validate(event) for event in history.events))
