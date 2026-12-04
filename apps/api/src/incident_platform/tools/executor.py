"""Check, run, and record tool requests within the run limits."""

import asyncio
from collections.abc import Iterable
from dataclasses import replace
from time import perf_counter
from typing import Literal

from pydantic import ValidationError

from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.source_copy import copy_source_values
from incident_platform.contracts.source_operations import (
    DIGITAL_TWIN_SOURCE_TOOL,
    SOP_CHECK_TOOL,
    SOP_MISSING_FACTS_TOOL,
)
from incident_platform.contracts.strict_json import InvalidJsonError, strict_json_loads
from incident_platform.inference.model import (
    CALL_COMPLETED,
    INPUT_TOO_LARGE,
    TIMEOUT_TOO_LONG,
    UNREGISTERED_TOOL_REQUEST,
    InferenceResult,
    SourceToolKind,
    ToolDeclaration,
    ToolRequest,
)
from incident_platform.tools.model import (
    TOOL_CALL_ERROR,
    TOOL_CALL_REJECTED,
    TOOL_CALL_SUCCEEDED,
    TOOL_CALL_TIMED_OUT,
    CancelledToolExecution,
    InferenceResultSource,
    ToolAccessDenied,
    ToolDefinition,
    ToolExecution,
    ToolLimits,
    ToolPermissions,
    ToolScope,
    tool_result_id,
)
from incident_platform.tracing.errors import (
    ACTION_CANCELLED_CODE,
    ACTION_TIMEOUT_CODE,
    DISALLOWED_OPERATION,
    INVALID_ARGUMENTS,
    INVALID_RESULT,
    OPERATION_ERROR,
    PERMISSION_DENIED,
    POLICY_REJECTED,
    UNREGISTERED_OPERATION,
)
from incident_platform.tracing.model import (
    TRACE_ACTION_CANCELLED,
    TRACE_ACTION_ERROR,
    TRACE_ACTION_REJECTED,
    TRACE_ACTION_SUCCEEDED,
    TRACE_ACTION_TIMED_OUT,
    TRACE_CANCELLED_REASON,
    TRACE_ERROR_REASON,
    TRACE_REJECTED_REASON,
    TRACE_TIMEOUT_REASON,
    ActionIssue,
    ActionIssueCode,
    AvailableInput,
    InputRef,
    StateBasis,
    ToolContract,
    ToolOperation,
    ToolResult,
    UnavailableInput,
    UnavailableResult,
)
from incident_platform.tracing.run_logs import (
    LOG_CODE_TIMEOUT,
    LOG_CODE_TOOL_FAILED,
    LOG_EVENT_TOOL_DONE,
    LOG_EVENT_TOOL_FAILED,
    LOG_FAILED,
    SourceKind,
    run_logs_active,
    write_run_log,
)
from incident_platform.tracing.session import ActionHandle, TraceSession

_SOURCE_TYPES: dict[str, SourceKind] = {
    "dt.graph.read": "digital_twin",
    "sop.read": "sop",
    DIGITAL_TWIN_SOURCE_TOOL: "digital_twin",
    SOP_CHECK_TOOL: "sop",
    SOP_MISSING_FACTS_TOOL: "sop",
}


class ToolRegistry:
    def __init__(self, definitions: Iterable[ToolDefinition]) -> None:
        self._definitions: dict[tuple[str, SourceToolKind | None], ToolDefinition] = {}
        for definition in definitions:
            declaration = ToolDeclaration.model_validate(copy_source_values(definition.declaration))
            for contract in (definition.input_contract, definition.output_contract):
                ToolContract.model_validate(copy_source_values(contract))
            key = declaration.key
            if key in self._definitions or definition.effects != "read-only":
                raise ValueError("duplicate or non-read-only tool definition")
            self._definitions[key] = definition

    def extended(self, definitions: Iterable[ToolDefinition]) -> "ToolRegistry":
        return ToolRegistry((*self._definitions.values(), *definitions))

    def resolve(self, declaration: ToolDeclaration) -> ToolDefinition | None:
        return self._definitions.get(declaration.key)


class ToolExecutor:
    """Run tools in the scope the app sets for this run.

    Save tool inputs up to the session limit. Export the input bytes with
    the trace so a reviewer can check the original source.
    To retry, call execute again and pass retry_of_action_id.
    """

    def __init__(
        self,
        registry: ToolRegistry,
        *,
        scope: ToolScope,
        permissions: ToolPermissions,
        limits: ToolLimits,
        session: TraceSession,
        inference_results: InferenceResultSource | None = None,
    ) -> None:
        scope = ToolScope.model_validate(copy_source_values(scope))
        limits = ToolLimits.model_validate(copy_source_values(limits))
        context = scope.context
        version = scope.basis.state.state_version if isinstance(scope.basis, StateBasis) else None
        role = getattr(scope.actor, "role", None)
        if (
            (context.run_id, context.trace_id, context.incident_id) != session.context_ids
            or context.state_version != version
            or context.role != (role.role_id if role is not None else None)
            or len({tool.name for tool in scope.allowed_tools}) != len(scope.allowed_tools)
        ):
            raise ValueError("tool scope does not match the application trace context")
        self._registry, self._scope, self._permissions = registry, scope, permissions
        self._limits, self._session = limits, session
        self._inference_results = inference_results
        self._cancelled_execution: CancelledToolExecution | None = None
        self._attempts = 0
        self._inputs: dict[str, bytes] = {}

    @property
    def cancelled_execution(self) -> CancelledToolExecution | None:
        return None if self._cancelled_execution is None else replace(self._cancelled_execution)

    def get_saved_input(self, reference: InputRef) -> bytes | None:
        return self._inputs.get(reference.input_id + ":" + reference.representation)

    async def execute(
        self,
        request: ToolRequest,
        *,
        timeout_ms: int,
        requesting_call_id: str | None = None,
        request_ordinal: int | None = None,
        retry_of_action_id: str | None = None,
    ) -> ToolExecution:
        started = perf_counter() if run_logs_active() else None
        self._cancelled_execution = None
        request = ToolRequest.model_validate(copy_source_values(request))
        declaration = request.declaration
        definition = self._registry.resolve(declaration)
        # Unknown operations still have a recorded rejected attempt; no handler/schema
        # is inferred from model-generated arguments.
        unavailable = ToolContract(schema_id="unregistered_tool")
        operation = ToolOperation(
            kind="tool_call",
            tool=declaration,
            input_contract=definition.input_contract if definition else unavailable,
            output_contract=definition.output_contract if definition else unavailable,
            arguments=UnavailableInput(status="unavailable", reason="not_saved"),
            requesting_call_id=requesting_call_id,
            request_ordinal=request_ordinal,
            policy=self._scope.policy,
        )
        handle = self._session.begin(
            actor=self._scope.actor,
            basis=self._scope.basis,
            operation=operation,
            retry_of_action_id=retry_of_action_id,
        )
        self._attempts += 1
        rejection: ActionIssueCode | None = None
        if definition is None:
            rejection = UNREGISTERED_OPERATION
        elif declaration not in self._scope.allowed_tools:
            rejection = DISALLOWED_OPERATION
        elif self._attempts > self._limits.max_attempts:
            rejection = POLICY_REJECTED
        elif type(timeout_ms) is not int or not 0 < timeout_ms <= self._limits.max_timeout_ms:
            rejection = TIMEOUT_TOO_LONG
        elif len(request.arguments_json) > self._limits.max_input_chars:
            rejection = INPUT_TOO_LARGE
        if rejection is not None:
            return self._failure(handle, TOOL_CALL_REJECTED, rejection, invoked=False)
        assert definition is not None
        try:
            arguments = definition.input_type.model_validate(
                strict_json_loads(request.arguments_json)
            )
        except (ValueError, TypeError, InvalidJsonError):
            return self._failure(handle, TOOL_CALL_REJECTED, INVALID_ARGUMENTS, invoked=False)
        except asyncio.CancelledError as cancelled:
            self._cancel(handle, cancelled, invoked=False)
            raise
        # Report the failed schema check without showing its data.
        except Exception:  # noqa: BLE001
            return self._failure(handle, TOOL_CALL_ERROR, OPERATION_ERROR, invoked=False)
        try:
            linked = self._matches_inference(request, requesting_call_id, request_ordinal)
        except asyncio.CancelledError as cancelled:
            self._cancel(handle, cancelled, invoked=False)
            raise
        # Stop before running the tool when its source cannot be checked.
        except Exception:  # noqa: BLE001
            return self._failure(handle, TOOL_CALL_ERROR, OPERATION_ERROR, invoked=False)
        if not linked:
            return self._failure(handle, TOOL_CALL_REJECTED, UNREGISTERED_TOOL_REQUEST, invoked=False)
        try:
            if self._permissions.authorize(self._scope.context, declaration, arguments) is not True:
                raise ToolAccessDenied()
        except asyncio.CancelledError as cancelled:
            self._cancel(handle, cancelled, invoked=False)
            raise
        except ToolAccessDenied:
            return self._failure(handle, TOOL_CALL_REJECTED, PERMISSION_DENIED, invoked=False)
        except Exception:  # noqa: BLE001
            # If the permission service fails, do not call the tool. Record a safe error code.
            return self._failure(handle, TOOL_CALL_ERROR, OPERATION_ERROR, invoked=False)
        task: asyncio.Task[object] | None = None
        handler_entered = False

        async def invoke() -> object:
            nonlocal handler_entered
            handler_entered = True
            return await definition.handler(self._scope.context, arguments)

        deadline = asyncio.timeout(timeout_ms / 1000)
        try:
            async with deadline:
                task = asyncio.create_task(invoke())
                raw = await asyncio.shield(task)
            result = definition.output_type.model_validate(copy_source_values(raw))
            body = write_stable_json(result.model_dump(mode="json"))
        except asyncio.CancelledError as cancelled:
            self._cancel(handle, cancelled, invoked=handler_entered)
            raise
        except TimeoutError:
            return self._failure(
                handle,
                TOOL_CALL_TIMED_OUT if deadline.expired() else TOOL_CALL_ERROR,
                ACTION_TIMEOUT_CODE if deadline.expired() else OPERATION_ERROR,
                invoked=True,
            )
        except ValidationError:
            return self._failure(handle, TOOL_CALL_ERROR, INVALID_RESULT, invoked=True)
        # Report the failed tool call without showing private details.
        except Exception:  # noqa: BLE001
            return self._failure(handle, TOOL_CALL_ERROR, OPERATION_ERROR, invoked=True)
        finally:
            if task is not None:
                task.cancel()
                task.add_done_callback(_read_task_error)
        if len(body) > self._limits.max_output_bytes:
            return self._failure(handle, TOOL_CALL_ERROR, INVALID_RESULT, invoked=True)
        input_id = tool_result_id(handle.action_id)
        reference = InputRef(input_id=input_id, representation="tool_result")
        self._inputs[input_id + ":tool_result"] = body
        try:
            self._session.finish(
                handle,
                status=TRACE_ACTION_SUCCEEDED,
                result=ToolResult(
                    kind="tool_call",
                    observation="available",
                    handler_invoked=True,
                    output=AvailableInput(status="available", reference=reference),
                ),
            )
        except asyncio.CancelledError as cancelled:
            self._cancel(handle, cancelled, invoked=True)
            raise
        if started is not None:
            write_run_log(LOG_EVENT_TOOL_DONE, duration_ms=round((perf_counter() - started) * 1000),
                          source_kind=_SOURCE_TYPES.get(declaration.name), span_id=handle.action_id)
        return ToolExecution(handle.action_id, TOOL_CALL_SUCCEEDED, result, None, True)

    def _matches_inference(
        self,
        request: ToolRequest,
        call_id: str | None,
        request_index: int | None,
    ) -> bool:
        if call_id is None:
            return request_index is None
        if self._inference_results is None or request_index is None:
            return False
        raw = self._inference_results.result_for(call_id)
        if raw is None:
            return False
        result = InferenceResult.model_validate(copy_source_values(raw))
        return (
            result.call_id == call_id
            and result.context == self._scope.context
            and result.status == CALL_COMPLETED
            and 0 <= request_index < len(result.tool_requests)
            and result.tool_requests[request_index] == request
        )

    def _cancel(self, handle: ActionHandle, cancelled: asyncio.CancelledError, *, invoked: bool) -> None:
        self._cancelled_execution = CancelledToolExecution(handle.action_id, invoked)
        try:
            self._record_failure(handle, TRACE_ACTION_CANCELLED, ACTION_CANCELLED_CODE)
        # Let the cancellation reach the caller if recording it fails.
        except (Exception, asyncio.CancelledError):  # noqa: BLE001
            cancelled.add_note("tool finish recording failed; action remains open")

    def _record_failure(self, handle: ActionHandle, status: str, code: ActionIssueCode) -> None:
        reason = {
            TRACE_ACTION_REJECTED: TRACE_REJECTED_REASON,
            TRACE_ACTION_ERROR: TRACE_ERROR_REASON,
            TRACE_ACTION_TIMED_OUT: TRACE_TIMEOUT_REASON,
            TRACE_ACTION_CANCELLED: TRACE_CANCELLED_REASON,
        }[status]
        self._session.finish(
            handle,
            status=status,
            result=UnavailableResult.model_validate(
                {"kind": "tool_call", "observation": "unavailable", "reason": reason}
            ),
            issues=(ActionIssue(code=code, location=(), exception_kind=None),),
        )

    def _failure(
        self,
        handle: ActionHandle,
        status: Literal["rejected", "error", "timeout"],
        code: ActionIssueCode,
        *,
        invoked: bool,
    ) -> ToolExecution:
        try:
            self._record_failure(handle, status, code)
        except asyncio.CancelledError as cancelled:
            self._cancel(handle, cancelled, invoked=invoked)
            raise
        write_run_log(LOG_EVENT_TOOL_FAILED, code=LOG_CODE_TIMEOUT if code == ACTION_TIMEOUT_CODE else LOG_CODE_TOOL_FAILED,
                      result=LOG_FAILED, span_id=handle.action_id)
        return ToolExecution(handle.action_id, status, None, code, invoked)


def _read_task_error(task: asyncio.Task[object]) -> None:
    if not task.cancelled():
        task.exception()
