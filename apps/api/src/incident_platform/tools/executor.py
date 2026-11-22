"""Exact-version registry and bounded dispatcher with actual action trace capture."""

import asyncio
from collections.abc import Iterable
from dataclasses import replace
from hashlib import sha256
from typing import Literal

import rfc8785
from pydantic import ValidationError

from incident_platform.contracts.source_snapshot import source_snapshot
from incident_platform.contracts.strict_json import InvalidJsonError, strict_json_loads
from incident_platform.inference.model import InferenceResult, ToolDeclaration, ToolRequest
from incident_platform.tools.model import (
    CancelledToolExecution,
    InferenceResultSource,
    ToolAccessDenied,
    ToolDefinition,
    ToolExecution,
    ToolLimits,
    ToolPermissions,
    ToolScope,
)
from incident_platform.tracing.model import (
    AvailableInput,
    Diagnostic,
    DiagnosticCode,
    InputRef,
    StateBasis,
    ToolContract,
    ToolOperation,
    ToolResult,
    UnavailableInput,
    UnavailableResult,
)
from incident_platform.tracing.session import ActionHandle, TraceSession


class ToolRegistry:
    def __init__(self, definitions: Iterable[ToolDefinition]) -> None:
        self._definitions: dict[tuple[str, str], ToolDefinition] = {}
        for definition in definitions:
            declaration = ToolDeclaration.model_validate(source_snapshot(definition.declaration))
            for contract in (definition.input_contract, definition.output_contract):
                ToolContract.model_validate(source_snapshot(contract))
            key = declaration.name, declaration.version
            if key in self._definitions or definition.effects != "read-only":
                raise ValueError("duplicate or non-read-only tool definition")
            self._definitions[key] = definition

    def extended(self, definitions: Iterable[ToolDefinition]) -> "ToolRegistry":
        return ToolRegistry((*self._definitions.values(), *definitions))

    def resolve(self, declaration: ToolDeclaration) -> ToolDefinition | None:
        return self._definitions.get((declaration.name, declaration.version))


class ToolExecutor:
    """One application-selected scope per run; no request-supplied trust or state mutation.

    Retained inputs are bounded session-local bytes. Consumers must export them with
    the trace; a trace input reference alone is not durable source provenance.
    Explicit retries call execute again with retry_of_action_id; no hidden retries.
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
        scope = ToolScope.model_validate(source_snapshot(scope))
        limits = ToolLimits.model_validate(source_snapshot(limits))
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

    def retained_input(self, reference: InputRef) -> bytes | None:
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
        self._cancelled_execution = None
        request = ToolRequest.model_validate(source_snapshot(request))
        declaration = ToolDeclaration(name=request.name, version=request.version)
        definition = self._registry.resolve(declaration)
        # Unknown operations still have a recorded rejected attempt; no handler/schema
        # is inferred from model-generated arguments.
        unavailable = ToolContract(schema_id="unregistered_tool", schema_version="1.0.0")
        operation = ToolOperation(
            kind="tool_call",
            tool=declaration,
            input_contract=definition.input_contract if definition else unavailable,
            output_contract=definition.output_contract if definition else unavailable,
            arguments=UnavailableInput(status="unavailable", reason="not-retained"),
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
        rejection: DiagnosticCode | None = None
        if definition is None:
            rejection = "UNREGISTERED_OPERATION"
        elif declaration not in self._scope.allowed_tools:
            rejection = "DISALLOWED_OPERATION"
        elif self._attempts > self._limits.max_attempts:
            rejection = "POLICY_REJECTED"
        elif type(timeout_ms) is not int or not 0 < timeout_ms <= self._limits.max_timeout_ms:
            rejection = "TIMEOUT_TOO_LONG"
        elif len(request.arguments_json) > self._limits.max_input_chars:
            rejection = "INPUT_TOO_LARGE"
        if rejection is not None:
            return self._failure(handle, "rejected", rejection, invoked=False)
        assert definition is not None
        try:
            arguments = definition.input_type.model_validate(
                strict_json_loads(request.arguments_json)
            )
        except (ValueError, TypeError, InvalidJsonError):
            return self._failure(handle, "rejected", "INVALID_ARGUMENTS", invoked=False)
        except asyncio.CancelledError as cancelled:
            self._cancel(handle, cancelled, invoked=False)
            raise
        except Exception:  # noqa: BLE001 - application schema failures have safe diagnostics
            return self._failure(handle, "error", "OPERATION_ERROR", invoked=False)
        try:
            linked = self._matches_inference(request, requesting_call_id, request_ordinal)
        except asyncio.CancelledError as cancelled:
            self._cancel(handle, cancelled, invoked=False)
            raise
        except Exception:  # noqa: BLE001 - unavailable application source cannot authorize dispatch
            return self._failure(handle, "error", "OPERATION_ERROR", invoked=False)
        if not linked:
            return self._failure(handle, "rejected", "UNREGISTERED_TOOL_REQUEST", invoked=False)
        try:
            if self._permissions.authorize(self._scope.context, declaration, arguments) is not True:
                raise ToolAccessDenied()
        except asyncio.CancelledError as cancelled:
            self._cancel(handle, cancelled, invoked=False)
            raise
        except ToolAccessDenied:
            return self._failure(handle, "rejected", "PERMISSION_DENIED", invoked=False)
        except Exception:  # noqa: BLE001 - no application exception text enters trace/results
            return self._failure(handle, "error", "OPERATION_ERROR", invoked=False)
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
            result = definition.output_type.model_validate(source_snapshot(raw))
            body = rfc8785.dumps(result.model_dump(mode="json"))
        except asyncio.CancelledError as cancelled:
            self._cancel(handle, cancelled, invoked=handler_entered)
            raise
        except TimeoutError:
            return self._failure(
                handle,
                "timeout" if deadline.expired() else "error",
                "TIMEOUT" if deadline.expired() else "OPERATION_ERROR",
                invoked=True,
            )
        except ValidationError:
            return self._failure(handle, "error", "INVALID_RESULT", invoked=True)
        except Exception:  # noqa: BLE001 - handler/serializer failures have closed safe diagnostics
            return self._failure(handle, "error", "OPERATION_ERROR", invoked=True)
        finally:
            if task is not None:
                task.cancel()
                task.add_done_callback(_consume)
        if len(body) > self._limits.max_output_bytes:
            return self._failure(handle, "error", "INVALID_RESULT", invoked=True)
        input_id = "tool-result-" + sha256(handle.action_id.encode()).hexdigest()
        reference = InputRef(input_id=input_id, representation="tool_result")
        self._inputs[input_id + ":tool_result"] = body
        try:
            self._session.finish(
                handle,
                status="succeeded",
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
        return ToolExecution(handle.action_id, "succeeded", result, None, True)

    def _matches_inference(
        self,
        request: ToolRequest,
        call_id: str | None,
        ordinal: int | None,
    ) -> bool:
        if call_id is None:
            return ordinal is None
        if self._inference_results is None or ordinal is None:
            return False
        raw = self._inference_results.result_for(call_id)
        if raw is None:
            return False
        result = InferenceResult.model_validate(source_snapshot(raw))
        return (
            result.call_id == call_id
            and result.context == self._scope.context
            and result.status == "completed"
            and 0 <= ordinal < len(result.tool_requests)
            and result.tool_requests[ordinal] == request
        )

    def _cancel(self, handle: ActionHandle, cancelled: asyncio.CancelledError, *, invoked: bool) -> None:
        self._cancelled_execution = CancelledToolExecution(handle.action_id, invoked)
        try:
            self._record_failure(handle, "cancelled", "CANCELLED")
        except (Exception, asyncio.CancelledError):  # noqa: BLE001 - preserve caller cancellation
            cancelled.add_note("tool finish recording failed; action remains open")

    def _record_failure(self, handle: ActionHandle, status: str, code: DiagnosticCode) -> None:
        reason = {
            "rejected": "rejected-before-result",
            "error": "operation-error",
            "timeout": "timeout",
            "cancelled": "cancelled",
        }[status]
        self._session.finish(
            handle,
            status=status,
            result=UnavailableResult.model_validate(
                {"kind": "tool_call", "observation": "unavailable", "reason": reason}
            ),
            diagnostics=(Diagnostic(code=code, location=(), exception_kind=None),),
        )

    def _failure(
        self,
        handle: ActionHandle,
        status: Literal["rejected", "error", "timeout"],
        code: DiagnosticCode,
        *,
        invoked: bool,
    ) -> ToolExecution:
        try:
            self._record_failure(handle, status, code)
        except asyncio.CancelledError as cancelled:
            self._cancel(handle, cancelled, invoked=invoked)
            raise
        return ToolExecution(handle.action_id, status, None, code, invoked)


def _consume(task: asyncio.Task[object]) -> None:
    if not task.cancelled():
        task.exception()
