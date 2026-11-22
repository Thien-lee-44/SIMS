"""In-process tool contracts; model requests never select application dependencies."""

from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from typing import Annotated, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, StrictInt

from incident_platform.inference.model import RunContext, ToolDeclaration
from incident_platform.tracing.model import Actor, ExecutionBasis, ToolContract, ToolPolicy


class ToolAccessDenied(Exception):
    """The independently installed application policy denied this invocation."""


class ToolLimits(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")
    max_input_chars: Annotated[StrictInt, Field(gt=0)]
    max_output_bytes: Annotated[StrictInt, Field(gt=0)]
    max_timeout_ms: Annotated[StrictInt, Field(gt=0)]
    max_attempts: Annotated[StrictInt, Field(gt=0)]


class ToolScope(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")
    context: RunContext
    actor: Actor
    basis: ExecutionBasis
    policy: ToolPolicy
    allowed_tools: tuple[ToolDeclaration, ...]


class InferenceResultSource(Protocol):
    """Application-owned retained actual results, never selected from a tool request."""

    def result_for(self, call_id: str) -> object | None: ...


class ToolPermissions(Protocol):
    def authorize(
        self, context: RunContext, tool: ToolDeclaration, arguments: BaseModel
    ) -> bool: ...


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    declaration: ToolDeclaration
    input_contract: ToolContract
    output_contract: ToolContract
    input_type: type[BaseModel]
    output_type: type[BaseModel]
    handler: Callable[[RunContext, BaseModel], Coroutine[None, None, object]]
    effects: Literal["read-only"] = "read-only"


@dataclass(frozen=True, slots=True)
class ToolExecution:
    action_id: str
    status: Literal["succeeded", "rejected", "error", "timeout"]
    result: BaseModel | None
    error_code: str | None
    handler_invoked: bool


@dataclass(frozen=True, slots=True)
class CancelledToolExecution:
    """Executor-owned cancellation observation; execute still raises the original cancellation."""

    action_id: str
    handler_invoked: bool
    status: Literal["cancelled"] = "cancelled"
    result: None = None
    error_code: Literal["CANCELLED"] = "CANCELLED"
