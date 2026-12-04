"""Common model-visible source resource selection and basis-specific observations."""

from collections.abc import Callable, Coroutine, Mapping
from enum import StrEnum
from types import MappingProxyType
from typing import Annotated, Literal, Self

from pydantic import BaseModel, Field, model_validator

from incident_platform.contracts.fields import StableId
from incident_platform.contracts.source_operations import (
    CHECK_SOP,
    CHECK_SOP_MISSING,
    DIGITAL_TWIN_SOURCE_TOOL,
    READ_DIGITAL_TWIN,
    SOP_CHECK_TOOL,
    SOP_MISSING_FACTS_TOOL,
)
from incident_platform.digital_twin.context_model import DtContext
from incident_platform.digital_twin.raw_context import RawDtContext
from incident_platform.inference.model import RunContext, SourceToolKind, ToolDeclaration
from incident_platform.output.full_model import FullRecord
from incident_platform.sop.evaluation_model import SopEvaluation
from incident_platform.sop.location_models import RawCaseSopEvaluation, StateCaseSopEvaluation
from incident_platform.sop.raw_evaluation import RawSopEvaluation
from incident_platform.tools.model import ToolDefinition
from incident_platform.tracing.model import ToolContract

SourceToolOperation = Literal["sop_evaluate", "sop_missing", "dt_retrieve"]
SourceResourceKind = Literal["sop", "dt"]
_SOURCE_TOOLS: Mapping[str, tuple[SourceToolOperation, SourceResourceKind]] = MappingProxyType({
    DIGITAL_TWIN_SOURCE_TOOL: (READ_DIGITAL_TWIN, "dt"),
    SOP_CHECK_TOOL: (CHECK_SOP, "sop"),
    SOP_MISSING_FACTS_TOOL: (CHECK_SOP_MISSING, "sop"),
})
SOURCE_TOOL_DECLARATIONS = tuple(
    ToolDeclaration(name=name, source_kind=SourceToolKind.INCIDENT) for name in _SOURCE_TOOLS
)


def source_tool_operation(name: str) -> SourceToolOperation | None:
    tool = _SOURCE_TOOLS.get(name)
    return tool[0] if tool is not None else None


def source_tool_resource_kind(name: str) -> SourceResourceKind | None:
    tool = _SOURCE_TOOLS.get(name)
    return tool[1] if tool is not None else None


class SourceToolDataKind(StrEnum):
    REQUEST = "source_tool_selection"
    READ = "source_tool_read"
    CASE_READ = "case_source_tool_read"


class SourceToolSelection(FullRecord):
    resource_id: StableId


class SourceToolObservation(FullRecord):
    schema_id: Literal[SourceToolDataKind.READ]
    resource_id: StableId
    operation: SourceToolOperation
    artifact: Annotated[
        RawSopEvaluation | RawDtContext | SopEvaluation | DtContext,
        Field(discriminator="schema_id"),
    ]

    @model_validator(mode="after")
    def _family(self) -> Self:
        is_dt = isinstance(self.artifact, DtContext | RawDtContext)
        if (self.operation == READ_DIGITAL_TWIN) != is_dt:
            raise ValueError("source tool operation differs from its observation family")
        return self


def source_tool_definition(
    name: str, handler: Callable[[RunContext, BaseModel], Coroutine[None, None, object]],
) -> ToolDefinition:
    return ToolDefinition(
        ToolDeclaration(name=name, source_kind=SourceToolKind.INCIDENT),
        ToolContract(schema_id=SourceToolDataKind.REQUEST),
        ToolContract(schema_id=SourceToolDataKind.READ),
        SourceToolSelection, SourceToolObservation, handler,
    )


class CaseSourceToolObservation(FullRecord):
    """Return the facts read from a source. The state engine handles changes."""

    schema_id: Literal[SourceToolDataKind.CASE_READ]
    resource_id: StableId
    operation: SourceToolOperation
    artifact: Annotated[
        RawCaseSopEvaluation | RawDtContext | StateCaseSopEvaluation | DtContext,
        Field(discriminator="schema_id"),
    ]

    @model_validator(mode="after")
    def _family(self) -> Self:
        if (self.operation == READ_DIGITAL_TWIN) != isinstance(self.artifact, DtContext | RawDtContext):
            raise ValueError("source tool operation differs from its observation family")
        return self


CASE_SOURCE_TOOL_DECLARATIONS = tuple(
    ToolDeclaration(name=tool.name, source_kind=SourceToolKind.CASE) for tool in SOURCE_TOOL_DECLARATIONS
)


def case_source_tool_definition(
    name: str, handler: Callable[[RunContext, BaseModel], Coroutine[None, None, object]],
) -> ToolDefinition:
    if source_tool_operation(name) is None:
        raise ValueError("unknown source observation tool")
    return ToolDefinition(
        ToolDeclaration(name=name, source_kind=SourceToolKind.CASE),
        ToolContract(schema_id=SourceToolDataKind.REQUEST),
        ToolContract(schema_id=SourceToolDataKind.CASE_READ),
        SourceToolSelection, CaseSourceToolObservation, handler,
    )
