"""Common model-visible source resource selection and basis-specific observations."""

from collections.abc import Callable, Coroutine, Mapping
from types import MappingProxyType
from typing import Annotated, Literal, Self

from pydantic import BaseModel, Field, model_validator

from incident_platform.contracts.fields import StableId
from incident_platform.digital_twin.context_model import DtContext
from incident_platform.digital_twin.raw_context import RawDtContext
from incident_platform.inference.model import RunContext, ToolDeclaration
from incident_platform.output.full_model import FullRecord
from incident_platform.sop.evaluation_model import SopEvaluation
from incident_platform.sop.location_models import RawSopEvaluationV2, SopEvaluationV2
from incident_platform.sop.raw_sources import RawSopEvaluation
from incident_platform.tools.model import ToolDefinition
from incident_platform.tracing.model import ToolContract

SourceToolOperation = Literal["sop_evaluate", "sop_missing", "dt_retrieve"]
SourceResourceKind = Literal["sop", "dt"]
_SOURCE_TOOLS: Mapping[str, tuple[SourceToolOperation, SourceResourceKind]] = MappingProxyType({
    "source.dt.retrieve": ("dt_retrieve", "dt"),
    "source.sop.evaluate": ("sop_evaluate", "sop"),
    "source.sop.missing": ("sop_missing", "sop"),
})
SOURCE_TOOL_DECLARATIONS = tuple(
    ToolDeclaration(name=name, version="1.0.0") for name in _SOURCE_TOOLS
)


def source_tool_operation(name: str) -> SourceToolOperation | None:
    tool = _SOURCE_TOOLS.get(name)
    return tool[0] if tool is not None else None


def source_tool_resource_kind(name: str) -> SourceResourceKind | None:
    tool = _SOURCE_TOOLS.get(name)
    return tool[1] if tool is not None else None


class SourceToolSelection(FullRecord):
    resource_id: StableId


class SourceToolObservation(FullRecord):
    schema_id: Literal["source_tool_observation"]
    schema_version: Literal["1.0.0"]
    resource_id: StableId
    operation: SourceToolOperation
    artifact: Annotated[
        RawSopEvaluation | RawDtContext | SopEvaluation | DtContext,
        Field(discriminator="schema_id"),
    ]


    @model_validator(mode="after")
    def _family(self) -> Self:
        is_dt = isinstance(self.artifact, DtContext | RawDtContext)
        if (self.operation == "dt_retrieve") != is_dt:
            raise ValueError("source tool operation differs from its observation family")
        return self


def source_tool_definition(
    name: str, handler: Callable[[RunContext, BaseModel], Coroutine[None, None, object]],
) -> ToolDefinition:
    return ToolDefinition(
        ToolDeclaration(name=name, version="1.0.0"),
        ToolContract(schema_id="source_tool_selection", schema_version="1.0.0"),
        ToolContract(schema_id="source_tool_observation", schema_version="1.0.0"),
        SourceToolSelection, SourceToolObservation, handler,
    )


class SourceToolObservationV2(FullRecord):
    """Original read observation only; never a State mutation or v1 receipt."""

    schema_id: Literal["source_tool_observation"]
    schema_version: Literal["2.0.0"]
    resource_id: StableId
    operation: SourceToolOperation
    artifact: Annotated[
        RawSopEvaluationV2 | RawDtContext | SopEvaluationV2 | DtContext,
        Field(discriminator="schema_id"),
    ]

    @model_validator(mode="after")
    def _family(self) -> Self:
        if (self.operation == "dt_retrieve") != isinstance(self.artifact, DtContext | RawDtContext):
            raise ValueError("source tool operation differs from its observation family")
        return self


SOURCE_TOOL_DECLARATIONS_V2 = tuple(
    ToolDeclaration(name=tool.name, version="2.0.0") for tool in SOURCE_TOOL_DECLARATIONS
)


def source_tool_definition_v2(
    name: str, handler: Callable[[RunContext, BaseModel], Coroutine[None, None, object]],
) -> ToolDefinition:
    if source_tool_operation(name) is None:
        raise ValueError("unknown source observation tool")
    return ToolDefinition(
        ToolDeclaration(name=name, version="2.0.0"),
        ToolContract(schema_id="source_tool_selection", schema_version="1.0.0"),
        ToolContract(schema_id="source_tool_observation", schema_version="2.0.0"),
        SourceToolSelection, SourceToolObservationV2, handler,
    )
