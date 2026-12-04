"""Describe the inputs and results used when an agent calls a tool."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from pydantic import JsonValue

from incident_platform.output.policy import ExecutionCounts
from incident_platform.output.reference_acceptance import CommonAcceptanceBinding
from incident_platform.output.reference_output_context import CommonOutputContext
from incident_platform.tools.executor import ToolRegistry
from incident_platform.tools.model import ToolExecution, ToolPermissions
from incident_platform.tools.source_settings import SourceToolProfile

if TYPE_CHECKING:
    from incident_platform.state.model import IncidentState
    from incident_platform.tools.source_updates import SourceToolUpdate


@dataclass(frozen=True)
class ToolTurn:
    reasoning_input: dict[str, JsonValue]
    context: CommonOutputContext
    registry: ToolRegistry
    permissions: ToolPermissions
    acceptance: CommonAcceptanceBinding
    saved_state: IncidentState | None
    source_profile: SourceToolProfile


class ToolApplication(Protocol):
    async def prepare(self, counts: ExecutionCounts) -> ToolTurn:
        """Read the inputs needed for the next tool call."""
        ...

    async def consume(self, execution: ToolExecution) -> SourceToolUpdate | None:
        """Accept a successful source read and save any required state change."""
        ...
