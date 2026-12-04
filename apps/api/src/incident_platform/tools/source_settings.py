"""Settings for finding sources from raw evidence or incident state."""

from typing import Self

from pydantic import model_validator

from incident_platform.contracts.artifact_references import SopSourceRef
from incident_platform.contracts.fields import StableId
from incident_platform.digital_twin.context_model import ContextQuery
from incident_platform.digital_twin.query_model import GraphQuery
from incident_platform.output.full_model import FullRecord
from incident_platform.sop.evaluation_sources import EvaluationInput, StepTarget
from incident_platform.sop.location_definition import CaseProcedureRef


class SopToolSelector(FullRecord):
    resource_id: StableId
    sop: SopSourceRef
    step_ids: tuple[StableId, ...]

    @model_validator(mode="after")
    def _targets(self) -> Self:
        if not self.step_ids or len(set(self.step_ids)) != len(self.step_ids):
            raise ValueError("source profile requires ordered distinct actual step targets")
        return self


class DtToolSelector(FullRecord):
    resource_id: StableId
    query: GraphQuery


class SourceToolProfile(FullRecord):
    sop: tuple[SopToolSelector, ...]
    digital_twin: tuple[DtToolSelector, ...]

    @model_validator(mode="after")
    def _resources(self) -> Self:
        for resources in (self.sop, self.digital_twin):
            ids = [resource.resource_id for resource in resources]
            if len(set(ids)) != len(ids):
                raise ValueError("source profile resource identity cannot repeat")
        return self


class SopSourceToolChoice(FullRecord):
    resource_id: StableId
    sop: CaseProcedureRef
    step_ids: tuple[StableId, ...]

    @model_validator(mode="after")
    def _targets(self) -> Self:
        if not self.step_ids or len(set(self.step_ids)) != len(self.step_ids):
            raise ValueError("source profile requires ordered distinct actual step targets")
        return self


class SourceToolSettings(FullRecord):
    """Select source records the tool can read."""

    sop: tuple[SopSourceToolChoice, ...]
    digital_twin: tuple[DtToolSelector, ...]

    @model_validator(mode="after")
    def _resources(self) -> Self:
        ids = [resource.resource_id for group in (self.sop, self.digital_twin) for resource in group]
        if len(set(ids)) != len(ids):
            raise ValueError("source profile resource identity cannot repeat")
        return self


def state_source_profile(evaluations: dict[str, EvaluationInput],
                         queries: dict[str, ContextQuery]) -> SourceToolProfile:
    sources = []
    for identity, selection in evaluations.items():
        if len(selection.sop_sources) != 1 or selection.operator_sources:
            raise ValueError("Use one SOP and provide operator grants through the approved reader.")
        sop = selection.sop_sources[0]
        steps = []
        for target in selection.targets:
            if not isinstance(target, StepTarget) or (target.step_ref.sop_id, target.step_ref.step_set) != (
                sop.sop_id, sop.step_set):
                raise ValueError("Use whole steps from the selected SOP.")
            steps.append(target.step_ref.step_id)
        sources.append(SopToolSelector(resource_id=identity, sop=sop, step_ids=tuple(steps)))
    return SourceToolProfile(sop=tuple(sources), digital_twin=tuple(
        DtToolSelector(resource_id=identity, query=query.to_graph_query()) for identity, query in queries.items()))
