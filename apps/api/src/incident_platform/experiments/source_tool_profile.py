"""Frozen representation-neutral source selectors, never permission or source authority."""

from typing import Self

from pydantic import model_validator

from incident_platform.contracts.artifact_references import SopSourceRef
from incident_platform.contracts.fields import StableId
from incident_platform.digital_twin.context_model import ContextQuery
from incident_platform.digital_twin.query_model import GraphQuery
from incident_platform.output.full_model import FullRecord
from incident_platform.sop.evaluation_sources import EvaluationInput, StepTarget
from incident_platform.sop.location_definition import SopSourceRefV2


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


class SopToolSelectorV2(FullRecord):
    resource_id: StableId
    sop: SopSourceRefV2
    step_ids: tuple[StableId, ...]

    @model_validator(mode="after")
    def _targets(self) -> Self:
        if not self.step_ids or len(set(self.step_ids)) != len(self.step_ids):
            raise ValueError("source profile requires ordered distinct actual step targets")
        return self


class SourceToolProfileV2(FullRecord):
    """Observation-only v2 selectors; never an old v1 missing-item command."""

    sop: tuple[SopToolSelectorV2, ...]
    digital_twin: tuple[DtToolSelector, ...]

    @model_validator(mode="after")
    def _resources(self) -> Self:
        ids = [resource.resource_id for resource in (*self.sop, *self.digital_twin)]
        if len(set(ids)) != len(ids):
            raise ValueError("source profile resource identity cannot repeat")
        return self


def state_source_profile(evaluations: dict[str, EvaluationInput],
                         queries: dict[str, ContextQuery]) -> SourceToolProfile:
    sources = []
    for identity, selection in evaluations.items():
        if len(selection.sop_sources) != 1 or selection.operator_sources:
            raise ValueError("common source resource requires one SOP and no unowned operator grants")
        sop = selection.sop_sources[0]
        steps = []
        for target in selection.targets:
            if not isinstance(target, StepTarget) or (target.step_ref.sop_id, target.step_ref.sop_data_version) != (
                sop.sop_id, sop.sop_data_version):
                raise ValueError("common source resource requires matching whole-step targets")
            steps.append(target.step_ref.step_id)
        sources.append(SopToolSelector(resource_id=identity, sop=sop, step_ids=tuple(steps)))
    return SourceToolProfile(sop=tuple(sources), digital_twin=tuple(
        DtToolSelector(resource_id=identity, query=query.to_graph_query()) for identity, query in queries.items()))
