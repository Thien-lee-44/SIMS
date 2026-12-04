"""Read the SOP steps and Digital Twin context selected for this state.

Check the selected references and limits before a tool can read these sources."""

from copy import deepcopy
from dataclasses import asdict
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel

from incident_platform.contracts.artifact_references import (
    ArtifactHash,
    DtContextArtifactRef,
    EvaluationRef,
    SopSourceRef,
)
from incident_platform.contracts.fields import reject_duplicates
from incident_platform.digital_twin.context import hash_dt_context
from incident_platform.digital_twin.context_model import DtContext
from incident_platform.digital_twin.context_service import ContextService
from incident_platform.inference.model import NonNegativeInt, RunContext, ToolDeclaration
from incident_platform.output.full_model import FullRecord
from incident_platform.sop.definition_hash import hash_sop_definition
from incident_platform.sop.definition_io import load_sop_definition_json
from incident_platform.sop.definition_model import SopDefinition
from incident_platform.sop.evaluation import hash_sop_evaluation, load_sop_evaluation_json
from incident_platform.sop.evaluation_model import SopEvaluation
from incident_platform.sop.evaluator import recompute_sop_evaluation
from incident_platform.sop.source_interfaces import (
    SopEvaluationReader,
    SopSourceReader,
    read_source,
)
from incident_platform.state.binding import StateBinding, verify_state_binding
from incident_platform.state.model import IncidentState
from incident_platform.tools.model import ToolDefinition
from incident_platform.tracing.model import ToolContract

__all__ = [
    "SopEvaluationReader",
    "SourceMaterial",
    "SourceMaterialPolicy",
    "SourceSelection",
    "StateSourceFactory",
]


class SourceMaterialPolicy(FullRecord):
    max_evaluations: NonNegativeInt
    max_contexts: NonNegativeInt


class SourceSelection(FullRecord):
    schema_id: Literal["state_source_selection"]
    state: StateBinding
    evaluations: Annotated[tuple[EvaluationRef, ...], AfterValidator(reject_duplicates)]
    contexts: Annotated[tuple[DtContextArtifactRef, ...], AfterValidator(reject_duplicates)]


class SourceMaterial(FullRecord):
    schema_id: Literal["state_source_material"]
    selection: SourceSelection
    policy: SourceMaterialPolicy
    evaluations: tuple[SopEvaluation, ...]
    sops: tuple[SopDefinition, ...]
    contexts: tuple[DtContext, ...]


class StateSourceFactory:
    declaration = ToolDeclaration(name="source.material.read")

    def __init__(
        self, *, policy: SourceMaterialPolicy, source_reader: SopSourceReader,
        evaluation_reader: SopEvaluationReader, context_service: ContextService | None,
    ) -> None:
        self.policy = SourceMaterialPolicy.model_validate(policy)
        self.source_reader, self.evaluation_reader, self.context_service = (
            source_reader, evaluation_reader, context_service,
        )

    def evaluation(self, reference: EvaluationRef) -> SopEvaluation:
        result = read_source(
            self.evaluation_reader.load(deepcopy(reference)), load_sop_evaluation_json, ("evaluation",),
        )
        if (
            result.evaluation_id != reference.evaluation_id
            or hash_sop_evaluation(result) != reference.artifact_hash
        ):
            raise ValueError("saved evaluation identity mismatch")
        return result

    async def load_checked_sources(
        self, state: IncidentState, selected: SourceSelection, context: RunContext,
        arguments: BaseModel,
    ) -> SourceMaterial:
        """Application preparation reused by the real tool handler; not itself a dispatch."""
        verify_state_binding(selected.state, state)
        selection = deepcopy(SourceSelection.model_validate(arguments))
        if selection != selected or (
            context.run_id, context.incident_id, context.state_version
        ) != (state.run_id, state.incident_id, state.state_version):
            raise ValueError("source selection exceeds the application scope")
        if (
            len(selection.evaluations) > self.policy.max_evaluations
            or len(selection.contexts) > self.policy.max_contexts
        ):
            raise ValueError("source material exceeds configured limits")
        evaluations = tuple(
            recompute_sop_evaluation(
                self.evaluation(reference), saved_state=state,
                source_reader=self.source_reader, context_service=self.context_service,
            )
            for reference in selection.evaluations
        )
        # Recomputed results must still describe the original application selection;
        # source callbacks cannot choose these IDs or the returned evaluation.
        for evaluation_reference, evaluation in zip(selection.evaluations, evaluations, strict=True):
            if (
                evaluation.evaluation_id != evaluation_reference.evaluation_id
                or hash_sop_evaluation(evaluation) != evaluation_reference.artifact_hash
            ):
                raise ValueError("recomputed evaluation identity mismatch")
        sops = []
        seen: set[SopSourceRef] = set()
        for evaluation in evaluations:
            for sop_reference in evaluation.input.sop_sources:
                if sop_reference in seen:
                    continue
                sop = read_source(
                    self.source_reader.sop_json(deepcopy(sop_reference)), load_sop_definition_json,
                    ("sop_sources",),
                )
                if (
                    (sop.sop_id, sop.step_set)
                    != (sop_reference.sop_id, sop_reference.step_set)
                    or ArtifactHash(**asdict(hash_sop_definition(sop))) != sop_reference.artifact_hash
                ):
                    raise ValueError("saved SOP identity mismatch")
                seen.add(sop_reference)
                sops.append(sop)
        contexts = []
        for reference in selection.contexts:
            if self.context_service is None:
                raise ValueError("application context service is unavailable")
            result = self.context_service.check_saved_context(deepcopy(reference))
            if (
                result.context_id != reference.context_id
                or hash_dt_context(result) != reference.artifact_hash
            ):
                raise ValueError("saved context identity mismatch")
            verify_state_binding(result.query.state, state)
            contexts.append(result)
        return SourceMaterial(
            schema_id="state_source_material",
            selection=selection, policy=self.policy, evaluations=evaluations,
            sops=tuple(sops), contexts=tuple(contexts),
        )


    def definition(
        self, state: IncidentState, selected: SourceSelection,
    ) -> ToolDefinition:
        """Bind one actual tool to application-selected, exact current-State resources."""
        verify_state_binding(selected.state, state)

        async def prepare(context: RunContext, arguments: BaseModel) -> SourceMaterial:
            return await self.load_checked_sources(state, selected, context, arguments)

        return ToolDefinition(
            self.declaration,
            ToolContract(schema_id="state_source_selection"),
            ToolContract(schema_id="state_source_material"),
            SourceSelection, SourceMaterial, prepare,
        )
