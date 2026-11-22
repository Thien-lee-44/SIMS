"""Common bounded State source resource for B2/B3/B4 application composition.

The application selects exact references and policy before a call. Model-authored
selections cannot widen that scope. Loading is never canonical-history promotion.
"""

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
from incident_platform.sop.canonical import hash_sop_definition
from incident_platform.sop.evaluation import hash_sop_evaluation, load_sop_evaluation_json
from incident_platform.sop.evaluation_model import SopEvaluation
from incident_platform.sop.evaluator import recompute_sop_evaluation
from incident_platform.sop.loader import load_sop_definition_json
from incident_platform.sop.model import SopDefinition
from incident_platform.sop.source_context import EvaluationOwner, SopSourceReader, read_source
from incident_platform.state.binding import StateBinding, verify_state_binding
from incident_platform.state.model import IncidentState
from incident_platform.tools.model import ToolDefinition
from incident_platform.tracing.model import ToolContract

__all__ = [
    "EvaluationOwner",
    "SourceMaterial",
    "SourceMaterialPolicy",
    "SourceSelection",
    "StateSourceFactory",
]


class SourceMaterialPolicy(FullRecord):
    factory_id: Literal["state-source-material"]
    factory_version: Literal["source-material-r1"]
    max_evaluations: NonNegativeInt
    max_contexts: NonNegativeInt


class SourceSelection(FullRecord):
    schema_id: Literal["state_source_selection"]
    schema_version: Literal["1.0.0"]
    state: StateBinding
    evaluations: Annotated[tuple[EvaluationRef, ...], AfterValidator(reject_duplicates)]
    contexts: Annotated[tuple[DtContextArtifactRef, ...], AfterValidator(reject_duplicates)]


class SourceMaterial(FullRecord):
    schema_id: Literal["state_source_material"]
    schema_version: Literal["1.0.0"]
    selection: SourceSelection
    policy: SourceMaterialPolicy
    evaluations: tuple[SopEvaluation, ...]
    sops: tuple[SopDefinition, ...]
    contexts: tuple[DtContext, ...]


class StateSourceFactory:
    declaration = ToolDeclaration(name="source.material.read", version="1.0.0")

    def __init__(
        self, *, policy: SourceMaterialPolicy, source_reader: SopSourceReader,
        evaluation_owner: EvaluationOwner, context_service: ContextService | None,
    ) -> None:
        self.policy = SourceMaterialPolicy.model_validate(policy)
        self.source_reader, self.evaluation_owner, self.context_service = (
            source_reader, evaluation_owner, context_service,
        )

    def evaluation(self, reference: EvaluationRef) -> SopEvaluation:
        result = read_source(
            self.evaluation_owner.load(deepcopy(reference)), load_sop_evaluation_json, ("evaluation",),
        )
        if (
            result.evaluation_id != reference.evaluation_id
            or hash_sop_evaluation(result) != reference.artifact_hash
        ):
            raise ValueError("retained evaluation identity mismatch")
        return result

    async def materialize(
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
            raise ValueError("source material exceeds configured bounds")
        evaluations = tuple(
            recompute_sop_evaluation(
                self.evaluation(reference), retained_state=state,
                source_reader=self.source_reader, context_service=self.context_service,
            )
            for reference in selection.evaluations
        )
        # Recomputed results must still describe the original application selection;
        # source callbacks do not own these selectors or the returned evaluation.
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
                    (sop.sop_id, sop.sop_data_version)
                    != (sop_reference.sop_id, sop_reference.sop_data_version)
                    or ArtifactHash(**asdict(hash_sop_definition(sop))) != sop_reference.artifact_hash
                ):
                    raise ValueError("retained SOP identity mismatch")
                seen.add(sop_reference)
                sops.append(sop)
        contexts = []
        for reference in selection.contexts:
            if self.context_service is None:
                raise ValueError("application context service is unavailable")
            result = self.context_service.verify_retained(deepcopy(reference))
            if (
                result.context_id != reference.context_id
                or hash_dt_context(result) != reference.artifact_hash
            ):
                raise ValueError("retained context identity mismatch")
            verify_state_binding(result.query.state, state)
            contexts.append(result)
        return SourceMaterial(
            schema_id="state_source_material", schema_version="1.0.0",
            selection=selection, policy=self.policy, evaluations=evaluations,
            sops=tuple(sops), contexts=tuple(contexts),
        )


    def definition(
        self, state: IncidentState, selected: SourceSelection,
    ) -> ToolDefinition:
        """Bind one actual tool to application-selected, exact current-State resources."""
        verify_state_binding(selected.state, state)

        async def prepare(context: RunContext, arguments: BaseModel) -> SourceMaterial:
            return await self.materialize(state, selected, context, arguments)

        return ToolDefinition(
            self.declaration,
            ToolContract(schema_id="state_source_selection", schema_version="1.0.0"),
            ToolContract(schema_id="state_source_material", schema_version="1.0.0"),
            SourceSelection, SourceMaterial, prepare,
        )
