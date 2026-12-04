"""Use the full raw evidence intake with separate procedure and Digital Twin readers."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel

from incident_platform.contracts.artifact_references import SopSourceRef
from incident_platform.contracts.raw_evidence import (
    RawEvidenceScope,
    raw_documents_equal,
    verify_raw_evidence,
)
from incident_platform.contracts.source_copy import copy_source_values
from incident_platform.contracts.source_operations import (
    CHECK_SOP,
    CHECK_SOP_MISSING,
    DIGITAL_TWIN_SOURCE_TOOL,
    READ_DIGITAL_TWIN,
    SOP_CHECK_TOOL,
    SOP_MISSING_FACTS_TOOL,
)
from incident_platform.digital_twin.query_model import MapIdentity
from incident_platform.digital_twin.raw_context import (
    RawContextQuery,
    RawContextService,
    RawContextSources,
    RawDtContext,
    RawDtContextRef,
    raw_context_reference,
)
from incident_platform.evidence.loader import dump_evidence
from incident_platform.inference.model import RunContext, SourceToolKind, ToolDeclaration
from incident_platform.output.check_output_references import CommonSources
from incident_platform.output.policy import ExecutionCounts
from incident_platform.output.reference_acceptance import CommonAcceptanceBinding
from incident_platform.output.reference_output import (
    RAW_EVIDENCE_SCOPE_BASIS,
    RawEvidenceScopeBasis,
)
from incident_platform.output.reference_output_context import CommonOutputContext
from incident_platform.sop.evaluation_sources import EvidenceSourceRef
from incident_platform.sop.raw_evaluation import (
    RawSopEvaluation,
    RawSopEvaluationRef,
    RawSopSources,
    RawSourceSelection,
    RawSourceService,
    raw_evaluation_reference,
)
from incident_platform.tools.application import ToolTurn
from incident_platform.tools.executor import ToolRegistry
from incident_platform.tools.model import TOOL_CALL_SUCCEEDED, ToolExecution
from incident_platform.tools.source_contracts import (
    SourceToolDataKind,
    SourceToolObservation,
    SourceToolSelection,
    source_tool_definition,
    source_tool_resource_kind,
)
from incident_platform.tools.source_documents import (
    SourceMaterial,
    SourceMaterialCopies,
)
from incident_platform.tools.source_settings import (
    DtToolSelector,
    SopToolSelector,
    SourceToolProfile,
)


@dataclass(frozen=True)
class RawSopResource:
    resource_id: str
    selection: RawSourceSelection


@dataclass(frozen=True)
class RawDtResource:
    resource_id: str
    query: RawContextQuery


class _ReadEvaluations:
    """Read the SOP bytes from the source used for the recorded tool reply."""

    def __init__(self, sources: RawSopSources, source_copies: SourceMaterialCopies) -> None:
        self.sources, self.source_copies = sources, source_copies
        self.evaluations: dict[str, bytes] = {}

    def sop_json(self, reference: SopSourceRef) -> bytes | None:
        expected = SopSourceRef.model_validate(copy_source_values(reference))
        raw = self.sources.sop_json(SopSourceRef.model_validate(copy_source_values(expected)))
        self.source_copies.record("sop_definition", expected, raw)
        return raw

    def evaluation_json(self, reference: RawSopEvaluationRef) -> bytes | None:
        return self.evaluations.get(reference.evaluation_id)


class _ReadContexts:
    def __init__(self, sources: RawContextSources, source_copies: SourceMaterialCopies) -> None:
        self.sources, self.source_copies = sources, source_copies
        self.contexts: dict[str, bytes] = {}

    def map_json(self, identity: MapIdentity) -> bytes | None:
        expected = MapIdentity.model_validate(copy_source_values(identity))
        raw = self.sources.map_json(MapIdentity.model_validate(copy_source_values(expected)))
        self.source_copies.record("building_map", expected, raw)
        return raw

    def context_json(self, reference: RawDtContextRef) -> bytes | None:
        return self.contexts.get(reference.context_id)


class RawToolApplication:
    """Concrete source consumer, with no IncidentState dependency or reconstruction.

    Model input only selects a declared resource identifier. Complete ordered raw
    scope, SOP selection and query permissions are installed application inputs.
    """

    def __init__(
        self, *, scope: RawEvidenceScope, sop_service: RawSourceService,
        context_service: RawContextService | None,
        sop_resources: tuple[RawSopResource, ...], dt_resources: tuple[RawDtResource, ...],
        acceptance: CommonAcceptanceBinding,
        new_id: Callable[[], str],
    ) -> None:
        self._new_id = new_id
        self._scope = RawEvidenceScope.model_validate(scope)
        self._evidence = sop_service.evidence
        self._material = SourceMaterialCopies()
        self._evaluation_reader = _ReadEvaluations(sop_service.sources, self._material)
        self._context_reader = _ReadContexts(context_service.sources, self._material) if context_service else None
        self._contexts = RawContextService(
            evidence=self._evidence, sources=self._context_reader, policy=context_service.policy,
            clock=context_service.clock, new_context_id=new_id, require_current_access=True,
        ) if context_service is not None and self._context_reader is not None else None
        self._service = RawSourceService(
            evidence=self._evidence, sources=self._evaluation_reader, contexts=self._contexts
        )
        self._sops = {
            r.resource_id: RawSourceSelection.model_validate(r.selection) for r in sop_resources
        }
        self._queries = {
            r.resource_id: RawContextQuery.model_validate(r.query) for r in dt_resources
        }
        if len(self._sops) != len(sop_resources) or len(self._queries) != len(dt_resources):
            raise ValueError("source resource IDs must be unique")
        for resource_id in (*self._sops, *self._queries):
            SourceToolSelection(resource_id=resource_id)
        if any(selection.scope != self._scope for selection in self._sops.values()):
            raise ValueError("SOP resource differs from complete raw selection")
        if any(query.scope != self._scope for query in self._queries.values()):
            raise ValueError("The Digital Twin resource does not match the selection for this evidence.")
        self._binding = CommonAcceptanceBinding(
            acceptance.bundle, acceptance.assessor_identity, acceptance.assessor,
            CommonSources(raw_evidence=self._evidence, raw_sop=self._service,
                          raw_context=self._contexts),
        ).checked()
        self._observations: dict[str, SourceToolObservation] = {}
        self._seen_source_ids: set[str] = set()
        self._evaluations: dict[str, RawSopEvaluationRef] = {}
        self._context_refs: dict[str, RawDtContextRef] = {}
        self._registry = ToolRegistry((
            source_tool_definition(SOP_CHECK_TOOL, self._evaluate),
            source_tool_definition(SOP_MISSING_FACTS_TOOL, self._missing),
            source_tool_definition(DIGITAL_TWIN_SOURCE_TOOL, self._retrieve),
        ))

    @property
    def source_material(self) -> tuple[SourceMaterial, ...]:
        return self._material.records

    def authorize(self, context: RunContext, tool: ToolDeclaration, arguments: BaseModel) -> bool:
        selected = SourceToolSelection.model_validate(arguments)
        kind = source_tool_resource_kind(tool.name)
        return (
            tool.source_kind is SourceToolKind.INCIDENT
            and context.state_version is None
            and (context.run_id, context.incident_id)
            == (self._scope.selection.run_id, self._scope.selection.incident_id)
            and (
                kind == "dt" and selected.resource_id in self._queries
                or kind == "sop" and selected.resource_id in self._sops
            )
        )

    async def _missing(self, context: RunContext, arguments: BaseModel) -> SourceToolObservation:
        return self._sop_observation(arguments, CHECK_SOP_MISSING)

    async def _evaluate(self, context: RunContext, arguments: BaseModel) -> SourceToolObservation:
        return self._sop_observation(arguments, CHECK_SOP)

    def _sop_observation(
        self, arguments: BaseModel, operation: Literal["sop_missing", "sop_evaluate"],
    ) -> SourceToolObservation:
        selected = SourceToolSelection.model_validate(arguments)
        resource = self._sops[selected.resource_id]
        # Include only actual independently verifiable contexts observed in this run.
        document = resource.model_dump(mode="json")
        document["contexts"] = [ref.model_dump(mode="json") for ref in self._context_refs.values()]
        evaluation = self._service.evaluate(
            self._new_id(), RawSourceSelection.model_validate(document)
        )
        observation = SourceToolObservation(
            schema_id=SourceToolDataKind.READ,
            resource_id=selected.resource_id, operation=operation, artifact=evaluation,
        )
        self._save_observation(evaluation.evaluation_id, observation)
        return observation

    async def _retrieve(self, context: RunContext, arguments: BaseModel) -> SourceToolObservation:
        if self._contexts is None:
            raise ValueError("The separate service for checking Digital Twin sources is unavailable.")
        selected = SourceToolSelection.model_validate(arguments)
        result = self._contexts.retrieve(self._queries[selected.resource_id])
        observation = SourceToolObservation(
            schema_id=SourceToolDataKind.READ,
            resource_id=selected.resource_id, operation=READ_DIGITAL_TWIN, artifact=result,
        )
        self._save_observation(result.context_id, observation)
        return observation

    def _save_observation(self, identity: str, observation: SourceToolObservation) -> None:
        if identity in self._seen_source_ids:
            raise ValueError("source observation identity cannot be reused")
        self._seen_source_ids.add(identity)
        self._observations[identity] = observation

    async def consume(self, execution: ToolExecution) -> None:
        if execution.status != TOOL_CALL_SUCCEEDED or not execution.handler_invoked:
            raise ValueError("only a successful observed source handler can be consumed")
        result = SourceToolObservation.model_validate(execution.result)
        artifact = result.artifact
        if not isinstance(artifact, RawSopEvaluation | RawDtContext):
            raise TypeError("State source artifact cannot enter raw execution")
        identity = artifact.evaluation_id if isinstance(artifact, RawSopEvaluation) else artifact.context_id
        original = self._observations.pop(identity, None)
        if original is None or original.model_dump_json() != result.model_dump_json():
            raise ValueError("tool result differs from the recorded source read")
        if isinstance(artifact, RawSopEvaluation):
            self._evaluation_reader.evaluations[identity] = artifact.model_dump_json().encode()
            self._evaluations[result.resource_id] = raw_evaluation_reference(artifact)
        else:
            # Save the context in the reader that checks it against the original bytes.
            reference = raw_context_reference(artifact)
            if self._contexts is None or self._context_reader is None:
                raise ValueError("The Digital Twin context reader is unavailable.")
            self._context_reader.contexts[identity] = artifact.model_dump_json().encode()
            self._contexts.check_saved_context(reference)
            self._context_refs[result.resource_id] = reference

    async def verify_replayed_observation(self, observation: SourceToolObservation) -> None:
        """Read-only source replay with original identity/time, never a model dispatch.

        An archived result is only a comparison target. The installed selector,
        evidence intake service and independent source reader produce the admitted value.
        """
        original = SourceToolObservation.model_validate(copy_source_values(observation))
        artifact = original.artifact
        if isinstance(artifact, RawSopEvaluation):
            if original.operation not in (CHECK_SOP, CHECK_SOP_MISSING):
                raise ValueError("raw SOP observation has another tool operation")
            resource = self._sops[original.resource_id]
            selection = resource.model_dump(mode="json")
            selection["contexts"] = [ref.model_dump(mode="json") for ref in self._context_refs.values()]
            generated: RawSopEvaluation | RawDtContext = self._service.evaluate(
                artifact.evaluation_id, RawSourceSelection.model_validate(selection)
            )
            identity = artifact.evaluation_id
        elif isinstance(artifact, RawDtContext):
            if original.operation != READ_DIGITAL_TWIN or self._contexts is None:
                raise ValueError("The Digital Twin observation has no matching source operation.")
            service = RawContextService(evidence=self._evidence, sources=self._contexts.sources,
                policy=self._contexts.policy, clock=lambda: artifact.retrieved_at,
                new_context_id=lambda: artifact.context_id)
            generated = service.retrieve(self._queries[original.resource_id])
            identity = artifact.context_id
        else:
            raise TypeError("State artifacts cannot enter raw source replay")
        expected = SourceToolObservation(schema_id=SourceToolDataKind.READ,
            resource_id=original.resource_id, operation=original.operation, artifact=generated)
        if not raw_documents_equal(expected, original):
            raise ValueError("historical source observation differs from independent source replay")
        self._save_observation(identity, expected)
        await self.consume(ToolExecution("source-replay", TOOL_CALL_SUCCEEDED, expected, None, True))

    async def prepare(self, counts: ExecutionCounts) -> ToolTurn:
        records = verify_raw_evidence(self._scope, self._evidence)
        if self._contexts is not None:
            for reference in tuple(self._context_refs.values()):
                self._contexts.check_current_context(reference)
        context = CommonOutputContext(
            schema_id="output_context",
            run_id=self._scope.selection.run_id, incident_id=self._scope.selection.incident_id,
            basis=RawEvidenceScopeBasis(kind=RAW_EVIDENCE_SCOPE_BASIS, scope=self._scope),
            evidence_sources=tuple(EvidenceSourceRef(
                schema_id=record.schema_id,
                run_id=self._scope.selection.run_id, evidence_id=record.evidence_id,
            ) for record in records),
            sop_evaluations=tuple(self._evaluations.values()),
            dt_contexts=tuple(self._context_refs.values()), counts=counts, bundle=self._binding.bundle,
        )
        return ToolTurn(
            {"normalized_evidence": [dump_evidence(r) for r in records],
             "source_resources": {"sop": list(self._sops), "dt": list(self._queries)},
             "output_context": context.model_dump(mode="json")},
            context, self._registry, self, self._binding, None,
            SourceToolProfile(sop=tuple(SopToolSelector(resource_id=key, sop=value.sop, step_ids=value.step_ids)
                for key, value in self._sops.items()), digital_twin=tuple(DtToolSelector(resource_id=key, query=value.query)
                for key, value in self._queries.items())),
        )
