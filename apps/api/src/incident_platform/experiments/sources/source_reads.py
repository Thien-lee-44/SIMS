"""Read sources for a run and record which facts the tools used."""

from collections.abc import Awaitable, Callable
from typing import Literal, Self

from pydantic import BaseModel, JsonValue, TypeAdapter, model_validator

from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.artifact_references import DtContextArtifactRef
from incident_platform.contracts.errors import NOT_AN_OBJECT
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.raw_evidence import (
    DIGITAL_TWIN_READS_DISABLED,
    SOURCE_BASIS_MISMATCH,
    SOURCE_EVIDENCE_MISMATCH,
    SOURCE_INPUT_KIND_MISMATCH,
    SOURCE_READ_NOT_SAVED,
    SOURCE_RECOVERY_MISMATCH,
    SOURCE_STATE_CHANGED,
    SOURCE_STATE_MISMATCH,
    Digest,
    RawEvidenceReader,
    RawEvidenceScope,
    RawRecord,
    RawSourceError,
    raw_documents_equal,
    raw_record_json_bytes,
    verify_raw_evidence,
)
from incident_platform.contracts.source_operations import (
    CHECK_SOP,
    CHECK_SOP_MISSING,
    DIGITAL_TWIN_SOURCE_TOOL,
    READ_DIGITAL_TWIN,
    SOP_CHECK_TOOL,
    SOP_MISSING_FACTS_TOOL,
)
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.digital_twin.context import hash_dt_context
from incident_platform.digital_twin.context_model import DtContext
from incident_platform.digital_twin.raw_context import (
    RawDtContext,
    RawDtContextRef,
    raw_context_reference,
)
from incident_platform.evidence.loader import dump_evidence
from incident_platform.evidence.model import AnyEvidenceRecord
from incident_platform.experiments.inputs.digital_twin_conditions import (
    DIGITAL_TWIN_OFF,
    DigitalTwinCondition,
)
from incident_platform.experiments.sources.case_sources import (
    CaseSources,
    CaseSourcesForEvidence,
    CaseSourcesForState,
)
from incident_platform.experiments.sources.ingestion import (
    CaseEvidenceIngestion,
    accepted_evidence_bytes,
)
from incident_platform.experiments.sources.source_log_ports import SourceReadLog
from incident_platform.inference.model import RunContext, SourceToolKind, ToolDeclaration
from incident_platform.output.full_model import StateOutputBasis
from incident_platform.output.reference_output import (
    RAW_EVIDENCE_SCOPE_BASIS,
    CommonBasis,
    RawEvidenceScopeBasis,
)
from incident_platform.persistence.errors import (
    SOURCE_EVIDENCE_CHANGED,
    SOURCE_READ_ALREADY_DELIVERED,
)
from incident_platform.persistence.state_store import PostgresStore
from incident_platform.sop.evaluation_sources import EvidenceSourceRef
from incident_platform.sop.location_definition import CaseProcedureRef
from incident_platform.sop.location_evaluation_io import case_evaluation_reference
from incident_platform.sop.location_models import (
    RawCaseContextClaim,
    RawCaseEvaluationRef,
    RawCaseSopEvaluation,
    RawCaseSourceSelection,
    StateCaseContextClaim,
    StateCaseEvaluationRef,
    StateCaseSopEvaluation,
    StateCaseSourceSelection,
)
from incident_platform.state.binding import StateBinding, bind_incident_state
from incident_platform.state.json_bytes import incident_state_json_bytes
from incident_platform.state.model import IncidentState
from incident_platform.tools.executor import ToolRegistry
from incident_platform.tools.model import TOOL_CALL_SUCCEEDED, ToolExecution
from incident_platform.tools.source_contracts import (
    CaseSourceToolObservation,
    SourceToolDataKind,
    SourceToolSelection,
    case_source_tool_definition,
    source_tool_operation,
)
from incident_platform.tools.source_settings import (
    DtToolSelector,
    SopSourceToolChoice,
    SourceToolSettings,
)

EvaluationReference = RawCaseEvaluationRef | StateCaseEvaluationRef
ContextReference = RawDtContextRef | DtContextArtifactRef
ReadArtifact = RawCaseSopEvaluation | StateCaseSopEvaluation | RawDtContext | DtContext
PreparedSources = CaseSourcesForEvidence | CaseSourcesForState
CurrentRead = Callable[[], Awaitable[tuple[tuple[AnyEvidenceRecord, ...], IncidentState | None]]]


class _UniqueIds:
    def __init__(self, source: Callable[[], str]) -> None:
        self._source = source
        self._seen: set[str] = set()

    def __call__(self) -> str:
        value = TypeAdapter(StableId).validate_python(self._source())
        if value in self._seen:
            raise RawSourceError("SOURCE_READ_ID_REUSED", "source observation identity cannot be reused")
        self._seen.add(value)
        return value

    def add_saved_ids(self, values: tuple[str, ...]) -> None:
        if len(set(values)) != len(values) or self._seen.intersection(values):
            raise RawSourceError("SOURCE_READ_ID_REUSED", "saved source identities collide")
        self._seen.update(values)


def _state_map_reference(artifact: DtContext) -> DtContextArtifactRef:
    return DtContextArtifactRef(schema_id="dt_context",
                                context_id=artifact.context_id, artifact_hash=hash_dt_context(artifact))


class CaseSourceRead(RawRecord):
    """Record the source, run and state of a read."""

    schema_id: Literal["case_source_read"]
    receipt_id: StableId
    context: RunContext
    basis: CommonBasis
    case_id: StableId
    source_profile_sha256: Digest
    dt_mode: DigitalTwinCondition
    observation: CaseSourceToolObservation

    @model_validator(mode="after")
    def _scope(self) -> Self:
        artifact = self.observation.artifact
        expected: tuple[str, str, int | None]
        if isinstance(self.basis, RawEvidenceScopeBasis):
            key = self.basis.scope.selection
            expected = key.run_id, key.incident_id, None
            actual_scope = (artifact.selection.scope if isinstance(artifact, RawCaseSopEvaluation)
                            else artifact.request.scope if isinstance(artifact, RawDtContext) else None)
            if actual_scope is None or not raw_documents_equal(actual_scope, self.basis.scope):
                raise ValueError("read receipt differs from original raw scope")
        else:
            state = self.basis.state
            expected = state.run_id, state.incident_id, state.state_version
            actual_state = (artifact.selection.state if isinstance(artifact, StateCaseSopEvaluation)
                            else artifact.query.state if isinstance(artifact, DtContext) else None)
            if actual_state is None or not raw_documents_equal(actual_state, state):
                raise ValueError("read receipt differs from original State basis")
        if (self.context.run_id, self.context.incident_id, self.context.state_version) != expected:
            raise ValueError("read receipt context differs from original basis")
        if self.dt_mode == DIGITAL_TWIN_OFF and (isinstance(artifact, RawDtContext | DtContext)
                                      or artifact.selection.contexts):
            raise ValueError("The receipt cannot include Digital Twin observations when Digital Twin is off.")
        return self


def load_case_source_read(raw: str | bytes) -> CaseSourceRead:
    """Check the exact source record bytes without changing the installed store."""
    document = strict_json_loads(raw)
    if not isinstance(document, dict):
        raise RawSourceError(NOT_AN_OBJECT, "source read receipt must be an object")
    return CaseSourceRead.model_validate(document)


def _reference(artifact: ReadArtifact) -> EvaluationReference | ContextReference:
    if isinstance(artifact, RawCaseSopEvaluation | StateCaseSopEvaluation):
        return case_evaluation_reference(artifact)
    if isinstance(artifact, RawDtContext):
        return raw_context_reference(artifact)
    return _state_map_reference(artifact)


def build_case_read_settings(binding: CaseSources) -> SourceToolSettings:
    """Pure pinned resource inventory; grants no ingestion or read authority."""
    binding._recheck()
    return SourceToolSettings(
        sop=(SopSourceToolChoice(resource_id="sop-main", sop=binding.sop, step_ids=binding.step_ids),),
        digital_twin=tuple(DtToolSelector(resource_id=f"dt-location-{index}", query=query)
                          for index, query in enumerate(binding.available_queries)),
    )


class CaseSourceReader:
    """Read sources and save proof for the current input or state.

    Receipts can be exported for audit. Reading them back cannot update this
    reader or grant permission for a new read. A new state revision requires a new
    reader using the original intake record and current state store.
    """

    def __init__(self, *, binding: CaseSources, context: RunContext,
                 prepared: PreparedSources, current_read: CurrentRead,
                 records: tuple[AnyEvidenceRecord, ...], new_id: Callable[[], str],
                 checkpoint: SourceReadLog | None = None) -> None:
        self.binding = binding
        self.context = RunContext.model_validate(context)
        self._prepared, self._current_read, self._new_id = prepared, current_read, new_id
        self._checkpoint = checkpoint
        self._basis: CommonBasis = (RawEvidenceScopeBasis(kind=RAW_EVIDENCE_SCOPE_BASIS, scope=prepared.selection.scope)
                                   if isinstance(prepared, CaseSourcesForEvidence)
                                   else StateOutputBasis(kind="state", state=prepared.selection.state))
        self._records = records
        self._receipts: dict[str, CaseSourceRead] = {}
        self._delivered: list[str] = []
        self._queries = {f"dt-location-{index}": query for index, query in enumerate(prepared.queries)}

    @property
    def registry(self) -> ToolRegistry:
        # Each handler already holds this reader. Keep the registry with its caller
        # so the reader can be freed after the last handler is released.
        return ToolRegistry((
            case_source_tool_definition(SOP_CHECK_TOOL, self._evaluate),
            case_source_tool_definition(SOP_MISSING_FACTS_TOOL, self._missing),
            case_source_tool_definition(DIGITAL_TWIN_SOURCE_TOOL, self._retrieve),
        ))

    @property
    def basis(self) -> CommonBasis:
        return type(self._basis).model_validate(self._basis.model_dump(mode="json"))

    @property
    def evidence_sources(self) -> tuple[EvidenceSourceRef, ...]:
        return tuple(EvidenceSourceRef(schema_id=record.schema_id,
                                      run_id=self.context.run_id, evidence_id=record.evidence_id)
                     for record in self._records)

    @property
    def source_profile(self) -> SourceToolSettings:
        return build_case_read_settings(self.binding)

    @property
    def source_receipts(self) -> tuple[CaseSourceRead, ...]:
        return tuple(CaseSourceRead.model_validate(receipt) for receipt in self._receipts.values())

    @property
    def delivered_receipt_ids(self) -> tuple[str, ...]:
        return tuple(self._delivered)

    @property
    def evaluations(self) -> tuple[EvaluationReference, ...]:
        return tuple(case_evaluation_reference(artifact) for key in self._delivered
                     if isinstance(artifact := self._receipts[key].observation.artifact, RawCaseSopEvaluation | StateCaseSopEvaluation))

    @property
    def context_references(self) -> tuple[ContextReference, ...]:
        refs: list[ContextReference] = []
        for key in self._delivered:
            artifact = self._receipts[key].observation.artifact
            reference = _reference(artifact)
            if isinstance(reference, RawDtContextRef | DtContextArtifactRef):
                refs.append(reference)
        return tuple(refs)

    async def _check(self) -> tuple[tuple[AnyEvidenceRecord, ...], IncidentState | None]:
        self.binding._recheck()
        if self._checkpoint is not None:
            self._checkpoint.verify_current()
        records, state = await self._current_read()
        self.binding._recheck()
        if self._checkpoint is not None:
            self._checkpoint.verify_current()
        if tuple(write_stable_json(dump_evidence(record)) for record in records) != tuple(
            write_stable_json(dump_evidence(record)) for record in self._records
        ):
            raise RawSourceError(SOURCE_EVIDENCE_CHANGED, "original case evidence changed")
        if isinstance(self._basis, StateOutputBasis):
            if state is None or not raw_documents_equal(bind_incident_state(state), self._basis.state):
                raise RawSourceError(SOURCE_STATE_CHANGED, "source read requires its exact current State basis")
        elif state is not None:
            raise RawSourceError("RAW_EVIDENCE_CANNOT_READ_STATE", "raw sources cannot obtain State")
        return records, state

    async def verify_basis(self, basis: CommonBasis, evidence_sources: tuple[EvidenceSourceRef, ...]) -> tuple[AnyEvidenceRecord, ...]:
        if not raw_documents_equal(basis, self._basis) or tuple(
            raw_record_json_bytes(ref) for ref in evidence_sources
        ) != tuple(raw_record_json_bytes(ref) for ref in self.evidence_sources):
            raise RawSourceError(SOURCE_BASIS_MISMATCH, "the result refers to different input evidence")
        records, _ = await self._check()
        return records

    async def verified_state(self, binding: StateBinding) -> IncidentState:
        if not isinstance(self._basis, StateOutputBasis) or not raw_documents_equal(binding, self._basis.state):
            raise RawSourceError(SOURCE_STATE_MISMATCH, "The incident state is outside the scope of this source reader.")
        _, state = await self._check()
        assert state is not None
        return IncidentState.model_validate(state)

    def sop_json(self, reference: CaseProcedureRef) -> bytes | None:
        self.binding._recheck()
        return self._prepared.sources.sop_json(reference)

    def authorize(self, context: RunContext, tool: ToolDeclaration, arguments: BaseModel) -> bool:
        selection = SourceToolSelection.model_validate(arguments)
        # The central executor binds the actual role and allowed tools. Roles
        # share observations only within the installed original trace and basis.
        return ((context.run_id, context.trace_id, context.incident_id, context.state_version)
                == (self.context.run_id, self.context.trace_id, self.context.incident_id, self.context.state_version)
                and tool.source_kind is SourceToolKind.CASE
                and ((tool.name == DIGITAL_TWIN_SOURCE_TOOL and selection.resource_id in self._queries)
                     or (tool.name in (SOP_CHECK_TOOL, SOP_MISSING_FACTS_TOOL) and selection.resource_id == "sop-main")))

    def _admit(self, context: RunContext, arguments: BaseModel, operation: str) -> SourceToolSelection:
        if not self.authorize(context, ToolDeclaration(name=operation, source_kind=SourceToolKind.CASE), arguments):
            raise RawSourceError("SOURCE_READ_DENIED", "read differs from installed run, basis or resource")
        return SourceToolSelection.model_validate(arguments)

    def _reserve_read(self, context: RunContext, resource_id: str, operation: str) -> str:
        identity = self._new_id()
        if self._checkpoint is not None:
            self._checkpoint.reserve_read(identity, context, self._basis, resource_id, operation)
        return identity

    def _record_read(self, receipt_id: str, context: RunContext, resource_id: str, operation: str, artifact: ReadArtifact) -> CaseSourceToolObservation:
        selected = source_tool_operation(operation)
        assert selected is not None
        observation = CaseSourceToolObservation(schema_id=SourceToolDataKind.CASE_READ,
                                              resource_id=resource_id, operation=selected, artifact=artifact)
        receipt = CaseSourceRead(schema_id="case_source_read",
            receipt_id=receipt_id, context=context, basis=self._basis, case_id=self.binding.case_id,
            source_profile_sha256=self.binding.source_profile_sha256, dt_mode=self.binding.dt_mode,
            observation=observation)
        if receipt.receipt_id in self._receipts or any(
            raw_documents_equal(_reference(item.observation.artifact), _reference(artifact)) for item in self._receipts.values()
        ):
            raise RawSourceError("SOURCE_READ_ID_REUSED", "original read identity cannot be reused")
        if self._checkpoint is not None:
            self._checkpoint.record_read(receipt)
        self._receipts[receipt.receipt_id] = receipt
        return observation

    async def _evaluate(self, context: RunContext, arguments: BaseModel) -> CaseSourceToolObservation:
        return await self._sop(context, arguments, SOP_CHECK_TOOL)

    async def _missing(self, context: RunContext, arguments: BaseModel) -> CaseSourceToolObservation:
        return await self._sop(context, arguments, SOP_MISSING_FACTS_TOOL)

    async def _sop(self, context: RunContext, arguments: BaseModel, operation: str) -> CaseSourceToolObservation:
        selected = self._admit(context, arguments, operation)
        receipt_id = self._reserve_read(context, selected.resource_id, operation)
        await self._check()
        prepared = self._prepared
        artifacts = [self._receipts[key].observation.artifact for key in self._delivered]
        if isinstance(prepared, CaseSourcesForEvidence):
            claims = tuple(RawCaseContextClaim(context=raw_context_reference(value), query=value.request.query)
                           for value in artifacts if isinstance(value, RawDtContext))
            selection = RawCaseSourceSelection.model_validate(prepared.selection.model_dump() | {"contexts": claims})
            result: ReadArtifact = prepared.service.evaluate(self._new_id(), selection)
        else:
            state_claims = tuple(StateCaseContextClaim(context=_state_map_reference(value), query=value.query.to_graph_query())
                                 for value in artifacts if isinstance(value, DtContext))
            state_selection = StateCaseSourceSelection.model_validate(prepared.selection.model_dump() | {"contexts": state_claims})
            result = prepared.service.evaluate(self._new_id(), state_selection)
        await self._check()
        return self._record_read(receipt_id, context, selected.resource_id, operation, result)

    async def _retrieve(self, context: RunContext, arguments: BaseModel) -> CaseSourceToolObservation:
        selected = self._admit(context, arguments, DIGITAL_TWIN_SOURCE_TOOL)
        receipt_id = self._reserve_read(context, selected.resource_id, DIGITAL_TWIN_SOURCE_TOOL)
        await self._check()
        prepared = self._prepared
        if prepared.contexts is None:
            raise RawSourceError(DIGITAL_TWIN_READS_DISABLED, "Digital Twin reads are disabled for this condition")
        index = tuple(self._queries).index(selected.resource_id)
        if isinstance(prepared, CaseSourcesForEvidence):
            assert prepared.contexts is not None
            result: RawDtContext | DtContext = prepared.contexts.retrieve(prepared.queries[index])
            if not isinstance(result, RawDtContext):
                raise TypeError("raw observation requires raw context")
            prepared.sources.save_raw_context(result)
        else:
            assert prepared.contexts is not None
            result = prepared.contexts.retrieve(prepared.queries[index])
            if not isinstance(result, DtContext):
                raise TypeError("State observation requires State context")
            prepared.sources.save_state_context(result)
        await self._check()
        return self._record_read(receipt_id, context, selected.resource_id, DIGITAL_TWIN_SOURCE_TOOL, result)

    async def consume(self, execution: ToolExecution) -> None:
        if execution.status != TOOL_CALL_SUCCEEDED or not execution.handler_invoked:
            raise RawSourceError("SOURCE_READ_NOT_READY", "only an original successful read may be delivered")
        value = CaseSourceToolObservation.model_validate(execution.result)
        matched = [key for key, receipt in self._receipts.items() if raw_documents_equal(receipt.observation, value)]
        if len(matched) != 1 or matched[0] in self._delivered:
            raise RawSourceError(SOURCE_READ_NOT_SAVED, "this source reply has no saved read waiting for delivery")
        await self._check()
        if matched[0] in self._delivered:
            raise RawSourceError(SOURCE_READ_ALREADY_DELIVERED, "this source reply was already delivered")
        if self._checkpoint is not None:
            self._checkpoint.deliver_read(matched[0], execution.action_id)
        self._delivered.append(matched[0])

    def _find_read_sent_to_model(self, reference: EvaluationReference | ContextReference) -> CaseSourceRead:
        for key in self._delivered:
            receipt = self._receipts[key]
            if raw_documents_equal(_reference(receipt.observation.artifact), reference):
                return receipt
        raise RawSourceError(SOURCE_READ_NOT_SAVED, "no saved read sent to the model matches this reference")

    def evaluation_json(self, reference: EvaluationReference) -> bytes | None:
        return self._find_read_sent_to_model(reference).observation.artifact.model_dump_json().encode()

    async def verify_evaluation(self, reference: EvaluationReference) -> RawCaseSopEvaluation | StateCaseSopEvaluation:
        self._find_read_sent_to_model(reference)
        await self._check()
        prepared = self._prepared
        if isinstance(prepared, CaseSourcesForEvidence) and isinstance(reference, RawCaseEvaluationRef):
            result: RawCaseSopEvaluation | StateCaseSopEvaluation = prepared.service.check_saved_context(reference, self)
        elif isinstance(prepared, CaseSourcesForState) and isinstance(reference, StateCaseEvaluationRef):
            result = prepared.service.check_saved_context(reference, self)
        else:
            raise RawSourceError(SOURCE_INPUT_KIND_MISMATCH, "evaluation belongs to another representation")
        await self._check()
        return result

    async def verify_context(self, reference: ContextReference) -> RawDtContext | DtContext:
        self._find_read_sent_to_model(reference)
        await self._check()
        prepared = self._prepared
        if prepared.contexts is None:
            raise RawSourceError(DIGITAL_TWIN_READS_DISABLED, "Digital Twin read is unavailable")
        if isinstance(prepared, CaseSourcesForEvidence) and isinstance(reference, RawDtContextRef):
            assert prepared.contexts is not None
            result: RawDtContext | DtContext = prepared.contexts.check_current_context(reference)
        elif isinstance(prepared, CaseSourcesForState) and isinstance(reference, DtContextArtifactRef):
            assert prepared.contexts is not None
            result = prepared.contexts.check_current_context(reference)
        else:
            raise RawSourceError(SOURCE_INPUT_KIND_MISMATCH, "context belongs to another representation")
        await self._check()
        return result

    async def verify_receipt(self, receipt_id: str) -> CaseSourceRead:
        if receipt_id not in self._delivered:
            raise RawSourceError(SOURCE_READ_NOT_SAVED, "This source reader did not issue the read record.")
        receipt = self._receipts[receipt_id]
        reference = _reference(receipt.observation.artifact)
        if isinstance(reference, RawCaseEvaluationRef | StateCaseEvaluationRef):
            await self.verify_evaluation(reference)
        else:
            await self.verify_context(reference)
        return CaseSourceRead.model_validate(receipt)

    async def _restore_saved_reads(self, receipts: tuple[CaseSourceRead, ...]) -> None:
        """Load the saved history from the private source store.

        Check permission again for the saved Digital Twin searches under the installed policy and reverify
        their saved proofs. This does not retrieve a new context or issue a
        new source read. The caller still needs the original evidence or state store.
        """
        if self._receipts or self._delivered or not isinstance(self._new_id, _UniqueIds):
            raise RawSourceError(SOURCE_RECOVERY_MISMATCH, "The source reader already has saved read records.")
        identities = tuple(value for receipt in receipts for value in (
            receipt.receipt_id,
            receipt.observation.artifact.evaluation_id if isinstance(
                receipt.observation.artifact, RawCaseSopEvaluation | StateCaseSopEvaluation
            ) else receipt.observation.artifact.context_id,
        ))
        self._new_id.add_saved_ids(identities)
        await self._check()
        for receipt in receipts:
            context = receipt.context
            if ((context.run_id, context.trace_id, context.incident_id, context.state_version)
                    != (self.context.run_id, self.context.trace_id, self.context.incident_id, self.context.state_version)
                    or receipt.case_id != self.binding.case_id or receipt.dt_mode != self.binding.dt_mode
                    or receipt.source_profile_sha256 != self.binding.source_profile_sha256
                    or not raw_documents_equal(receipt.basis, self._basis)):
                raise RawSourceError(SOURCE_RECOVERY_MISMATCH, "The saved read differs from the installed reader's record.")
            observation, prepared = receipt.observation, self._prepared
            artifact = observation.artifact
            if isinstance(artifact, RawDtContext | DtContext):
                if observation.operation != READ_DIGITAL_TWIN or observation.resource_id not in self._queries:
                    raise RawSourceError(SOURCE_RECOVERY_MISMATCH, "saved Digital Twin resource is not installed")
                index = tuple(self._queries).index(observation.resource_id)
                if isinstance(prepared, CaseSourcesForEvidence) and isinstance(artifact, RawDtContext):
                    if prepared.contexts is None or not raw_documents_equal(artifact.request, prepared.queries[index]):
                        raise RawSourceError(SOURCE_RECOVERY_MISMATCH, "saved raw query is not installed")
                    if prepared.contexts.policy.authorize(artifact.request) is None:
                        raise RawSourceError("SOURCE_READ_DENIED", "current source policy denied recovery")
                    prepared.sources.save_raw_context(artifact)
                    prepared.contexts.check_current_context(raw_context_reference(artifact))
                elif isinstance(prepared, CaseSourcesForState) and isinstance(artifact, DtContext):
                    if prepared.contexts is None or not raw_documents_equal(artifact.query, prepared.queries[index]):
                        raise RawSourceError(SOURCE_RECOVERY_MISMATCH, "saved State query is not installed")
                    prepared.contexts.check_current_access(artifact.query)
                    prepared.sources.save_state_context(artifact)
                    prepared.contexts.check_current_context(_state_map_reference(artifact))
                else:
                    raise RawSourceError(SOURCE_RECOVERY_MISMATCH, "saved representation differs")
            else:
                if observation.resource_id != "sop-main" or observation.operation not in (CHECK_SOP, CHECK_SOP_MISSING):
                    raise RawSourceError(SOURCE_RECOVERY_MISMATCH, "saved SOP resource is not installed")
                expected_claims: tuple[RawCaseContextClaim, ...] | tuple[StateCaseContextClaim, ...]
                if isinstance(prepared, CaseSourcesForEvidence):
                    expected_claims = tuple(RawCaseContextClaim(context=raw_context_reference(value), query=value.request.query)
                        for key in self._delivered if isinstance(value := self._receipts[key].observation.artifact, RawDtContext))
                else:
                    expected_claims = tuple(StateCaseContextClaim(context=_state_map_reference(value), query=value.query.to_graph_query())
                        for key in self._delivered if isinstance(value := self._receipts[key].observation.artifact, DtContext))
                expected = prepared.selection.model_dump(mode="json") | {"contexts": [claim.model_dump(mode="json") for claim in expected_claims]}
                if raw_record_json_bytes(artifact.selection) != write_stable_json(expected):
                    raise RawSourceError(SOURCE_RECOVERY_MISMATCH, "saved SOP selection differs from original delivered sources")
            self._receipts[receipt.receipt_id] = receipt
            self._delivered.append(receipt.receipt_id)
            await self.verify_receipt(receipt.receipt_id)
        await self._check()

    async def reasoning_input(self) -> dict[str, JsonValue]:
        records, state = await self._check()
        document: dict[str, object] = {"source_resources": {"sop": ["sop-main"], "dt": list(self._queries)}}
        if state is None:
            document["normalized_evidence"] = [dump_evidence(record) for record in records]
        else:
            document["incident_state"] = state.model_dump(mode="json")
        return TypeAdapter(dict[str, JsonValue]).validate_python(document)


def _installed_ingestion(binding: CaseSources, context: RunContext, ingestion: CaseEvidenceIngestion) -> None:
    binding._recheck()
    ingestion.require_complete()
    if binding != ingestion.binding or (context.run_id, context.incident_id) != (
        ingestion.context.run_id, ingestion.context.incident_id,
    ):
        raise RawSourceError("SOURCE_RUN_MISMATCH", "The source reader does not match the reports received for the case.")


async def install_raw_observed_sources(
    *, binding: CaseSources, context: RunContext, ingestion: CaseEvidenceIngestion,
    evidence: RawEvidenceReader, scope: RawEvidenceScope, new_id: Callable[[], str],
    checkpoint: SourceReadLog | None = None,
) -> CaseSourceReader:
    if context.state_version is not None or (scope.selection.run_id, scope.selection.incident_id) != (
        context.run_id, context.incident_id,
    ):
        raise RawSourceError("SOURCE_RUN_MISMATCH", "raw source selection differs from runtime")

    async def current() -> tuple[tuple[AnyEvidenceRecord, ...], IncidentState | None]:
        _installed_ingestion(binding, context, ingestion)
        records = verify_raw_evidence(scope, evidence)
        if tuple(write_stable_json(dump_evidence(record)) for record in records) != tuple(
            write_stable_json(dump_evidence(item.record)) for item in ingestion.expected_evidence
        ):
            raise RawSourceError(SOURCE_EVIDENCE_MISMATCH, "accepted raw evidence differs from acknowledged case deliveries")
        return records, None

    records, _ = await current()
    new_unique_id = _UniqueIds(new_id)
    prepared = binding.prepare_raw(evidence=evidence, scope=scope, new_context_id=new_unique_id)
    return CaseSourceReader(binding=binding, context=context, prepared=prepared,
                               current_read=current, records=records, new_id=new_unique_id, checkpoint=checkpoint)


async def install_state_observed_sources(
    *, binding: CaseSources, context: RunContext, ingestion: CaseEvidenceIngestion,
    store: PostgresStore, new_id: Callable[[], str], checkpoint: SourceReadLog | None = None,
) -> CaseSourceReader:
    return await _install_state_observed_sources(binding=binding, context=context, ingestion=ingestion,
        store=store, new_id=new_id, checkpoint=checkpoint, historical_basis=None)


async def _install_state_observed_sources(
    *, binding: CaseSources, context: RunContext, ingestion: CaseEvidenceIngestion,
    store: PostgresStore, new_id: Callable[[], str], checkpoint: SourceReadLog | None,
    historical_basis: StateBinding | None,
) -> CaseSourceReader:
    """Historical branch is private receipt verification, never runtime installation."""
    async def original_state() -> IncidentState | None:
        return (await store.state_at(historical_basis) if historical_basis is not None
                else await store.current_state(context.run_id, context.incident_id))

    async def current() -> tuple[tuple[AnyEvidenceRecord, ...], IncidentState | None]:
        _installed_ingestion(binding, context, ingestion)
        state = await original_state()
        if state is None or state.state_version != context.state_version:
            raise RawSourceError(SOURCE_STATE_MISMATCH, "The state store did not return the incident state revision needed for this source read.")
        if historical_basis is not None and not raw_documents_equal(bind_incident_state(state), historical_basis):
            raise RawSourceError(SOURCE_STATE_MISMATCH, "The saved state differs from the state used for the source read.")
        expected = ingestion.expected_evidence
        if {(ref.run_id, ref.evidence_id) for ref in state.evidence_refs} != {
            (item.delivery.run_id, item.record.evidence_id) for item in expected
        }:
            raise RawSourceError(SOURCE_EVIDENCE_MISMATCH, "State evidence differs from acknowledged case deliveries")
        records = []
        originals = await store.evidence_many(context.run_id, tuple(item.record.evidence_id for item in expected))
        for item, actual in zip(expected, originals, strict=True):
            if actual is None or accepted_evidence_bytes(actual) != accepted_evidence_bytes(item):
                raise RawSourceError(SOURCE_EVIDENCE_MISMATCH, "accepted evidence differs from original ingestion")
            records.append(actual.record)
        latest = await original_state()
        if latest is None or not raw_documents_equal(bind_incident_state(latest), bind_incident_state(state)):
            raise RawSourceError(SOURCE_STATE_CHANGED, "State changed while sources were read")
        return tuple(records), state

    records, state = await current()
    assert state is not None
    new_unique_id = _UniqueIds(new_id)
    prepared = binding.prepare_state(state=bind_incident_state(state), state_bytes=incident_state_json_bytes(state),
        evidence={(context.run_id, record.evidence_id): write_stable_json(dump_evidence(record)) for record in records},
        new_context_id=new_unique_id)
    return CaseSourceReader(binding=binding, context=context, prepared=prepared,
                               current_read=current, records=records, new_id=new_unique_id, checkpoint=checkpoint)
