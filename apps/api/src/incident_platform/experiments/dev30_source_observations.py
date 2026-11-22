"""Owned observation-only DEV30 reads; no State command or v1 receipt reuse."""

from collections.abc import Awaitable, Callable
from typing import Literal, Self

import rfc8785
from pydantic import BaseModel, JsonValue, TypeAdapter, model_validator

from incident_platform.contracts.artifact_references import DtContextArtifactRef
from incident_platform.contracts.envelope import check_envelope
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.raw_evidence import (
    Digest,
    RawEvidenceOwner,
    RawEvidenceScope,
    RawRecord,
    RawSourceError,
    canonical_raw_document,
    raw_documents_equal,
    verify_raw_evidence,
)
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.digital_twin.context import hash_dt_context
from incident_platform.digital_twin.context_model import DtContext
from incident_platform.digital_twin.raw_context import RawDtContext, RawDtContextRef, raw_context_reference
from incident_platform.evidence.loader import dump_evidence
from incident_platform.evidence.model import AnyEvidenceRecord
from incident_platform.experiments.dev30_source_binding import (
    Dev30SourceBinding,
    PreparedDev30RawSources,
    PreparedDev30StateSources,
)
from incident_platform.experiments.dev30_source_ingestion import Dev30CaseIngestion, accepted_evidence_bytes
from incident_platform.experiments.dev30_source_journal import SourceReadJournal
from incident_platform.experiments.source_tool_model import (
    SourceToolObservationV2,
    SourceToolSelection,
    source_tool_definition_v2,
    source_tool_operation,
)
from incident_platform.experiments.source_tool_profile import DtToolSelector, SopToolSelectorV2, SourceToolProfileV2
from incident_platform.inference.model import RunContext, ToolDeclaration
from incident_platform.output.common_model import BoundRawBasis, CommonBasis
from incident_platform.output.full_model import StateOutputBasis
from incident_platform.persistence.store import PostgresStore
from incident_platform.sop.evaluation_sources import EvidenceSourceRef
from incident_platform.sop.location_definition import SopSourceRefV2
from incident_platform.sop.location_io import evaluation_reference_v2
from incident_platform.sop.location_models import (
    EvaluationRefV2,
    RawContextClaimV2,
    RawEvaluationRefV2,
    RawSopEvaluationV2,
    RawSourceSelectionV2,
    SopEvaluationV2,
    StateContextClaimV2,
    StateSourceSelectionV2,
)
from incident_platform.state.binding import StateBinding, bind_incident_state
from incident_platform.state.canonical import canonical_incident_state_bytes
from incident_platform.state.model import IncidentState
from incident_platform.tools.executor import ToolRegistry
from incident_platform.tools.model import ToolExecution

EvaluationReference = RawEvaluationRefV2 | EvaluationRefV2
ContextReference = RawDtContextRef | DtContextArtifactRef
ReadArtifact = RawSopEvaluationV2 | SopEvaluationV2 | RawDtContext | DtContext
PreparedSources = PreparedDev30RawSources | PreparedDev30StateSources
CurrentRead = Callable[[], Awaitable[tuple[tuple[AnyEvidenceRecord, ...], IncidentState | None]]]


class _UniqueIds:
    def __init__(self, source: Callable[[], str]) -> None:
        self._source = source
        self._seen: set[str] = set()

    def __call__(self) -> str:
        value = TypeAdapter(StableId).validate_python(self._source())
        if value in self._seen:
            raise RawSourceError("DEV30_READ_ID_COLLISION", "source observation identity cannot be reused")
        self._seen.add(value)
        return value

    def retain_existing(self, values: tuple[str, ...]) -> None:
        if len(set(values)) != len(values) or self._seen.intersection(values):
            raise RawSourceError("DEV30_READ_ID_COLLISION", "retained source identities collide")
        self._seen.update(values)


def _state_context_reference(artifact: DtContext) -> DtContextArtifactRef:
    return DtContextArtifactRef(schema_id="dt_context", schema_version="1.0.0",
                                context_id=artifact.context_id, artifact_hash=hash_dt_context(artifact))


class Dev30SourceReadReceipt(RawRecord):
    """Original application-owned read receipt; never a canonical State commit."""

    schema_id: Literal["dev30_source_read_receipt"]
    schema_version: Literal["1.0.0"]
    receipt_id: StableId
    context: RunContext
    basis: CommonBasis
    case_id: StableId
    source_profile_sha256: Digest
    dt_mode: Literal["on", "off"]
    observation: SourceToolObservationV2

    @model_validator(mode="after")
    def _scope(self) -> Self:
        artifact = self.observation.artifact
        expected: tuple[str, str, int | None]
        if isinstance(self.basis, BoundRawBasis):
            key = self.basis.scope.selection
            expected = key.run_id, key.incident_id, None
            actual_scope = (artifact.selection.scope if isinstance(artifact, RawSopEvaluationV2)
                            else artifact.request.scope if isinstance(artifact, RawDtContext) else None)
            if actual_scope is None or not raw_documents_equal(actual_scope, self.basis.scope):
                raise ValueError("read receipt differs from original raw scope")
        else:
            state = self.basis.state
            expected = state.run_id, state.incident_id, state.state_version
            actual_state = (artifact.selection.state if isinstance(artifact, SopEvaluationV2)
                            else artifact.query.state if isinstance(artifact, DtContext) else None)
            if actual_state is None or not raw_documents_equal(actual_state, state):
                raise ValueError("read receipt differs from original State basis")
        if (self.context.run_id, self.context.incident_id, self.context.state_version) != expected:
            raise ValueError("read receipt context differs from original basis")
        if self.dt_mode == "off" and (isinstance(artifact, RawDtContext | DtContext)
                                      or artifact.selection.contexts):
            raise ValueError("DT-off receipt cannot include DT observations")
        return self


def load_dev30_source_read_receipt(raw: str | bytes) -> Dev30SourceReadReceipt:
    """Exact inspection reader; parsed bytes never populate an installed owner."""
    document = strict_json_loads(raw)
    if not isinstance(document, dict):
        raise RawSourceError("NOT_AN_OBJECT", "source read receipt must be an object")
    check_envelope(document, "dev30_source_read_receipt", frozenset({"1.0.0"}))
    return Dev30SourceReadReceipt.model_validate(document)


def _reference(artifact: ReadArtifact) -> EvaluationReference | ContextReference:
    if isinstance(artifact, RawSopEvaluationV2 | SopEvaluationV2):
        return evaluation_reference_v2(artifact)
    if isinstance(artifact, RawDtContext):
        return raw_context_reference(artifact)
    return _state_context_reference(artifact)


def dev30_source_profile(binding: Dev30SourceBinding) -> SourceToolProfileV2:
    """Pure pinned resource inventory; grants no ingestion or read authority."""
    binding._recheck()
    return SourceToolProfileV2(
        sop=(SopToolSelectorV2(resource_id="sop-main", sop=binding.sop, step_ids=binding.step_ids),),
        digital_twin=tuple(DtToolSelector(resource_id=f"dt-location-{index}", query=query)
                          for index, query in enumerate(binding.available_queries)),
    )


class Dev30ObservedSources:
    """Actual read producer and original receipt owner for one exact basis.

    Receipts can be exported for audit. Deserializing them cannot populate this
    owner or confer fresh permission. New State bases require a newly installed
    owner using the original ingestion capture and current canonical store.
    """

    def __init__(self, *, binding: Dev30SourceBinding, context: RunContext,
                 prepared: PreparedSources, current_read: CurrentRead,
                 records: tuple[AnyEvidenceRecord, ...], new_id: Callable[[], str],
                 checkpoint: SourceReadJournal | None = None) -> None:
        self.binding = binding
        self.context = RunContext.model_validate(context)
        self._prepared, self._current_read, self._new_id = prepared, current_read, new_id
        self._checkpoint = checkpoint
        self._basis: CommonBasis = (BoundRawBasis(kind="raw_evidence", scope=prepared.selection.scope)
                                   if isinstance(prepared, PreparedDev30RawSources)
                                   else StateOutputBasis(kind="state", state=prepared.selection.state))
        self._records = records
        self._receipts: dict[str, Dev30SourceReadReceipt] = {}
        self._delivered: list[str] = []
        self._queries = {f"dt-location-{index}": query for index, query in enumerate(prepared.queries)}
        self._registry = ToolRegistry((
            source_tool_definition_v2("source.sop.evaluate", self._evaluate),
            source_tool_definition_v2("source.sop.missing", self._missing),
            source_tool_definition_v2("source.dt.retrieve", self._retrieve),
        ))

    @property
    def registry(self) -> ToolRegistry:
        return self._registry

    @property
    def basis(self) -> CommonBasis:
        return TypeAdapter(CommonBasis).validate_python(self._basis.model_dump(mode="json"))

    @property
    def evidence_sources(self) -> tuple[EvidenceSourceRef, ...]:
        return tuple(EvidenceSourceRef(schema_id="evidence_record", schema_version=record.schema_version,
                                      run_id=self.context.run_id, evidence_id=record.evidence_id)
                     for record in self._records)

    @property
    def source_profile(self) -> SourceToolProfileV2:
        return dev30_source_profile(self.binding)

    @property
    def source_receipts(self) -> tuple[Dev30SourceReadReceipt, ...]:
        return tuple(Dev30SourceReadReceipt.model_validate(receipt) for receipt in self._receipts.values())

    @property
    def delivered_receipt_ids(self) -> tuple[str, ...]:
        return tuple(self._delivered)

    @property
    def evaluations(self) -> tuple[EvaluationReference, ...]:
        return tuple(evaluation_reference_v2(artifact) for key in self._delivered
                     if isinstance(artifact := self._receipts[key].observation.artifact, RawSopEvaluationV2 | SopEvaluationV2))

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
        if tuple(rfc8785.dumps(dump_evidence(record)) for record in records) != tuple(
            rfc8785.dumps(dump_evidence(record)) for record in self._records
        ):
            raise RawSourceError("DEV30_EVIDENCE_CHANGED", "original case evidence changed")
        if isinstance(self._basis, StateOutputBasis):
            if state is None or not raw_documents_equal(bind_incident_state(state), self._basis.state):
                raise RawSourceError("DEV30_STATE_CHANGED", "source read requires its exact current State basis")
        elif state is not None:
            raise RawSourceError("DEV30_RAW_STATE", "raw sources cannot obtain State")
        return records, state

    async def verify_basis(self, basis: CommonBasis, evidence_sources: tuple[EvidenceSourceRef, ...]) -> tuple[AnyEvidenceRecord, ...]:
        if not raw_documents_equal(basis, self._basis) or tuple(
            canonical_raw_document(ref) for ref in evidence_sources
        ) != tuple(canonical_raw_document(ref) for ref in self.evidence_sources):
            raise RawSourceError("DEV30_BASIS_MISMATCH", "acceptance differs from original owned evidence basis")
        records, _ = await self._check()
        return records

    async def verified_state(self, binding: StateBinding) -> IncidentState:
        if not isinstance(self._basis, StateOutputBasis) or not raw_documents_equal(binding, self._basis.state):
            raise RawSourceError("DEV30_STATE_MISMATCH", "State is outside this original source owner")
        _, state = await self._check()
        assert state is not None
        return IncidentState.model_validate(state)

    def sop_json(self, reference: SopSourceRefV2) -> bytes | None:
        self.binding._recheck()
        return self._prepared.sources.sop_json(reference)

    def authorize(self, context: RunContext, tool: ToolDeclaration, arguments: BaseModel) -> bool:
        selection = SourceToolSelection.model_validate(arguments)
        # The central executor binds the actual role and allowed tools. Roles
        # share observations only within the installed original trace and basis.
        return ((context.run_id, context.trace_id, context.incident_id, context.state_version)
                == (self.context.run_id, self.context.trace_id, self.context.incident_id, self.context.state_version)
                and tool.version == "2.0.0"
                and ((tool.name == "source.dt.retrieve" and selection.resource_id in self._queries)
                     or (tool.name in ("source.sop.evaluate", "source.sop.missing") and selection.resource_id == "sop-main")))

    def _admit(self, context: RunContext, arguments: BaseModel, operation: str) -> SourceToolSelection:
        if not self.authorize(context, ToolDeclaration(name=operation, version="2.0.0"), arguments):
            raise RawSourceError("DEV30_SOURCE_DENIED", "read differs from installed run, basis or resource")
        return SourceToolSelection.model_validate(arguments)

    def _reserve_read(self, context: RunContext, resource_id: str, operation: str) -> str:
        identity = self._new_id()
        if self._checkpoint is not None:
            self._checkpoint.reserve_read(identity, context, self._basis, resource_id, operation)
        return identity

    def _retain(self, receipt_id: str, context: RunContext, resource_id: str, operation: str, artifact: ReadArtifact) -> SourceToolObservationV2:
        selected = source_tool_operation(operation)
        assert selected is not None
        observation = SourceToolObservationV2(schema_id="source_tool_observation", schema_version="2.0.0",
                                              resource_id=resource_id, operation=selected, artifact=artifact)
        receipt = Dev30SourceReadReceipt(schema_id="dev30_source_read_receipt", schema_version="1.0.0",
            receipt_id=receipt_id, context=context, basis=self._basis, case_id=self.binding.case_id,
            source_profile_sha256=self.binding.source_profile_sha256, dt_mode=self.binding.dt_mode,
            observation=observation)
        if receipt.receipt_id in self._receipts or any(
            raw_documents_equal(_reference(item.observation.artifact), _reference(artifact)) for item in self._receipts.values()
        ):
            raise RawSourceError("DEV30_READ_ID_COLLISION", "original read identity cannot be reused")
        if self._checkpoint is not None:
            self._checkpoint.record_read(receipt)
        self._receipts[receipt.receipt_id] = receipt
        return observation

    async def _evaluate(self, context: RunContext, arguments: BaseModel) -> SourceToolObservationV2:
        return await self._sop(context, arguments, "source.sop.evaluate")

    async def _missing(self, context: RunContext, arguments: BaseModel) -> SourceToolObservationV2:
        return await self._sop(context, arguments, "source.sop.missing")

    async def _sop(self, context: RunContext, arguments: BaseModel, operation: str) -> SourceToolObservationV2:
        selected = self._admit(context, arguments, operation)
        receipt_id = self._reserve_read(context, selected.resource_id, operation)
        await self._check()
        prepared = self._prepared
        artifacts = [self._receipts[key].observation.artifact for key in self._delivered]
        if isinstance(prepared, PreparedDev30RawSources):
            claims = tuple(RawContextClaimV2(context=raw_context_reference(value), query=value.request.query)
                           for value in artifacts if isinstance(value, RawDtContext))
            selection = RawSourceSelectionV2.model_validate(prepared.selection.model_dump() | {"contexts": claims})
            result: ReadArtifact = prepared.service.evaluate(self._new_id(), selection)
        else:
            state_claims = tuple(StateContextClaimV2(context=_state_context_reference(value), query=value.query.to_graph_query())
                                 for value in artifacts if isinstance(value, DtContext))
            state_selection = StateSourceSelectionV2.model_validate(prepared.selection.model_dump() | {"contexts": state_claims})
            result = prepared.service.evaluate(self._new_id(), state_selection)
        await self._check()
        return self._retain(receipt_id, context, selected.resource_id, operation, result)

    async def _retrieve(self, context: RunContext, arguments: BaseModel) -> SourceToolObservationV2:
        selected = self._admit(context, arguments, "source.dt.retrieve")
        receipt_id = self._reserve_read(context, selected.resource_id, "source.dt.retrieve")
        await self._check()
        prepared = self._prepared
        if prepared.contexts is None:
            raise RawSourceError("DEV30_DT_DISABLED", "DT reads are disabled for this condition")
        index = tuple(self._queries).index(selected.resource_id)
        if isinstance(prepared, PreparedDev30RawSources):
            assert prepared.contexts is not None
            result: RawDtContext | DtContext = prepared.contexts.retrieve(prepared.queries[index])
            if not isinstance(result, RawDtContext):
                raise TypeError("raw observation requires raw context")
            prepared.sources.retain_raw(result)
        else:
            assert prepared.contexts is not None
            result = prepared.contexts.retrieve(prepared.queries[index])
            if not isinstance(result, DtContext):
                raise TypeError("State observation requires State context")
            prepared.sources.retain_state(result)
        await self._check()
        return self._retain(receipt_id, context, selected.resource_id, "source.dt.retrieve", result)

    async def consume(self, execution: ToolExecution) -> None:
        if execution.status != "succeeded" or not execution.handler_invoked:
            raise RawSourceError("DEV30_READ_UNOBSERVED", "only an original successful read may be delivered")
        value = SourceToolObservationV2.model_validate(execution.result)
        matched = [key for key, receipt in self._receipts.items() if raw_documents_equal(receipt.observation, value)]
        if len(matched) != 1 or matched[0] in self._delivered:
            raise RawSourceError("DEV30_READ_UNOWNED", "result is not an undelivered original owned read")
        await self._check()
        if matched[0] in self._delivered:
            raise RawSourceError("DEV30_READ_UNOWNED", "original result was already delivered")
        if self._checkpoint is not None:
            self._checkpoint.deliver_read(matched[0], execution.action_id)
        self._delivered.append(matched[0])

    def _owned(self, reference: EvaluationReference | ContextReference) -> Dev30SourceReadReceipt:
        for key in self._delivered:
            receipt = self._receipts[key]
            if raw_documents_equal(_reference(receipt.observation.artifact), reference):
                return receipt
        raise RawSourceError("DEV30_READ_UNOWNED", "reference lacks an original delivered receipt")

    def evaluation_json(self, reference: EvaluationReference) -> bytes | None:
        return self._owned(reference).observation.artifact.model_dump_json().encode()

    async def verify_evaluation(self, reference: EvaluationReference) -> RawSopEvaluationV2 | SopEvaluationV2:
        self._owned(reference)
        await self._check()
        prepared = self._prepared
        if isinstance(prepared, PreparedDev30RawSources) and isinstance(reference, RawEvaluationRefV2):
            result: RawSopEvaluationV2 | SopEvaluationV2 = prepared.service.verify_retained(reference, self)
        elif isinstance(prepared, PreparedDev30StateSources) and isinstance(reference, EvaluationRefV2):
            result = prepared.service.verify_retained(reference, self)
        else:
            raise RawSourceError("DEV30_REPRESENTATION_MISMATCH", "evaluation belongs to another representation")
        await self._check()
        return result

    async def verify_context(self, reference: ContextReference) -> RawDtContext | DtContext:
        self._owned(reference)
        await self._check()
        prepared = self._prepared
        if prepared.contexts is None:
            raise RawSourceError("DEV30_DT_DISABLED", "DT read is unavailable")
        if isinstance(prepared, PreparedDev30RawSources) and isinstance(reference, RawDtContextRef):
            assert prepared.contexts is not None
            result: RawDtContext | DtContext = prepared.contexts.verify_retained_current(reference)
        elif isinstance(prepared, PreparedDev30StateSources) and isinstance(reference, DtContextArtifactRef):
            assert prepared.contexts is not None
            result = prepared.contexts.verify_retained_current(reference)
        else:
            raise RawSourceError("DEV30_REPRESENTATION_MISMATCH", "context belongs to another representation")
        await self._check()
        return result

    async def verify_receipt(self, receipt_id: str) -> Dev30SourceReadReceipt:
        if receipt_id not in self._delivered:
            raise RawSourceError("DEV30_READ_UNOWNED", "receipt was not delivered by this owner")
        receipt = self._receipts[receipt_id]
        reference = _reference(receipt.observation.artifact)
        if isinstance(reference, RawEvaluationRefV2 | EvaluationRefV2):
            await self.verify_evaluation(reference)
        else:
            await self.verify_context(reference)
        return Dev30SourceReadReceipt.model_validate(receipt)

    async def _restore_owned_receipts(self, receipts: tuple[Dev30SourceReadReceipt, ...]) -> None:
        """Rehydrate the installed private journal, never a public receipt import.

        Reauthorize original DT queries under the installed policy and reverify
        their retained proofs. This does not retrieve a new context or issue a
        new source read. A caller still needs the original canonical owner.
        """
        if self._receipts or self._delivered or not isinstance(self._new_id, _UniqueIds):
            raise RawSourceError("DEV30_RECOVERY_CONFLICT", "source owner is not empty")
        identities = tuple(value for receipt in receipts for value in (
            receipt.receipt_id,
            receipt.observation.artifact.evaluation_id if isinstance(
                receipt.observation.artifact, RawSopEvaluationV2 | SopEvaluationV2
            ) else receipt.observation.artifact.context_id,
        ))
        self._new_id.retain_existing(identities)
        await self._check()
        for receipt in receipts:
            context = receipt.context
            if ((context.run_id, context.trace_id, context.incident_id, context.state_version)
                    != (self.context.run_id, self.context.trace_id, self.context.incident_id, self.context.state_version)
                    or receipt.case_id != self.binding.case_id or receipt.dt_mode != self.binding.dt_mode
                    or receipt.source_profile_sha256 != self.binding.source_profile_sha256
                    or not raw_documents_equal(receipt.basis, self._basis)):
                raise RawSourceError("DEV30_RECOVERY_CONFLICT", "retained read differs from installed owner")
            observation, prepared = receipt.observation, self._prepared
            artifact = observation.artifact
            if isinstance(artifact, RawDtContext | DtContext):
                if observation.operation != "dt_retrieve" or observation.resource_id not in self._queries:
                    raise RawSourceError("DEV30_RECOVERY_CONFLICT", "retained DT resource is not installed")
                index = tuple(self._queries).index(observation.resource_id)
                if isinstance(prepared, PreparedDev30RawSources) and isinstance(artifact, RawDtContext):
                    if prepared.contexts is None or not raw_documents_equal(artifact.request, prepared.queries[index]):
                        raise RawSourceError("DEV30_RECOVERY_CONFLICT", "retained raw query is not installed")
                    if prepared.contexts.policy.authorize(artifact.request) is None:
                        raise RawSourceError("DEV30_SOURCE_DENIED", "current source policy denied recovery")
                    prepared.sources.retain_raw(artifact)
                    prepared.contexts.verify_retained_current(raw_context_reference(artifact))
                elif isinstance(prepared, PreparedDev30StateSources) and isinstance(artifact, DtContext):
                    if prepared.contexts is None or not raw_documents_equal(artifact.query, prepared.queries[index]):
                        raise RawSourceError("DEV30_RECOVERY_CONFLICT", "retained State query is not installed")
                    prepared.contexts.check_current_access(artifact.query)
                    prepared.sources.retain_state(artifact)
                    prepared.contexts.verify_retained_current(_state_context_reference(artifact))
                else:
                    raise RawSourceError("DEV30_RECOVERY_CONFLICT", "retained representation differs")
            else:
                if observation.resource_id != "sop-main" or observation.operation not in ("sop_evaluate", "sop_missing"):
                    raise RawSourceError("DEV30_RECOVERY_CONFLICT", "retained SOP resource is not installed")
                expected_claims: tuple[RawContextClaimV2, ...] | tuple[StateContextClaimV2, ...]
                if isinstance(prepared, PreparedDev30RawSources):
                    expected_claims = tuple(RawContextClaimV2(context=raw_context_reference(value), query=value.request.query)
                        for key in self._delivered if isinstance(value := self._receipts[key].observation.artifact, RawDtContext))
                else:
                    expected_claims = tuple(StateContextClaimV2(context=_state_context_reference(value), query=value.query.to_graph_query())
                        for key in self._delivered if isinstance(value := self._receipts[key].observation.artifact, DtContext))
                expected = prepared.selection.model_dump(mode="json") | {"contexts": [claim.model_dump(mode="json") for claim in expected_claims]}
                if canonical_raw_document(artifact.selection) != rfc8785.dumps(expected):
                    raise RawSourceError("DEV30_RECOVERY_CONFLICT", "retained SOP selection differs from original delivered sources")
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


def _installed_ingestion(binding: Dev30SourceBinding, context: RunContext, ingestion: Dev30CaseIngestion) -> None:
    binding._recheck()
    ingestion.require_complete()
    if binding != ingestion.binding or (context.run_id, context.incident_id) != (
        ingestion.context.run_id, ingestion.context.incident_id,
    ):
        raise RawSourceError("DEV30_RUN_BINDING_MISMATCH", "source owner differs from its actual case ingestion")


async def install_raw_observed_sources(
    *, binding: Dev30SourceBinding, context: RunContext, ingestion: Dev30CaseIngestion,
    evidence: RawEvidenceOwner, scope: RawEvidenceScope, new_id: Callable[[], str],
    checkpoint: SourceReadJournal | None = None,
) -> Dev30ObservedSources:
    if context.state_version is not None or (scope.selection.run_id, scope.selection.incident_id) != (
        context.run_id, context.incident_id,
    ):
        raise RawSourceError("DEV30_RUN_BINDING_MISMATCH", "raw source selection differs from runtime")

    async def current() -> tuple[tuple[AnyEvidenceRecord, ...], IncidentState | None]:
        _installed_ingestion(binding, context, ingestion)
        records = verify_raw_evidence(scope, evidence)
        if tuple(rfc8785.dumps(dump_evidence(record)) for record in records) != tuple(
            rfc8785.dumps(dump_evidence(item.record)) for item in ingestion.expected_evidence
        ):
            raise RawSourceError("DEV30_EVIDENCE_MISMATCH", "canonical raw evidence differs from acknowledged case deliveries")
        return records, None

    records, _ = await current()
    owned_ids = _UniqueIds(new_id)
    prepared = binding.prepare_raw(evidence=evidence, scope=scope, new_context_id=owned_ids)
    return Dev30ObservedSources(binding=binding, context=context, prepared=prepared,
                               current_read=current, records=records, new_id=owned_ids, checkpoint=checkpoint)


async def install_state_observed_sources(
    *, binding: Dev30SourceBinding, context: RunContext, ingestion: Dev30CaseIngestion,
    store: PostgresStore, new_id: Callable[[], str], checkpoint: SourceReadJournal | None = None,
) -> Dev30ObservedSources:
    return await _install_state_observed_sources(binding=binding, context=context, ingestion=ingestion,
        store=store, new_id=new_id, checkpoint=checkpoint, historical_basis=None)


async def _install_state_observed_sources(
    *, binding: Dev30SourceBinding, context: RunContext, ingestion: Dev30CaseIngestion,
    store: PostgresStore, new_id: Callable[[], str], checkpoint: SourceReadJournal | None,
    historical_basis: StateBinding | None,
) -> Dev30ObservedSources:
    """Historical branch is private receipt verification, never runtime installation."""
    async def original_state() -> IncidentState | None:
        return (await store.state_at(historical_basis) if historical_basis is not None
                else await store.current_state(context.run_id, context.incident_id))

    async def current() -> tuple[tuple[AnyEvidenceRecord, ...], IncidentState | None]:
        _installed_ingestion(binding, context, ingestion)
        state = await original_state()
        if state is None or state.state_version != context.state_version:
            raise RawSourceError("DEV30_STATE_MISMATCH", "source owner requires exact current canonical State")
        if historical_basis is not None and not raw_documents_equal(bind_incident_state(state), historical_basis):
            raise RawSourceError("DEV30_STATE_MISMATCH", "canonical history differs from original source basis")
        expected = ingestion.expected_evidence
        if {(ref.run_id, ref.evidence_id) for ref in state.evidence_refs} != {
            (item.delivery.run_id, item.record.evidence_id) for item in expected
        }:
            raise RawSourceError("DEV30_EVIDENCE_MISMATCH", "State evidence differs from acknowledged case deliveries")
        records = []
        originals = await store.evidence_many(context.run_id, tuple(item.record.evidence_id for item in expected))
        for item, actual in zip(expected, originals, strict=True):
            if actual is None or accepted_evidence_bytes(actual) != accepted_evidence_bytes(item):
                raise RawSourceError("DEV30_EVIDENCE_MISMATCH", "canonical evidence differs from original ingestion")
            records.append(actual.record)
        latest = await original_state()
        if latest is None or not raw_documents_equal(bind_incident_state(latest), bind_incident_state(state)):
            raise RawSourceError("DEV30_STATE_CHANGED", "State changed while sources were read")
        return tuple(records), state

    records, state = await current()
    assert state is not None
    owned_ids = _UniqueIds(new_id)
    prepared = binding.prepare_state(state=bind_incident_state(state), state_bytes=canonical_incident_state_bytes(state),
        evidence={(context.run_id, record.evidence_id): rfc8785.dumps(dump_evidence(record)) for record in records},
        new_context_id=owned_ids)
    return Dev30ObservedSources(binding=binding, context=context, prepared=prepared,
                               current_read=current, records=records, new_id=owned_ids, checkpoint=checkpoint)
