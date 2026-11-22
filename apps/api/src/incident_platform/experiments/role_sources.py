"""Capture independent source reads without turning captured bytes into an owner."""

from dataclasses import dataclass, replace

from pydantic import BaseModel

from incident_platform.contracts.artifact_references import (
    ArtifactHash,
    DtContextArtifactRef,
    DtSnapshotRef,
    EvaluationRef,
    SopSourceRef,
)
from incident_platform.digital_twin.canonical import canonical_dt_snapshot_bytes
from incident_platform.digital_twin.context import canonical_dt_context_bytes, hash_dt_context
from incident_platform.digital_twin.context_model import DtContext
from incident_platform.digital_twin.context_ports import RetainedContextSources
from incident_platform.digital_twin.context_service import ContextService, _decoded
from incident_platform.digital_twin.loader import parse_dt_snapshot
from incident_platform.digital_twin.query import snapshot_identity
from incident_platform.digital_twin.query_model import GraphQuery
from incident_platform.evidence.loader import dump_evidence
from incident_platform.evidence.model import AnyEvidenceRecord
from incident_platform.experiments._validation import detached_model
from incident_platform.experiments.export import _json_bytes
from incident_platform.experiments.role_records import SourceRead
from incident_platform.inference.model import RunContext, ToolDeclaration
from incident_platform.sop.canonical import hash_sop_definition
from incident_platform.sop.evaluation_sources import EvidenceSourceRef
from incident_platform.sop.loader import load_sop_definition_json
from incident_platform.sop.model import RequirementRef, SopDefinition
from incident_platform.sop.source_context import (
    EvaluationOwner,
    RetainedEvaluationHistory,
    SopSourceReader,
)
from incident_platform.state.binding import StateBinding
from incident_platform.tools.executor import ToolRegistry
from incident_platform.tools.model import ToolDefinition


def _detached[T: BaseModel](value: object, model: type[T]) -> T:
    """Keep expected identities separate from all callback-visible objects."""
    document = detached_model(value, "role_execution", model) if isinstance(value, BaseModel) else value
    return model.model_validate(document)


@dataclass
class SourceCapture:
    reads: list[SourceRead]

    def retain(self, operation: str, selector: BaseModel | str, documents: tuple[bytes, ...] | None) -> None:
        key = selector if isinstance(selector, str) else _json_bytes(selector.model_dump(mode="json", exclude_unset=True)).decode()
        if documents is not None and any(type(raw) is not bytes for raw in documents):
            raise TypeError("source owner must return exact retained bytes")
        self.reads.append(SourceRead.model_validate({
            "operation": operation, "selector": key,
            "documents": None if documents is None else tuple(raw.decode("utf-8") for raw in documents),
        }))


class CapturedReader:
    def __init__(self, owner: SopSourceReader, run_id: str,
                 evidence: tuple[AnyEvidenceRecord, ...], capture: SourceCapture) -> None:
        self.owner, self.run_id, self.capture = owner, run_id, capture
        self.records = {record.evidence_id: record for record in evidence}

    @property
    def resolver_id(self) -> str:
        return self.owner.resolver_id

    @property
    def resolver_rules_version(self) -> str:
        return self.owner.resolver_rules_version

    def sop_json(self, reference: SopSourceRef) -> bytes | None:
        selected = _detached(reference, SopSourceRef)
        raw = self.owner.sop_json(_detached(selected, SopSourceRef))
        self.capture.retain("sop", selected, (raw,) if raw is not None else None)
        return raw

    def evidence_json(self, reference: EvidenceSourceRef) -> bytes | None:
        selected = _detached(reference, EvidenceSourceRef)
        record = self.records.get(selected.evidence_id)
        raw = None
        if selected.run_id == self.run_id and record is not None and selected.schema_version == record.schema_version:
            raw = _json_bytes(dump_evidence(record))
        self.capture.retain("evidence", selected, (raw,) if raw is not None else None)
        return raw

    def history_for(self, state: StateBinding) -> RetainedEvaluationHistory:
        selected = _detached(state, StateBinding)
        if selected.run_id != self.run_id:
            raise ValueError("history request belongs to another run")
        return _CapturedHistory(self.owner.history_for(_detached(selected, StateBinding)), selected, self.capture)


class _CapturedHistory:
    def __init__(self, owner: RetainedEvaluationHistory, state: StateBinding, capture: SourceCapture) -> None:
        self.owner, self.state, self.capture = owner, state, capture

    def _key(self, value: object) -> str:
        return _json_bytes({"state": self.state.model_dump(mode="json"), "query": value}).decode()

    def for_requirement(self, reference: RequirementRef) -> tuple[bytes, ...]:
        selected = _detached(reference, RequirementRef)
        raw = self.owner.for_requirement(_detached(selected, RequirementRef))
        self.capture.retain("history_requirement", self._key(selected.model_dump(mode="json")), raw)
        return raw

    def for_missing_id(self, missing_information_id: str) -> tuple[bytes, ...]:
        raw = self.owner.for_missing_id(missing_information_id)
        self.capture.retain("history_missing", self._key(missing_information_id), raw)
        return raw

    def evaluation_json(self, reference: EvaluationRef) -> bytes | None:
        selected = _detached(reference, EvaluationRef)
        raw = self.owner.evaluation_json(_detached(selected, EvaluationRef))
        self.capture.retain("history_evaluation", self._key(selected.model_dump(mode="json")), (raw,) if raw is not None else None)
        return raw


class CapturedEvaluations:
    def __init__(self, owner: EvaluationOwner, capture: SourceCapture) -> None:
        self.owner, self.capture = owner, capture

    def load(self, reference: EvaluationRef) -> bytes | None:
        selected = _detached(reference, EvaluationRef)
        raw = self.owner.load(_detached(selected, EvaluationRef))
        self.capture.retain("current_evaluation", selected, (raw,) if raw is not None else None)
        return raw


class CapturedContexts(ContextService):
    def __init__(self, owner: ContextService, sources: RetainedContextSources | None, capture: SourceCapture) -> None:
        self.owner, self.sources, self.capture = owner, sources, capture

    def retrieve(self, query: object) -> DtContext:
        raise ValueError("benchmark selects retained contexts; capture does not grant retrieval")

    def verify_retained(self, reference: object) -> DtContext:
        selected = _detached(reference, DtContextArtifactRef)
        context = _detached(self.owner.verify_retained(_detached(selected, DtContextArtifactRef)), DtContext)
        if context.context_id != selected.context_id or hash_dt_context(context) != selected.artifact_hash:
            raise ValueError("retained context differs from requested reference")
        if self.sources is None:
            raise ValueError("DT archive requires its independent retained snapshot owner")
        expected = _detached(context.query.snapshot, DtSnapshotRef)
        snapshot = parse_dt_snapshot(_decoded(self.sources.load_snapshot(_detached(expected, DtSnapshotRef))))
        identity = snapshot_identity(snapshot)
        if ((identity.dt_snapshot_id, identity.dt_snapshot_version, identity.value)
            != (expected.dt_snapshot_id, expected.dt_snapshot_version, expected.artifact_hash.value)):
            raise ValueError("context snapshot differs from independent retained identity")
        self.capture.retain("context", selected, (canonical_dt_context_bytes(context),))
        self.capture.retain("snapshot", expected, (canonical_dt_snapshot_bytes(snapshot),))
        return context


def capture_registry(registry: ToolRegistry, reader: CapturedReader,
                     snapshots: RetainedContextSources | None, capture: SourceCapture) -> ToolRegistry:
    """Keep installed tool effects/permissions; retain exact independently checked sources."""
    definitions = []
    for name in ("sop.read", "dt.graph.read"):
        definition = registry.resolve(ToolDeclaration(name=name, version="1.0.0"))
        if definition is None:
            raise ValueError("registered role tool is unavailable")

        def wrapped(original: ToolDefinition) -> ToolDefinition:
            async def invoke(context: RunContext, arguments: BaseModel) -> object:
                # Snapshot before the awaited handler can mutate nested input values.
                selected = _detached(arguments, SopSourceRef) if original.declaration.name == "sop.read" else _detached(arguments, GraphQuery)
                result = await original.handler(context, _detached(selected, type(selected)))
                if original.declaration.name == "sop.read":
                    reference = _detached(selected, SopSourceRef)
                    raw = reader.sop_json(reference)
                    if raw is None:
                        raise ValueError("tool SOP source unavailable for retention")
                    expected = load_sop_definition_json(raw)
                    actual = SopDefinition.model_validate(result)
                    if hash_sop_definition(expected) != hash_sop_definition(actual):
                        raise ValueError("tool output differs from independently retained SOP")
                else:
                    query = _detached(selected, GraphQuery)
                    if snapshots is None:
                        raise ValueError("graph tool needs an independent snapshot owner for archival")
                    identity = query.snapshot
                    reference_dt = DtSnapshotRef(schema_id="dt_snapshot", schema_version="1.0.0",
                        dt_snapshot_id=identity.dt_snapshot_id, dt_snapshot_version=identity.dt_snapshot_version,
                        artifact_hash=ArtifactHash(value=identity.value, hash_algorithm=identity.hash_algorithm,
                            canonicalization_id=identity.canonicalization_id, projection_id=identity.projection_id))
                    snapshot = parse_dt_snapshot(_decoded(snapshots.load_snapshot(_detached(reference_dt, DtSnapshotRef))))
                    if snapshot_identity(snapshot) != identity:
                        raise ValueError("tool snapshot differs from retained identity")
                    capture.retain("snapshot", reference_dt, (canonical_dt_snapshot_bytes(snapshot),))
                return result
            return replace(original, handler=invoke)
        definitions.append(wrapped(definition))
    return ToolRegistry(definitions)
