"""Record source reads while the installed reader keeps access control."""

from dataclasses import dataclass, replace

from pydantic import BaseModel

from incident_platform.contracts.artifact_references import (
    ArtifactHash,
    DtContextArtifactRef,
    EvaluationRef,
    MapReference,
    SopSourceRef,
)
from incident_platform.digital_twin.context import dt_context_json_bytes, hash_dt_context
from incident_platform.digital_twin.context_interfaces import SavedContextSources
from incident_platform.digital_twin.context_model import DtContext
from incident_platform.digital_twin.context_service import ContextService, _decoded
from incident_platform.digital_twin.map_hash import dt_map_hash_bytes
from incident_platform.digital_twin.map_io import parse_dt_map
from incident_platform.digital_twin.query import get_map_identity
from incident_platform.digital_twin.query_model import GraphQuery
from incident_platform.evidence.loader import dump_evidence
from incident_platform.evidence.model import AnyEvidenceRecord
from incident_platform.experiments.inputs.check_records import copy_model_fields
from incident_platform.experiments.storage.batch_export import _json_bytes
from incident_platform.experiments.storage.role_records import SourceRead
from incident_platform.inference.model import RunContext, ToolDeclaration
from incident_platform.sop.definition_hash import hash_sop_definition
from incident_platform.sop.definition_io import load_sop_definition_json
from incident_platform.sop.definition_model import RequirementRef, SopDefinition
from incident_platform.sop.evaluation_sources import EvidenceSourceRef
from incident_platform.sop.source_interfaces import (
    SavedEvaluationHistory,
    SopEvaluationReader,
    SopSourceReader,
)
from incident_platform.state.binding import StateBinding
from incident_platform.tools.executor import ToolRegistry
from incident_platform.tools.model import ToolDefinition


def _detached[T: BaseModel](value: object, model: type[T]) -> T:
    """Keep expected identities separate from all callback-visible objects."""
    document = copy_model_fields(value, "role_execution", model) if isinstance(value, BaseModel) else value
    return model.model_validate(document)


@dataclass
class SourceReadRecorder:
    reads: list[SourceRead]

    def record_read(self, operation: str, selector: BaseModel | str, documents: tuple[bytes, ...] | None) -> None:
        key = selector if isinstance(selector, str) else _json_bytes(selector.model_dump(mode="json", exclude_unset=True)).decode()
        if documents is not None and any(type(raw) is not bytes for raw in documents):
            raise TypeError("The source reader must return the exact saved bytes.")
        self.reads.append(SourceRead.model_validate({
            "operation": operation, "selector": key,
            "documents": None if documents is None else tuple(raw.decode("utf-8") for raw in documents),
        }))


class SourceReaderWithLog:
    def __init__(self, sop_reader: SopSourceReader, run_id: str,
                 evidence: tuple[AnyEvidenceRecord, ...], read_recorder: SourceReadRecorder) -> None:
        self.sop_reader, self.run_id, self.read_recorder = sop_reader, run_id, read_recorder
        self.records = {record.evidence_id: record for record in evidence}

    @property
    def resolver_id(self) -> str:
        return self.sop_reader.resolver_id

    @property
    def source_rules(self) -> str:
        return self.sop_reader.source_rules

    def sop_json(self, reference: SopSourceRef) -> bytes | None:
        selected = _detached(reference, SopSourceRef)
        raw = self.sop_reader.sop_json(_detached(selected, SopSourceRef))
        self.read_recorder.record_read("sop", selected, (raw,) if raw is not None else None)
        return raw

    def evidence_json(self, reference: EvidenceSourceRef) -> bytes | None:
        selected = _detached(reference, EvidenceSourceRef)
        record = self.records.get(selected.evidence_id)
        raw = None
        if selected.run_id == self.run_id and record is not None and selected.schema_id == record.schema_id:
            raw = _json_bytes(dump_evidence(record))
        self.read_recorder.record_read("evidence", selected, (raw,) if raw is not None else None)
        return raw

    def history_for(self, state: StateBinding) -> SavedEvaluationHistory:
        selected = _detached(state, StateBinding)
        if selected.run_id != self.run_id:
            raise ValueError("history request belongs to another run")
        return _HistoryReaderWithLog(self.sop_reader.history_for(_detached(selected, StateBinding)), selected, self.read_recorder)


class _HistoryReaderWithLog:
    def __init__(self, history: SavedEvaluationHistory, state: StateBinding, read_recorder: SourceReadRecorder) -> None:
        self.history, self.state, self.read_recorder = history, state, read_recorder

    def _key(self, value: object) -> str:
        return _json_bytes({"state": self.state.model_dump(mode="json"), "query": value}).decode()

    def for_requirement(self, reference: RequirementRef) -> tuple[bytes, ...]:
        selected = _detached(reference, RequirementRef)
        raw = self.history.for_requirement(_detached(selected, RequirementRef))
        self.read_recorder.record_read("history_requirement", self._key(selected.model_dump(mode="json")), raw)
        return raw

    def for_missing_id(self, missing_information_id: str) -> tuple[bytes, ...]:
        raw = self.history.for_missing_id(missing_information_id)
        self.read_recorder.record_read("history_missing", self._key(missing_information_id), raw)
        return raw

    def evaluation_json(self, reference: EvaluationRef) -> bytes | None:
        selected = _detached(reference, EvaluationRef)
        raw = self.history.evaluation_json(_detached(selected, EvaluationRef))
        self.read_recorder.record_read("history_evaluation", self._key(selected.model_dump(mode="json")), (raw,) if raw is not None else None)
        return raw


class EvaluationReaderWithLog:
    def __init__(self, evaluation_reader: SopEvaluationReader, read_recorder: SourceReadRecorder) -> None:
        self.evaluation_reader, self.read_recorder = evaluation_reader, read_recorder

    def load(self, reference: EvaluationRef) -> bytes | None:
        selected = _detached(reference, EvaluationRef)
        raw = self.evaluation_reader.load(_detached(selected, EvaluationRef))
        self.read_recorder.record_read("current_evaluation", selected, (raw,) if raw is not None else None)
        return raw


class ContextReaderWithLog(ContextService):
    def __init__(self, context_service: ContextService, sources: SavedContextSources | None, read_recorder: SourceReadRecorder) -> None:
        self.context_service, self.sources, self.read_recorder = context_service, sources, read_recorder

    def retrieve(self, query: object) -> DtContext:
        raise ValueError("use a saved context selected for this comparison")

    def check_saved_context(self, reference: object) -> DtContext:
        selected = _detached(reference, DtContextArtifactRef)
        context = _detached(self.context_service.check_saved_context(_detached(selected, DtContextArtifactRef)), DtContext)
        if context.context_id != selected.context_id or hash_dt_context(context) != selected.artifact_hash:
            raise ValueError("saved context differs from requested reference")
        if self.sources is None:
            raise ValueError("the archive needs the original Digital Twin map source")
        expected = _detached(context.query.map_ref, MapReference)
        building_map = parse_dt_map(_decoded(self.sources.load_map(_detached(expected, MapReference))))
        identity = get_map_identity(building_map)
        if ((identity.map_id, identity.map_revision, identity.value)
            != (expected.map_id, expected.map_revision, expected.artifact_hash.value)):
            raise ValueError("the map linked to the context differs from the original map")
        self.read_recorder.record_read("context", selected, (dt_context_json_bytes(context),))
        self.read_recorder.record_read("building_map", expected, (dt_map_hash_bytes(building_map),))
        return context


def record_tool_source_reads(registry: ToolRegistry, reader: SourceReaderWithLog,
                     map_sources: SavedContextSources | None, read_recorder: SourceReadRecorder) -> ToolRegistry:
    """Keep tool permissions and save the exact bytes of each checked source."""
    definitions = []
    for name in ("sop.read", "dt.graph.read"):
        definition = registry.resolve(ToolDeclaration(name=name))
        if definition is None:
            raise ValueError("registered role tool is unavailable")

        def wrapped(original: ToolDefinition) -> ToolDefinition:
            async def invoke(context: RunContext, arguments: BaseModel) -> object:
                # Copy the input before the handler can mutate nested input values.
                selected = _detached(arguments, SopSourceRef) if original.declaration.name == "sop.read" else _detached(arguments, GraphQuery)
                result = await original.handler(context, _detached(selected, type(selected)))
                if original.declaration.name == "sop.read":
                    reference = _detached(selected, SopSourceRef)
                    raw = reader.sop_json(reference)
                    if raw is None:
                        raise ValueError("The SOP source is unavailable to save.")
                    expected = load_sop_definition_json(raw)
                    actual = SopDefinition.model_validate(result)
                    if hash_sop_definition(expected) != hash_sop_definition(actual):
                        raise ValueError("tool output differs from independently saved SOP")
                else:
                    query = _detached(selected, GraphQuery)
                    if map_sources is None:
                        raise ValueError("the graph tool must check the original map before it saves the result")
                    identity = query.map_ref
                    reference_dt = MapReference(schema_id="building_map",
                        map_id=identity.map_id, map_revision=identity.map_revision,
                        artifact_hash=ArtifactHash(value=identity.value, hash_algorithm=identity.hash_algorithm,
                            json_format=identity.json_format, hash_fields=identity.hash_fields))
                    building_map = parse_dt_map(_decoded(map_sources.load_map(_detached(reference_dt, MapReference))))
                    if get_map_identity(building_map) != identity:
                        raise ValueError("the map used by the tool differs from the original map")
                    read_recorder.record_read("building_map", reference_dt, (dt_map_hash_bytes(building_map),))
                return result
            return replace(original, handler=invoke)
        definitions.append(wrapped(definition))
    return ToolRegistry(definitions)
