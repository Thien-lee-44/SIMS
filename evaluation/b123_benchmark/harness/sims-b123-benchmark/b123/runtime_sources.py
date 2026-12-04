"""Read case sources in memory through the native SIMS source-check services."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.artifact_references import (
    ArtifactHash,
    DtContextArtifactRef,
    MapReference,
)
from incident_platform.contracts.raw_evidence import (
    RawEvidenceScope,
    RawSelectionKey,
    RawSourceError,
    SelectedEvidence,
    bind_raw_evidence,
    raw_documents_equal,
    verify_raw_evidence,
)
from incident_platform.digital_twin.context import hash_access_scope, hash_dt_context
from incident_platform.digital_twin.context_model import (
    AccessScopeHashInput,
    ContextQuery,
    DtContext,
    PermissionIdentity,
    StateMapQuery,
    TrustedAccessContext,
)
from incident_platform.digital_twin.context_service import ContextService
from incident_platform.digital_twin.map_hash import hash_dt_map
from incident_platform.digital_twin.map_io import load_dt_map_json
from incident_platform.digital_twin.query_model import (
    GraphQuery,
    GraphScope,
    MapAgeLimit,
    MapIdentity,
)
from incident_platform.digital_twin.raw_context import (
    RawContextPermission,
    RawContextQuery,
    RawContextService,
    RawDtContext,
    RawDtContextRef,
    raw_context_reference,
)
from incident_platform.evidence.loader import dump_evidence
from incident_platform.evidence.model import AnyEvidenceRecord
from incident_platform.inference.model import RunContext
from incident_platform.output.check_source_read_proofs import ObservedArtifact
from incident_platform.output.full_model import StateOutputBasis
from incident_platform.output.output_with_source_findings import (
    ObservedSopCitation,
    ObservedUnresolvedFinding,
)
from incident_platform.output.policy import ExecutionCounts
from incident_platform.output.reference_output import (
    CommonBasis,
    ContextReference,
    RawEvidenceScopeBasis,
)
from incident_platform.output.source_output_settings import (
    ObservedAcceptancePolicy,
    ObservedOutputContext,
)
from incident_platform.sop.evaluation_sources import EvidenceSourceRef
from incident_platform.sop.location_definition import (
    CaseProcedureRef,
    case_procedure_reference,
    load_case_source_procedure,
)
from incident_platform.sop.location_evaluation import (
    RawCaseSopService,
    StateCaseSopService,
)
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
from incident_platform.state.binding import (
    StateBinding,
    bind_incident_state,
    verify_state_binding,
)
from incident_platform.state.model import IncidentState, SopStepReference


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{name} must be an object")
    return {str(key): item for key, item in value.items()}


def _ids(value: object, name: str) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)) or any(not isinstance(item, str) or not item for item in value):
        raise ValueError(f"{name} must contain nonempty strings")
    values = tuple(str(item) for item in value)
    if len(set(values)) != len(values):
        raise ValueError(f"{name} contains duplicate IDs")
    return values


def _path(root: Path, value: object) -> Path:
    if not isinstance(value, str):
        raise TypeError("A source file path is required")
    path = (root / value).resolve(strict=True)
    if not path.is_relative_to(root.resolve(strict=True)):
        raise ValueError("Case sources must be inside the benchmark package")
    return path


def _context_reference(context: DtContext | RawDtContext) -> ContextReference:
    if isinstance(context, RawDtContext):
        return raw_context_reference(context)
    return DtContextArtifactRef(schema_id="dt_context", context_id=context.context_id,
                                artifact_hash=hash_dt_context(context))


@dataclass(frozen=True)
class SourceObservation:
    artifact: ObservedArtifact


@dataclass(frozen=True)
class SourceReceipt:
    context: RunContext
    observation: SourceObservation


class _RawPolicy:
    def __init__(self, sources: PreparedSources) -> None:
        self.sources = sources

    def authorize(self, request: RawContextQuery) -> RawContextPermission | None:
        self.sources._check_files()
        if self.sources.raw_scope is None or request.scope != self.sources.raw_scope:
            return None
        if not self.sources._query_allowed(request.query):
            return None
        access = self.sources._graph_scope(request.query)
        identity = hash_bytes(write_stable_json(request.model_dump(mode="json")))[:24]
        return RawContextPermission(decision_id=f"raw-read-{identity}", policy_id="benchmark-source-read",
                                    request=request, access=access)

    def resolve_recorded(self, permission: RawContextPermission) -> RawContextPermission | None:
        current = self.authorize(permission.request)
        return current if current is not None and raw_documents_equal(current, permission) else None


class _StatePolicy:
    def __init__(self, sources: PreparedSources) -> None:
        self.sources = sources

    def authorize(self, query: ContextQuery) -> TrustedAccessContext | None:
        self.sources._check_files()
        state = self.sources.state
        if state is None or query.state != bind_incident_state(state):
            return None
        if not self.sources._query_allowed(query.to_graph_query()):
            return None
        graph = self.sources._graph_scope(query.to_graph_query())
        scope = AccessScopeHashInput(
            allowed_query=StateMapQuery.model_validate({key: getattr(query, key) for key in StateMapQuery.model_fields}),
            permitted_entity_ids=graph.permitted_entity_ids,
            permitted_relation_ids=graph.permitted_relation_ids,
            permitted_relation_types=graph.permitted_relation_types,
            permitted_attribute_ids=graph.permitted_attribute_ids, scope_complete=graph.scope_complete,
        )
        digest = hash_access_scope(scope)
        identity = PermissionIdentity(caller_id="benchmark-source-reader", decision_id=f"state-read-{digest.value[:24]}",
                                      policy_id="benchmark-source-read", scope_id=query.query_id, scope_hash=digest)
        return TrustedAccessContext.model_validate({**scope.model_dump(mode="json"), "identity": identity})

    def resolve_recorded_permission(self, identity: PermissionIdentity, query: ContextQuery) -> TrustedAccessContext | None:
        current = self.authorize(query)
        return current if current is not None and current.identity == identity else None


class PreparedSources:
    """Sources authorized by the supplied case and checked against original bytes.

    A model cannot add a source, issue a new grant or change the delivered records.
    Every verification reads the saved bytes and recomputes the native source result.
    """

    def __init__(
        self, *, root: Path, case: Mapping[str, object], configuration: str,
        run_id: str, incident_id: str, records: tuple[AnyEvidenceRecord, ...],
        state: IncidentState | None, clock: Callable[[], str], new_id: Callable[[], str],
    ) -> None:
        if configuration not in {"B1", "B2", "B3"} or (configuration == "B1") != (state is None):
            raise ValueError("B1 needs raw evidence; B2 and B3 need State")
        self.root, self.case, self.configuration = root, dict(case), configuration
        self.run_id, self.incident_id = run_id, incident_id
        self.records, self.state, self.clock, self.new_id = records, state, clock, new_id
        self.source_history: list[dict[str, object]] = []
        selected = _mapping(case.get("sources"), "sources")
        self.map_path = _path(root, selected.get("map_path"))
        self.sop_path = _path(root, selected.get("sop_path"))
        self._map_bytes, self._sop_bytes = self.map_path.read_bytes(), self.sop_path.read_bytes()
        self.building_map = load_dt_map_json(self._map_bytes)
        self.sop = load_case_source_procedure(self._sop_bytes)
        self.sop_ref = case_procedure_reference(self.sop)
        self.available_step_ids = _ids(selected.get("sop_step_ids"), "sop_step_ids")
        initial = selected.get("initial_sop_step_ids", selected.get("sop_step_ids"))
        self.initial_step_ids = _ids(initial, "initial_sop_step_ids")
        if not self.initial_step_ids or not set(self.initial_step_ids).issubset(self.available_step_ids):
            raise ValueError("Initial SOP steps must be a nonempty subset of the supplied steps")
        if not set(self.available_step_ids).issubset({step.step_id for step in self.sop.steps}):
            raise ValueError("A case names an unavailable SOP step")
        self.targets = _ids(selected.get("context_targets"), "context_targets")
        self._record_bytes = tuple(write_stable_json(dump_evidence(item)) for item in records)
        self.evidence_sources = tuple(EvidenceSourceRef(schema_id=item.schema_id, run_id=run_id,
                                                       evidence_id=item.evidence_id) for item in records)
        self._evidence_bytes = dict(zip(self.evidence_sources, self._record_bytes, strict=True))
        if len(self._evidence_bytes) != len(records):
            raise ValueError("Delivered evidence identities must be unique")
        self._selection = RawSelectionKey(run_id=run_id, incident_id=incident_id,
                                         selection_id=f"{run_id}-evidence", selection_policy_id="all_saved_evidence")
        self.raw_scope: RawEvidenceScope | None = None
        self.basis: CommonBasis
        if state is None:
            self.raw_scope = bind_raw_evidence(self._selection, self)
            self.basis = RawEvidenceScopeBasis(kind="raw_evidence", scope=self.raw_scope)
        else:
            if (state.run_id, state.incident_id) != (run_id, incident_id):
                raise ValueError("The State belongs to another run")
            if {(item.run_id, item.evidence_id) for item in state.evidence_refs} != {
                    (item.run_id, item.evidence_id) for item in self.evidence_sources}:
                raise ValueError("The State and evidence selection differ")
            self.basis = StateOutputBasis(kind="state", state=bind_incident_state(state))
        map_hash = hash_dt_map(self.building_map)
        self.map_identity = MapIdentity.model_validate({"map_id": self.building_map.map_id,
            "map_revision": self.building_map.map_revision, **asdict(map_hash)})
        self.map_ref = MapReference(schema_id="building_map", map_id=self.building_map.map_id,
            map_revision=self.building_map.map_revision, artifact_hash=ArtifactHash.model_validate(asdict(map_hash)))
        self._queries = tuple(GraphQuery(query_id=new_id(), map_ref=self.map_identity,
            kind="location", target_entity_id=target, relation_types=("contains", "located_in"),
            selected_attribute_ids=(), max_depth=8, max_nodes=max(1, len(self.building_map.entities)),
            as_of=clock(), map_age_limit=MapAgeLimit(policy_id="benchmark-map-day", max_age_ms=86400000))
            for target in self.targets)
        self._raw_contexts: dict[str, RawDtContext] = {}
        self._state_contexts: dict[str, DtContext] = {}
        self._raw_evaluations: dict[str, RawCaseSopEvaluation] = {}
        self._state_evaluations: dict[str, StateCaseSopEvaluation] = {}
        self._receipts: dict[str, SourceReceipt] = {}
        self.raw_context_service: RawContextService | None = None
        self.state_context_service: ContextService | None = None
        self.raw_sop_service: RawCaseSopService | None = None
        self.state_sop_service: StateCaseSopService | None = None
        self._prepare()

    def _check_files(self) -> None:
        if self.map_path.read_bytes() != self._map_bytes or self.sop_path.read_bytes() != self._sop_bytes:
            raise RawSourceError("BENCHMARK_SOURCE_CHANGED", "The saved SOP or map source changed during the run")

    def _query_allowed(self, query: GraphQuery) -> bool:
        return any(raw_documents_equal(query, selected) for selected in self._queries)

    def _graph_scope(self, query: GraphQuery) -> GraphScope:
        return GraphScope(allowed_query=query,
            permitted_entity_ids=tuple(sorted({item.entity_id for item in self.building_map.entities} | set(self.targets))),
            permitted_relation_ids=tuple(item.relation_id for item in self.building_map.relations),
            permitted_relation_types=tuple(sorted({item.kind for item in self.building_map.relations} | {"contains", "located_in"})),
            permitted_attribute_ids=tuple(sorted({name for item in self.building_map.entities for name in item.attributes})),
            scope_complete=True)

    def _receipt(self, artifact: ObservedArtifact) -> None:
        context = RunContext(run_id=self.run_id, trace_id=f"{self.run_id}-sources", incident_id=self.incident_id,
                             state_version=self.state.state_version if self.state is not None else None, role=None)
        self._receipts[self.new_id()] = SourceReceipt(context, SourceObservation(artifact))

    def _prepare(self) -> None:
        if self.raw_scope is not None:
            self.raw_context_service = RawContextService(evidence=self, sources=self, policy=_RawPolicy(self),
                clock=self.clock, new_context_id=self.new_id, require_current_access=True)
            raw_claims: list[RawCaseContextClaim] = []
            for query in self._queries:
                context = self.raw_context_service.retrieve(RawContextQuery(scope=self.raw_scope, query=query))
                self._raw_contexts[context.context_id] = context
                self._receipt(context)
                raw_claims.append(RawCaseContextClaim(context=raw_context_reference(context), query=query))
            self.raw_sop_service = RawCaseSopService(evidence=self, sources=self, contexts=self.raw_context_service)
            selection = RawCaseSourceSelection(scope=self.raw_scope, sop=self.sop_ref,
                step_ids=self.initial_step_ids, contexts=tuple(raw_claims))
            evaluation = self.raw_sop_service.evaluate(self.new_id(), selection)
            self._raw_evaluations[evaluation.evaluation_id] = evaluation
            self._receipt(evaluation)
        else:
            assert self.state is not None
            self.state_context_service = ContextService(sources=self, policy=_StatePolicy(self),
                clock=self.clock, new_context_id=self.new_id, require_current_access=True)
            state_claims: list[StateCaseContextClaim] = []
            for query in self._queries:
                state_query = ContextQuery.model_validate({**query.model_dump(mode="json"),
                    "state": bind_incident_state(self.state).model_dump(mode="json"),
                    "map_ref": self.map_ref.model_dump(mode="json")})
                state_context = self.state_context_service.retrieve(state_query)
                self._state_contexts[state_context.context_id] = state_context
                self._receipt(state_context)
                state_claims.append(StateCaseContextClaim(context=DtContextArtifactRef(
                    schema_id="dt_context", context_id=state_context.context_id, artifact_hash=hash_dt_context(state_context)), query=query))
            self.state_sop_service = StateCaseSopService(sources=self, contexts=self.state_context_service)
            state_selection = StateCaseSourceSelection(state=bind_incident_state(self.state), sop=self.sop_ref,
                step_ids=self.initial_step_ids, evidence_sources=self.evidence_sources, contexts=tuple(state_claims))
            state_evaluation = self.state_sop_service.evaluate(self.new_id(), state_selection)
            self._state_evaluations[state_evaluation.evaluation_id] = state_evaluation
            self._receipt(state_evaluation)

    @property
    def sop_evaluations(self) -> tuple[RawCaseEvaluationRef | StateCaseEvaluationRef, ...]:
        return tuple(case_evaluation_reference(item) for item in self._evaluations())

    @property
    def dt_contexts(self) -> tuple[ContextReference, ...]:
        return tuple(_context_reference(item) for item in self._contexts())

    @property
    def source_receipt_ids(self) -> tuple[str, ...]:
        return tuple(self._receipts)

    def _evaluations(self) -> tuple[RawCaseSopEvaluation | StateCaseSopEvaluation, ...]:
        return (*self._raw_evaluations.values(), *self._state_evaluations.values())

    def _contexts(self) -> tuple[RawDtContext | DtContext, ...]:
        return (*self._raw_contexts.values(), *self._state_contexts.values())

    def make_context(self, bundle: ObservedAcceptancePolicy, counts: ExecutionCounts) -> ObservedOutputContext:
        return ObservedOutputContext(schema_id="source_checked_output_context", run_id=self.run_id,
            incident_id=self.incident_id, basis=self.basis, evidence_sources=self.evidence_sources,
            sop_evaluations=self.sop_evaluations, dt_contexts=self.dt_contexts,
            source_receipt_ids=self.source_receipt_ids, counts=counts, bundle=bundle)

    def material(self) -> dict[str, object]:
        steps = [ObservedSopCitation(evaluation=case_evaluation_reference(evaluation), step_ref=SopStepReference(
            sop_id=evaluation.selection.sop.sop_id, step_set=evaluation.selection.sop.step_set,
            step_id=step.step_id)) for evaluation in self._evaluations() for step in evaluation.steps]
        findings = [ObservedUnresolvedFinding(evaluation=case_evaluation_reference(evaluation),
            step_id=step.step_id, finding=finding) for evaluation in self._evaluations() for step in evaluation.steps
            for finding in step.requirements if finding.requirement_id in step.mandatory_unknown or finding.status == "conflicted"]
        return {"basis": self.basis.model_dump(mode="json"),
                "evidence_sources": [item.model_dump(mode="json") for item in self.evidence_sources],
                "sop_definition": self.sop.model_dump(mode="json"),
                "available_sop_step_ids": list(self.available_step_ids),
                "evaluated_sop_step_ids": list(self.initial_step_ids),
                "sop_evaluations": [item.model_dump(mode="json") for item in self._evaluations()],
                "sop_citations": [item.model_dump(mode="json") for item in steps],
                "source_findings": [item.model_dump(mode="json") for item in findings],
                "dt_contexts": [{"reference": _context_reference(item).model_dump(mode="json"),
                                 "context": item.model_dump(mode="json")}
                                for item in self._contexts()],
                "source_receipt_ids": list(self.source_receipt_ids)}

    def refresh(self, state: IncidentState) -> PreparedSources:
        if self.state is None:
            raise ValueError("B1 cannot replace its evidence basis with State")
        if bind_incident_state(state) == bind_incident_state(self.state):
            return self
        prepared = prepare_sources(self.case, self.configuration, self.run_id, self.incident_id,
            self.records, state, self.clock, self.new_id, root=self.root)
        prepared.source_history = [*self.source_history, self.material()]
        return prepared

    def resolve_selection(self, key: RawSelectionKey) -> SelectedEvidence | None:
        return SelectedEvidence(self._selection, self._record_bytes) if key == self._selection else None

    def sop_json(self, reference: CaseProcedureRef) -> bytes | None:
        self._check_files()
        return self._sop_bytes if reference == self.sop_ref else None

    def map_json(self, identity: MapIdentity) -> bytes | None:
        self._check_files()
        return self._map_bytes if identity == self.map_identity else None

    def evidence_json(self, reference: EvidenceSourceRef) -> bytes | None:
        return self._evidence_bytes.get(reference)

    def state_json(self, binding: StateBinding) -> bytes | None:
        if self.state is None or binding != bind_incident_state(self.state):
            return None
        return write_stable_json(self.state.model_dump(mode="json"))

    def load_state(self, binding: StateBinding) -> object | None:
        return self.state_json(binding)

    def load_map(self, reference: MapReference) -> object | None:
        self._check_files()
        return self._map_bytes if reference == self.map_ref else None

    def context_json(self, reference: RawDtContextRef) -> bytes | None:
        context = self._raw_contexts.get(reference.context_id)
        if context is None or raw_context_reference(context) != reference:
            return None
        return write_stable_json(context.model_dump(mode="json"))

    def load_context(self, reference: DtContextArtifactRef) -> object | None:
        context = self._state_contexts.get(reference.context_id)
        if context is None or _context_reference(context) != reference:
            return None
        return write_stable_json(context.model_dump(mode="json"))

    def evaluation_json(self, reference: RawCaseEvaluationRef | StateCaseEvaluationRef) -> bytes | None:
        for evaluation in self._evaluations():
            if case_evaluation_reference(evaluation) == reference:
                return write_stable_json(evaluation.model_dump(mode="json"))
        return None

    async def verify_basis(self, basis: CommonBasis,
                           evidence_sources: tuple[EvidenceSourceRef, ...]) -> tuple[AnyEvidenceRecord, ...]:
        self._check_files()
        if basis != self.basis or evidence_sources != self.evidence_sources:
            raise RawSourceError("BENCHMARK_SOURCE_BASIS_CHANGED", "The request uses a different delivered source selection")
        if isinstance(basis, RawEvidenceScopeBasis):
            return verify_raw_evidence(basis.scope, self)
        await self.verified_state(basis.state)
        return self.records

    async def verified_state(self, binding: StateBinding) -> IncidentState:
        if self.state is None:
            raise RawSourceError("STATE_UNAVAILABLE", "A raw-evidence run has no incident State source")
        verify_state_binding(binding, self.state)
        return IncidentState.model_validate(self.state.model_dump(mode="json"))

    async def verify_context(self, reference: RawDtContextRef | DtContextArtifactRef) -> RawDtContext | DtContext:
        self._check_files()
        if isinstance(reference, RawDtContextRef):
            if self.raw_context_service is None:
                raise RawSourceError("CONTEXT_FAMILY_MISMATCH", "A State run cannot use a raw context")
            return self.raw_context_service.check_saved_context(reference)
        if self.state_context_service is None:
            raise RawSourceError("CONTEXT_FAMILY_MISMATCH", "An evidence run cannot use a State context")
        return self.state_context_service.check_saved_context(reference)

    async def verify_evaluation(self, reference: RawCaseEvaluationRef | StateCaseEvaluationRef) -> RawCaseSopEvaluation | StateCaseSopEvaluation:
        self._check_files()
        if isinstance(reference, RawCaseEvaluationRef):
            if self.raw_sop_service is None:
                raise RawSourceError("SOP_FAMILY_MISMATCH", "A State run cannot use a raw SOP evaluation")
            return self.raw_sop_service.check_saved_context(reference, self)
        if self.state_sop_service is None:
            raise RawSourceError("SOP_FAMILY_MISMATCH", "An evidence run cannot use a State SOP evaluation")
        return self.state_sop_service.check_saved_context(reference, self)

    async def verify_receipt(self, receipt_id: str) -> SourceReceipt:
        receipt = self._receipts.get(receipt_id)
        if receipt is None:
            raise RawSourceError("SOURCE_READ_NOT_DELIVERED", "The run did not receive that source observation")
        artifact = receipt.observation.artifact
        if isinstance(artifact, (RawCaseSopEvaluation, StateCaseSopEvaluation)):
            checked: ObservedArtifact = await self.verify_evaluation(case_evaluation_reference(artifact))
        else:
            checked = await self.verify_context(_context_reference(artifact))
        if not raw_documents_equal(checked, artifact):
            raise RawSourceError("SOURCE_READ_CHANGED", "The delivered source no longer matches its original read")
        return receipt


def prepare_sources(
    case: Mapping[str, object], configuration: str, run_id: str, incident_id: str,
    records: tuple[AnyEvidenceRecord, ...], state: IncidentState | None,
    clock: Callable[[], str], new_id: Callable[[], str], *, root: Path,
) -> PreparedSources:
    return PreparedSources(root=root, case=case, configuration=configuration, run_id=run_id,
        incident_id=incident_id, records=records, state=state, clock=clock, new_id=new_id)
