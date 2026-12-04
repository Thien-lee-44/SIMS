"""Find and check the SOP and Digital Twin sources for a case."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from incident_platform.contracts.raw_evidence import (
    SOURCE_CASE_MISMATCH,
    SOURCE_EVIDENCE_MISMATCH,
    RawEvidenceReader,
    RawEvidenceScope,
    RawSourceError,
    verify_raw_evidence,
)
from incident_platform.contracts.reply_check_codes import EVIDENCE_SCOPE_MISMATCH
from incident_platform.digital_twin.context_model import ContextQuery
from incident_platform.digital_twin.context_service import ContextService
from incident_platform.digital_twin.query_model import GraphQuery, MapIdentity
from incident_platform.digital_twin.raw_context import RawContextQuery, RawContextService
from incident_platform.evidence.loader import load_evidence_json
from incident_platform.experiments.inputs.digital_twin_conditions import (
    DIGITAL_TWIN_OFF,
    DIGITAL_TWIN_ON,
    DigitalTwinCondition,
)
from incident_platform.experiments.sources.case_catalog import find_case_key
from incident_platform.sop.evaluation_sources import EvidenceSourceRef
from incident_platform.sop.location_definition import CaseProcedureRef
from incident_platform.sop.location_evaluation import RawCaseSopService, StateCaseSopService
from incident_platform.sop.location_models import RawCaseSourceSelection, StateCaseSourceSelection
from incident_platform.sop.source_check_inputs import (
    RawReplayPolicy,
    ReplayReadPolicy,
    ReplaySources,
    StateReplayPolicy,
    map_reference,
)
from incident_platform.sop.source_profile import (
    check_installed_case_source_bytes,
    install_case_sources,
)
from incident_platform.state.binding import StateBinding, verify_state_binding
from incident_platform.state.loader import load_incident_state_json


@dataclass(frozen=True)
class CaseSourcesForEvidence:
    sources: ReplaySources
    service: RawCaseSopService
    contexts: RawContextService | None
    selection: RawCaseSourceSelection
    queries: tuple[RawContextQuery, ...]


@dataclass(frozen=True)
class CaseSourcesForState:
    sources: ReplaySources
    service: StateCaseSopService
    contexts: ContextService | None
    selection: StateCaseSourceSelection
    queries: tuple[ContextQuery, ...]


@dataclass(frozen=True)
class CaseSources:
    """Application inspection value; case labels never become reasoning input."""

    root: Path
    case_id: str
    scenario_id: str
    scenario_input_id: str
    dt_mode: DigitalTwinCondition
    case_index: int
    source_profile_sha256: str
    replay_origin: str
    sop: CaseProcedureRef
    sop_bytes: bytes
    step_ids: tuple[str, ...]
    location_queries: tuple[GraphQuery, ...]
    map_identity: MapIdentity
    map_bytes: bytes | None

    @property
    def available_queries(self) -> tuple[GraphQuery, ...]:
        return self.location_queries if self.dt_mode == DIGITAL_TWIN_ON else ()

    def _recheck(self) -> None:
        # A parsed result or matching checksum does not set up a trusted reader.
        if self != load_case_sources(self.root, self.case_id, self.dt_mode):
            raise RawSourceError("CASE_SOURCE_MISMATCH", "source binding differs from installed original files")

    def prepare_raw(
        self, *, evidence: RawEvidenceReader, scope: RawEvidenceScope,
        new_context_id: Callable[[], str],
    ) -> CaseSourcesForEvidence:
        self._recheck()
        scope = RawEvidenceScope.model_validate(scope)
        verify_raw_evidence(scope, evidence)
        sources = ReplaySources(self.root, self.case_index, self.source_profile_sha256, None, {})
        contexts = None
        if self.dt_mode == DIGITAL_TWIN_ON:
            policy = ReplayReadPolicy(self.root, self.case_index, self.source_profile_sha256,
                                      scope.selection.run_id, scope, None)
            contexts = RawContextService(
                evidence=evidence, sources=sources, policy=RawReplayPolicy(policy),
                clock=lambda: self.replay_origin, new_context_id=new_context_id,
                require_current_access=True,
            )
        return CaseSourcesForEvidence(
            sources, RawCaseSopService(evidence=evidence, sources=sources, contexts=contexts),
            contexts, RawCaseSourceSelection(scope=scope, sop=self.sop, step_ids=self.step_ids, contexts=()),
            tuple(RawContextQuery(scope=scope, query=query) for query in self.available_queries),
        )

    def prepare_state(
        self, *, state: StateBinding, state_bytes: bytes,
        evidence: dict[tuple[str, str], bytes], new_context_id: Callable[[], str],
    ) -> CaseSourcesForState:
        self._recheck()
        state = StateBinding.model_validate(state)
        current = load_incident_state_json(state_bytes)
        verify_state_binding(state, current)
        if set(evidence) != {(ref.run_id, ref.evidence_id) for ref in current.evidence_refs}:
            raise RawSourceError(EVIDENCE_SCOPE_MISMATCH, "complete State evidence required")
        references = []
        for (run_id, evidence_id), raw in evidence.items():
            record = load_evidence_json(raw)
            if run_id != state.run_id or record.evidence_id != evidence_id:
                raise RawSourceError(SOURCE_EVIDENCE_MISMATCH, "evidence differs from original State selection")
            references.append(EvidenceSourceRef(schema_id=record.schema_id,
                                                run_id=run_id, evidence_id=evidence_id))
        sources = ReplaySources(self.root, self.case_index, self.source_profile_sha256,
                                (state, state_bytes), evidence)
        contexts = None
        if self.dt_mode == DIGITAL_TWIN_ON:
            policy = ReplayReadPolicy(self.root, self.case_index, self.source_profile_sha256,
                                      state.run_id, None, state)
            contexts = ContextService(sources=sources, policy=StateReplayPolicy(policy),
                                      clock=lambda: self.replay_origin, new_context_id=new_context_id,
                                      require_current_access=True)
        return CaseSourcesForState(
            sources, StateCaseSopService(sources=sources, contexts=contexts), contexts,
            StateCaseSourceSelection(state=state, sop=self.sop, step_ids=self.step_ids,
                                   evidence_sources=tuple(references), contexts=()),
            tuple(ContextQuery.model_validate({**query.model_dump(), "state": state,
                                               "map_ref": map_reference(query.map_ref)})
                  for query in self.available_queries),
        )


def load_case_sources(root: Path, case_id: str, dt_mode: DigitalTwinCondition) -> CaseSources:
    """Read independently pinned original files; no ingestion, evaluation or dispatch."""
    if type(cast(object, dt_mode)) is not str or dt_mode not in (DIGITAL_TWIN_ON, DIGITAL_TWIN_OFF):
        raise ValueError("Digital Twin mode must be explicitly on or off")
    root = root.resolve(strict=True)
    installed = install_case_sources(root)
    selected = find_case_key(installed, case_id)
    if selected is None:
        raise RawSourceError(SOURCE_CASE_MISMATCH, "case is outside the comparison list")
    # Files can change during case selection, even on a cache hit.
    check_installed_case_source_bytes(installed)
    index = next(index for index, case in enumerate(installed.document.cases)
                 if (case.scenario_id, case.scenario_input_id) == (selected.scenario_id, selected.scenario_input_id))
    case = installed.document.cases[index]
    return CaseSources(
        root, case_id, selected.scenario_id, selected.scenario_input_id, dt_mode, index,
        installed.original_profile_sha256, installed.document.replay_origin,
        case.sop, installed.sop_bytes[index], case.step_ids,
        tuple(query.query for query in case.location_queries), installed.document.map_ref,
        installed.map_bytes if dt_mode == DIGITAL_TWIN_ON else None,
    )
