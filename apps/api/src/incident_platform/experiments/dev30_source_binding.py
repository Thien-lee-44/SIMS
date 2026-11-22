"""Case-bound DEV30 source preparation, without native receipts or model execution.

ADR0030/0032 source assessments remain v2. Preparing their independent owners
does not install them into the existing v1 common-tool/output/ledger consumers.
Pinned case sources do not authenticate caller-supplied State/evidence ingestion
lineage. An execution installer must establish that separately with its owner.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

from incident_platform.contracts.raw_evidence import (
    RawEvidenceOwner,
    RawEvidenceScope,
    RawSourceError,
    verify_raw_evidence,
)
from incident_platform.digital_twin.context_model import ContextQuery
from incident_platform.digital_twin.context_service import ContextService
from incident_platform.digital_twin.query_model import GraphQuery, SnapshotIdentity
from incident_platform.digital_twin.raw_context import RawContextQuery, RawContextService
from incident_platform.evidence.loader import load_evidence_json
from incident_platform.experiments.dev30_catalog import (
    _catalog_from_installed_profile,
    _install_dev30_profile,
)
from incident_platform.sop.development_owners import (
    RawReplayPolicy,
    ReplayReadPolicy,
    ReplaySources,
    StateReplayPolicy,
    snapshot_ref,
)
from incident_platform.sop.development_profile import recheck_installed_development_source_bytes
from incident_platform.sop.evaluation_sources import EvidenceSourceRef
from incident_platform.sop.location_definition import SopSourceRefV2
from incident_platform.sop.location_models import RawSourceSelectionV2, StateSourceSelectionV2
from incident_platform.sop.location_services import RawSourceServiceV2, StateSourceServiceV2
from incident_platform.state.binding import StateBinding, verify_state_binding
from incident_platform.state.loader import load_incident_state_json

DtMode = Literal["on", "off"]


@dataclass(frozen=True)
class PreparedDev30RawSources:
    sources: ReplaySources
    service: RawSourceServiceV2
    contexts: RawContextService | None
    selection: RawSourceSelectionV2
    queries: tuple[RawContextQuery, ...]


@dataclass(frozen=True)
class PreparedDev30StateSources:
    sources: ReplaySources
    service: StateSourceServiceV2
    contexts: ContextService | None
    selection: StateSourceSelectionV2
    queries: tuple[ContextQuery, ...]


@dataclass(frozen=True)
class Dev30SourceBinding:
    """Application inspection value; case labels never become reasoning input."""

    root: Path
    case_id: str
    scenario_id: str
    scenario_version: str
    dt_mode: DtMode
    case_index: int
    source_profile_sha256: str
    replay_origin: str
    sop: SopSourceRefV2
    sop_bytes: bytes
    step_ids: tuple[str, ...]
    location_queries: tuple[GraphQuery, ...]
    snapshot: SnapshotIdentity
    snapshot_bytes: bytes | None

    @property
    def available_queries(self) -> tuple[GraphQuery, ...]:
        return self.location_queries if self.dt_mode == "on" else ()

    def require_native_source_compatibility(self) -> None:
        """Fail before legacy config6/config7 dispatch: those exact readers require v1."""
        raise RawSourceError(
            "DEV30_NATIVE_SOURCE_V2_UNSUPPORTED",
            "legacy config6/config7 consumers require v1; use the explicit observed native8 installation for source2",
        )

    def _recheck(self) -> None:
        # A constructed inspection value or matching digest cannot install owners.
        if self != bind_dev30_sources(self.root, self.case_id, self.dt_mode):
            raise RawSourceError("DEV30_BINDING_MISMATCH", "source binding differs from installed original files")

    def prepare_raw(
        self, *, evidence: RawEvidenceOwner, scope: RawEvidenceScope,
        new_context_id: Callable[[], str],
    ) -> PreparedDev30RawSources:
        self._recheck()
        scope = RawEvidenceScope.model_validate(scope)
        verify_raw_evidence(scope, evidence)
        sources = ReplaySources(self.root, self.case_index, self.source_profile_sha256, None, {})
        contexts = None
        if self.dt_mode == "on":
            policy = ReplayReadPolicy(self.root, self.case_index, self.source_profile_sha256,
                                      scope.selection.run_id, scope, None)
            contexts = RawContextService(
                evidence=evidence, sources=sources, policy=RawReplayPolicy(policy),
                clock=lambda: self.replay_origin, new_context_id=new_context_id,
                require_current_access=True,
            )
        return PreparedDev30RawSources(
            sources, RawSourceServiceV2(evidence=evidence, sources=sources, contexts=contexts),
            contexts, RawSourceSelectionV2(scope=scope, sop=self.sop, step_ids=self.step_ids, contexts=()),
            tuple(RawContextQuery(scope=scope, query=query) for query in self.available_queries),
        )

    def prepare_state(
        self, *, state: StateBinding, state_bytes: bytes,
        evidence: dict[tuple[str, str], bytes], new_context_id: Callable[[], str],
    ) -> PreparedDev30StateSources:
        self._recheck()
        state = StateBinding.model_validate(state)
        current = load_incident_state_json(state_bytes)
        verify_state_binding(state, current)
        if set(evidence) != {(ref.run_id, ref.evidence_id) for ref in current.evidence_refs}:
            raise RawSourceError("EVIDENCE_SCOPE_MISMATCH", "complete State evidence required")
        references = []
        for (run_id, evidence_id), raw in evidence.items():
            record = load_evidence_json(raw)
            if run_id != state.run_id or record.evidence_id != evidence_id:
                raise RawSourceError("DEV30_EVIDENCE_MISMATCH", "evidence differs from original State selection")
            references.append(EvidenceSourceRef(schema_id="evidence_record", schema_version=record.schema_version,
                                                run_id=run_id, evidence_id=evidence_id))
        sources = ReplaySources(self.root, self.case_index, self.source_profile_sha256,
                                (state, state_bytes), evidence)
        contexts = None
        if self.dt_mode == "on":
            policy = ReplayReadPolicy(self.root, self.case_index, self.source_profile_sha256,
                                      state.run_id, None, state)
            contexts = ContextService(sources=sources, policy=StateReplayPolicy(policy),
                                      clock=lambda: self.replay_origin, new_context_id=new_context_id,
                                      require_current_access=True)
        return PreparedDev30StateSources(
            sources, StateSourceServiceV2(sources=sources, contexts=contexts), contexts,
            StateSourceSelectionV2(state=state, sop=self.sop, step_ids=self.step_ids,
                                   evidence_sources=tuple(references), contexts=()),
            tuple(ContextQuery.model_validate({**query.model_dump(), "state": state,
                                               "snapshot": snapshot_ref(query.snapshot)})
                  for query in self.available_queries),
        )


def bind_dev30_sources(root: Path, case_id: str, dt_mode: DtMode) -> Dev30SourceBinding:
    """Read independently pinned original files; no ingestion, evaluation or dispatch."""
    if type(cast(object, dt_mode)) is not str or dt_mode not in ("on", "off"):
        raise ValueError("DT mode must be explicitly on or off")
    root = root.resolve(strict=True)
    installed = _install_dev30_profile(root)
    selected = next((case for case in _catalog_from_installed_profile(installed) if case.case_id == case_id), None)
    if selected is None:
        raise RawSourceError("DEV30_CASE_MISMATCH", "case is outside the selected DEV30 catalog")
    # Preserve the second path/hash check against source bytes changed while
    # constructing the catalog, without semantically revalidating the same bytes.
    recheck_installed_development_source_bytes(installed)
    index = next(index for index, case in enumerate(installed.document.cases)
                 if (case.scenario_id, case.scenario_version) == (selected.scenario_id, selected.scenario_version))
    case = installed.document.cases[index]
    return Dev30SourceBinding(
        root, case_id, selected.scenario_id, selected.scenario_version, dt_mode, index,
        installed.original_profile_sha256, installed.document.replay_origin,
        case.sop, installed.sop_bytes[index], case.step_ids,
        tuple(query.query for query in case.location_queries), installed.document.snapshot,
        installed.snapshot_bytes if dt_mode == "on" else None,
    )
