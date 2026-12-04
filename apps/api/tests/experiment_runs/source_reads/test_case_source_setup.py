"""Check the source records before accepting them for a run."""

from pathlib import Path

import pytest

from incident_platform.contracts.raw_evidence import RawSourceError
from incident_platform.experiments.sources.case_catalog import load_comparison_cases
from incident_platform.experiments.sources.setup_case_sources import (
    CaseSourceSetup,
    RunCaseSelection,
)
from incident_platform.inference.model import RunContext
from incident_platform.ingestion.service import (
    EvidenceIngestionService,
    InMemoryEvidenceStore,
)

_REPO = Path(__file__).resolve().parents[5]


def test_source_registry_binds_original_run_case_and_parent_trace() -> None:
    case, other, *_ = load_comparison_cases(_REPO)
    selected = RunCaseSelection("run-b4", "incident-b4", "trace-b4", case.case_id, "off")
    setup = CaseSourceSetup(_REPO, (selected,))
    context = RunContext(run_id=selected.run_id, incident_id=selected.incident_id,
                         trace_id=selected.ingestion_parent_trace_id, state_version=None, role=None)
    store = InMemoryEvidenceStore()
    sender = EvidenceIngestionService(store)
    with pytest.raises(RawSourceError) as caught:
        setup.wrap_evidence_sender(context, other.scenario, sender)
    assert caught.value.code == "SOURCE_CASE_MISMATCH"
    assert not store.accepted
    setup.wrap_evidence_sender(context, case.scenario, sender)
    with pytest.raises(RawSourceError) as repeated:
        setup.wrap_evidence_sender(context, case.scenario, sender)
    assert repeated.value.code == "EVIDENCE_DELIVERY_ALREADY_STARTED"


@pytest.mark.parametrize("changed", ({"run_id": "foreign-run"}, {"incident_id": "b3-incident"},
                                    {"trace_id": "foreign-parent"}))
def test_ingestion_rejects_context_from_another_run(changed: dict[str, str]) -> None:
    case = load_comparison_cases(_REPO)[0]
    selected = RunCaseSelection("run-b4", "incident-b4", "trace-b4", case.case_id, "on")
    setup = CaseSourceSetup(_REPO, (selected,))
    context = RunContext(run_id=selected.run_id, incident_id=selected.incident_id,
                         trace_id=selected.ingestion_parent_trace_id, state_version=None, role=None)
    context = RunContext.model_validate({**context.model_dump(), **changed})
    store = InMemoryEvidenceStore()
    with pytest.raises(RawSourceError):
        setup.wrap_evidence_sender(context, case.scenario, EvidenceIngestionService(store))
    assert not store.accepted
