"""Original run/case provenance cannot be installed from a model label or receipt."""

from pathlib import Path

import pytest

from incident_platform.contracts.raw_evidence import RawSourceError
from incident_platform.experiments.dev30_catalog import load_dev30_catalog
from incident_platform.experiments.dev30_source_installation import (
    Dev30RunBinding,
    Dev30SourceInstallation,
)
from incident_platform.inference.model import RunContext
from incident_platform.ingestion.service import EvidenceIngestionService, InMemoryEvidenceCanonicalStore

_REPO = Path(__file__).resolve().parents[3]


def test_source_registry_binds_original_run_case_and_parent_trace() -> None:
    case, other, *_ = load_dev30_catalog(_REPO)
    selected = Dev30RunBinding("run-b4", "incident-b4", "trace-b4", case.case_id, "off")
    owner = Dev30SourceInstallation(_REPO, (selected,))
    context = RunContext(run_id=selected.run_id, incident_id=selected.incident_id,
                         trace_id=selected.ingestion_parent_trace_id, state_version=None, role=None)
    store = InMemoryEvidenceCanonicalStore()
    sink = EvidenceIngestionService(store)
    with pytest.raises(RawSourceError) as caught:
        owner.ingestion_sink(context, other.scenario, sink)
    assert caught.value.code == "DEV30_CASE_MISMATCH"
    assert not store.accepted
    owner.ingestion_sink(context, case.scenario, sink)
    with pytest.raises(RawSourceError) as repeated:
        owner.ingestion_sink(context, case.scenario, sink)
    assert repeated.value.code == "DEV30_INGESTION_REPEATED"


@pytest.mark.parametrize("changed", ({"run_id": "foreign-run"}, {"incident_id": "b3-incident"},
                                    {"trace_id": "foreign-parent"}))
def test_foreign_owner_context_is_refused_before_sink_access(changed: dict[str, str]) -> None:
    case = load_dev30_catalog(_REPO)[0]
    selected = Dev30RunBinding("run-b4", "incident-b4", "trace-b4", case.case_id, "on")
    owner = Dev30SourceInstallation(_REPO, (selected,))
    context = RunContext(run_id=selected.run_id, incident_id=selected.incident_id,
                         trace_id=selected.ingestion_parent_trace_id, state_version=None, role=None)
    context = RunContext.model_validate({**context.model_dump(), **changed})
    store = InMemoryEvidenceCanonicalStore()
    with pytest.raises(RawSourceError):
        owner.ingestion_sink(context, case.scenario, EvidenceIngestionService(store))
    assert not store.accepted
