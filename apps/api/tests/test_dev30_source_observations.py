"""Actual source reads over local native ingestion; no provider or external DB."""

import asyncio
from collections.abc import Callable
from datetime import datetime
from itertools import count
from pathlib import Path
from typing import cast

import pytest
from pydantic import ValidationError

from incident_platform.contracts.raw_evidence import RawEvidenceScope, RawSelectionKey, RawSourceError, bind_raw_evidence
from incident_platform.experiments.dev30_source_binding import DtMode, bind_dev30_sources
from incident_platform.experiments.dev30_source_ingestion import Dev30CaseIngestion
from incident_platform.experiments.dev30_source_observations import (
    Dev30ObservedSources,
    install_raw_observed_sources,
    install_state_observed_sources,
    load_dev30_source_read_receipt,
)
from incident_platform.experiments.raw_ingestion import IngestedRawEvidence
from incident_platform.experiments.source_tool_model import SourceToolObservation, SourceToolObservationV2, SourceToolSelection
from incident_platform.inference.model import RunContext, ToolDeclaration
from incident_platform.ingestion.service import AcceptedEvidence, EvidenceIngestionService, InMemoryEvidenceCanonicalStore
from incident_platform.persistence.store import PostgresStore
from incident_platform.scenario.runner import RunRequest, run_scenario
from incident_platform.scenario.scheduler import EvidenceSubmission, ReplayConfig, SubmissionResult
from incident_platform.sop.development_replay import _state_session, install_development_replay
from incident_platform.sop.location_models import RawSopEvaluationV2, SopEvaluationV2
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.model import IncidentState
from incident_platform.tools.model import ToolExecution

ROOT = Path(__file__).resolve().parents[3]
CASE = "fire-corridor-smoke-01.clean"


def ids() -> Callable[[], str]:
    values = count()
    return lambda: f"owned-read-{next(values)}"


async def raw_owner(mode: DtMode = "on") -> tuple[Dev30ObservedSources, Dev30CaseIngestion, IngestedRawEvidence, RawEvidenceScope]:
    binding = bind_dev30_sources(ROOT, CASE, mode)
    context = RunContext(run_id="dev30-raw", incident_id="dev30-incident", trace_id="raw-trace",
                         state_version=None, role=None)
    store = InMemoryEvidenceCanonicalStore()
    capture = Dev30CaseIngestion(binding, context, EvidenceIngestionService(store))
    _, catalog = install_development_replay(ROOT)
    result = await run_scenario(catalog, RunRequest(binding.scenario_id, binding.scenario_version, "clean"),
                                capture, ReplayConfig(datetime.fromisoformat(binding.replay_origin), "unpaced"),
                                new_run_id=lambda: context.run_id)
    assert result.execution_status == "completed"
    key = RawSelectionKey(run_id=context.run_id, incident_id=context.incident_id,
                          selection_id="complete", selection_policy_id="actual-ingestion", selection_policy_version="r1")
    evidence = IngestedRawEvidence(store, key)
    scope = bind_raw_evidence(key, evidence)
    owner = await install_raw_observed_sources(binding=binding, context=context, ingestion=capture,
                                               evidence=evidence, scope=scope, new_id=ids())
    return owner, capture, evidence, scope


async def read(owner: Dev30ObservedSources, name: str, resource: str) -> SourceToolObservationV2:
    definition = owner.registry.resolve(ToolDeclaration(name=name, version="2.0.0"))
    assert definition is not None
    observation = await definition.handler(owner.context, SourceToolSelection(resource_id=resource))
    assert isinstance(observation, SourceToolObservationV2)
    await owner.consume(ToolExecution("original-action", "succeeded", observation, None, True))
    return observation


async def test_raw_reads_reverify_original_receipts_without_any_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("incident_platform.experiments.dev30_source_binding.load_incident_state_json",
                        lambda *_: pytest.fail("raw sources cannot load State"))
    monkeypatch.setattr("incident_platform.sop.location_services.load_incident_state_json",
                        lambda *_: pytest.fail("raw source evaluation cannot load State"))
    monkeypatch.setattr("incident_platform.state.assembly.create_initial_incident_state",
                        lambda **_: pytest.fail("raw sources cannot construct State"))
    owner, _, _, _ = await raw_owner()
    before = owner.basis
    await read(owner, "source.dt.retrieve", "dt-location-0")
    observed = await read(owner, "source.sop.missing", "sop-main")
    assert isinstance(observed.artifact, RawSopEvaluationV2)
    assert owner.basis == before and len(owner.delivered_receipt_ids) == 2
    assert len(observed.artifact.steps) == 8
    assert await owner.verify_evaluation(owner.evaluations[0]) == observed.artifact
    assert await owner.verify_context(owner.context_references[0])
    for receipt in owner.source_receipts:
        assert await owner.verify_receipt(receipt.receipt_id) == receipt
    assert "case_id" not in observed.model_dump_json()
    assert "case_id" not in str(await owner.reasoning_input())
    with pytest.raises(ValidationError):
        SourceToolObservation.model_validate(observed.model_dump())


async def test_dt_off_keeps_all_requirements_and_denies_both_direct_and_reference_reads() -> None:
    owner, _, _, _ = await raw_owner("off")
    assert owner.source_profile.digital_twin == ()
    assert owner.context_references == ()
    definition = owner.registry.resolve(ToolDeclaration(name="source.dt.retrieve", version="2.0.0"))
    assert definition is not None
    with pytest.raises(RawSourceError) as denied:
        await definition.handler(owner.context, SourceToolSelection(resource_id="dt-location-0"))
    assert denied.value.code == "DEV30_SOURCE_DENIED"
    observed = await read(owner, "source.sop.evaluate", "sop-main")
    assert isinstance(observed.artifact, RawSopEvaluationV2)
    assert tuple(step.step_id for step in observed.artifact.steps) == owner.binding.step_ids
    assert observed.artifact.steps[1].applicability == "unknown"
    assert all(fact.reason_code == "SOURCE_POLICY_UNAVAILABLE" for fact in observed.artifact.steps[1].requirements)


async def test_parsed_receipts_and_matching_case_labels_do_not_install_an_owner() -> None:
    owner, capture, evidence, scope = await raw_owner()
    await read(owner, "source.sop.evaluate", "sop-main")
    parsed = load_dev30_source_read_receipt(owner.source_receipts[0].model_dump_json())
    assert parsed == owner.source_receipts[0]
    replacement = await install_raw_observed_sources(binding=owner.binding, context=owner.context,
        ingestion=capture, evidence=evidence, scope=scope, new_id=ids())
    with pytest.raises(RawSourceError) as unowned:
        await replacement.verify_receipt(parsed.receipt_id)
    assert unowned.value.code == "DEV30_READ_UNOWNED"
    wrong = bind_dev30_sources(ROOT, "fire-panel-smoke-01.clean", "on")
    with pytest.raises(RawSourceError) as mismatched:
        await install_raw_observed_sources(binding=wrong, context=owner.context, ingestion=capture,
                                            evidence=evidence, scope=scope, new_id=ids())
    assert mismatched.value.code == "DEV30_RUN_BINDING_MISMATCH"


async def test_role_changes_share_receipts_only_inside_the_original_trace_and_basis() -> None:
    owner, _, _, _ = await raw_owner()
    tool = ToolDeclaration(name="source.sop.evaluate", version="2.0.0")
    arguments = SourceToolSelection(resource_id="sop-main")
    role = owner.context.model_copy(update={"role": "planning"})
    assert owner.authorize(role, tool, arguments)
    assert not owner.authorize(role.model_copy(update={"trace_id": "different-trace"}), tool, arguments)
    assert not owner.authorize(role.model_copy(update={"state_version": 1}), tool, arguments)


async def test_original_handler_result_cannot_be_consumed_twice() -> None:
    owner, _, _, _ = await raw_owner()
    observed = await read(owner, "source.sop.evaluate", "sop-main")
    with pytest.raises(RawSourceError):
        await owner.consume(ToolExecution("repeated-action", "succeeded", observed, None, True))
    assert len(owner.delivered_receipt_ids) == 1


class ReadOnlyStateStore:
    """Test double exposes reads only; the original B2 session owns ingestion."""

    def __init__(self, state: IncidentState, evidence: tuple[AcceptedEvidence, ...]) -> None:
        self.state, self.records = state, evidence

    async def current_state(self, run_id: str, incident_id: str) -> IncidentState | None:
        return self.state if (run_id, incident_id) == (self.state.run_id, self.state.incident_id) else None

    async def evidence(self, run_id: str, evidence_id: str) -> AcceptedEvidence | None:
        return next((item for item in self.records
                     if (item.delivery.run_id, item.record.evidence_id) == (run_id, evidence_id)), None)


@pytest.mark.parametrize("mode", ["on", "off"])
async def test_state_reads_keep_canonical_basis_counters_and_item_catalog_unchanged(mode: DtMode) -> None:
    binding = bind_dev30_sources(ROOT, CASE, mode)
    context = RunContext(run_id="dev30-state", incident_id="state-incident", trace_id="state-trace",
                         state_version=0, role=None)
    session = _state_session(context.run_id, context.incident_id, binding.replay_origin)
    capture = Dev30CaseIngestion(binding, context, session)
    _, catalog = install_development_replay(ROOT)
    result = await run_scenario(catalog, RunRequest(binding.scenario_id, binding.scenario_version, "clean"),
        capture, ReplayConfig(datetime.fromisoformat(binding.replay_origin), "unpaced"), new_run_id=lambda: context.run_id)
    assert result.execution_status == "completed"
    before = session.current_state
    current = context.model_copy(update={"state_version": before.state_version})
    store = ReadOnlyStateStore(before, capture.expected_evidence)
    owner = await install_state_observed_sources(binding=binding, context=current, ingestion=capture,
        store=cast(PostgresStore, store), new_id=ids())
    if mode == "on":
        await read(owner, "source.dt.retrieve", "dt-location-0")
    observation = await read(owner, "source.sop.missing", "sop-main")
    assert isinstance(observation.artifact, SopEvaluationV2)
    assert await owner.verify_evaluation(owner.evaluations[0]) == observation.artifact
    assert await owner.verified_state(bind_incident_state(before)) == before
    assert session.current_state == before and store.state == before
    assert store.state.routing_metadata.retrieval_count == 0
    assert store.state.mandatory_missing_information == ()
    assert store.state.sop_applicability == () and store.state.digital_twin_context_refs == ()
    store.state = before.model_copy(update={"state_version": before.state_version + 1})
    with pytest.raises(RawSourceError) as stale:
        await owner.verify_evaluation(owner.evaluations[0])
    assert stale.value.code == "DEV30_STATE_MISMATCH"


async def test_unacknowledged_ingestion_never_grants_source_access_or_retries() -> None:
    class CancelledSink:
        calls = 0

        async def submit(self, submission: EvidenceSubmission) -> SubmissionResult:
            self.calls += 1
            raise asyncio.CancelledError

    binding = bind_dev30_sources(ROOT, CASE, "on")
    context = RunContext(run_id="cancel-run", incident_id="cancel-incident", trace_id="cancel-trace", state_version=None, role=None)
    sink = CancelledSink()
    capture = Dev30CaseIngestion(binding, context, sink)
    first = capture._expected[0]
    with pytest.raises(asyncio.CancelledError):
        await capture.submit(first)
    with pytest.raises(RawSourceError):
        capture.require_complete()
    with pytest.raises(RawSourceError):
        await capture.submit(first)
    assert sink.calls == 1


async def test_definitive_rejection_preserves_original_outcomes_without_source_admission() -> None:
    class RejectedSink:
        calls = 0

        async def submit(self, submission: EvidenceSubmission) -> SubmissionResult:
            self.calls += 1
            return SubmissionResult("rejected", {"code": "ORIGINAL_REJECTION"})

    binding = bind_dev30_sources(ROOT, CASE, "off")
    context = RunContext(run_id="rejected-run", incident_id="rejected-incident", trace_id="rejected-trace",
                         state_version=None, role=None)
    sink = RejectedSink()
    capture = Dev30CaseIngestion(binding, context, sink)
    for submission in capture._expected:
        observed = await capture.submit(submission)
        assert observed == SubmissionResult("rejected", {"code": "ORIGINAL_REJECTION"})
    assert sink.calls == len(capture._expected)
    with pytest.raises(RawSourceError) as refused:
        capture.require_complete()
    assert refused.value.code == "DEV30_INGESTION_INCOMPLETE"
