"""Check source reads after evidence ingestion with in-memory services."""

import asyncio
import gc
import json
from collections.abc import Callable
from datetime import datetime
from itertools import count
from pathlib import Path
from typing import cast
from weakref import ref

import pytest
from pydantic import ValidationError

from incident_platform.agents.role_ids import ROLE_PLANNING
from incident_platform.contracts.procedure_applicability import SOP_APPLICABILITY_UNKNOWN
from incident_platform.contracts.procedure_check_codes import SOURCE_POLICY_UNAVAILABLE
from incident_platform.contracts.raw_evidence import (
    RawEvidenceScope,
    RawSelectionKey,
    RawSourceError,
    bind_raw_evidence,
)
from incident_platform.contracts.source_operations import (
    DIGITAL_TWIN_SOURCE_TOOL,
    SOP_CHECK_TOOL,
    SOP_MISSING_FACTS_TOOL,
)
from incident_platform.experiments.inputs.digital_twin_conditions import (
    DIGITAL_TWIN_OFF,
    DIGITAL_TWIN_ON,
    DigitalTwinCondition,
)
from incident_platform.experiments.sources.case_sources import load_case_sources
from incident_platform.experiments.sources.evidence_ingestion import IngestedRawEvidence
from incident_platform.experiments.sources.ingestion import CaseEvidenceIngestion
from incident_platform.experiments.sources.source_check import _state_session, install_case_replay
from incident_platform.experiments.sources.source_reads import (
    CaseSourceReader,
    install_raw_observed_sources,
    install_state_observed_sources,
    load_case_source_read,
)
from incident_platform.experiments.storage.run_records import RUN_COMPLETED
from incident_platform.inference.model import RunContext, SourceToolKind, ToolDeclaration
from incident_platform.ingestion.service import (
    AcceptedEvidence,
    EvidenceIngestionService,
    InMemoryEvidenceStore,
)
from incident_platform.persistence.state_store import PostgresStore
from incident_platform.scenario.runner import RunRequest, run_scenario
from incident_platform.scenario.scheduler import (
    SUBMISSION_REJECTED,
    EvidenceSubmission,
    ReplayConfig,
    SubmissionResult,
)
from incident_platform.sop.location_models import RawCaseSopEvaluation, StateCaseSopEvaluation
from incident_platform.sop.source_profile import reuse_case_source_checks
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.model import IncidentState
from incident_platform.tools.model import ToolExecution
from incident_platform.tools.source_contracts import (
    CaseSourceToolObservation,
    SourceToolDataKind,
    SourceToolObservation,
    SourceToolSelection,
)

ROOT = Path(__file__).resolve().parents[5]
CASE = "smoke-in-corridor-complete-evidence"


def ids() -> Callable[[], str]:
    values = count()
    return lambda: f"source-read-{next(values)}"


async def raw_source_reader(mode: DigitalTwinCondition = "on") -> tuple[CaseSourceReader, CaseEvidenceIngestion, IngestedRawEvidence, RawEvidenceScope]:
    binding = load_case_sources(ROOT, CASE, mode)
    context = RunContext(run_id="raw-source-test", incident_id="test-source-incident", trace_id="raw-trace",
                         state_version=None, role=None)
    store = InMemoryEvidenceStore()
    ingestion = CaseEvidenceIngestion(binding, context, EvidenceIngestionService(store))
    _, catalog = install_case_replay(ROOT)
    result = await run_scenario(catalog, RunRequest(binding.scenario_id, binding.scenario_input_id, "clean"),
                                ingestion, ReplayConfig(datetime.fromisoformat(binding.replay_origin), "unpaced"),
                                new_run_id=lambda: context.run_id)
    assert result.execution_status == RUN_COMPLETED
    key = RawSelectionKey(run_id=context.run_id, incident_id=context.incident_id,
                          selection_id="complete", selection_policy_id="actual-ingestion")
    evidence = IngestedRawEvidence(store, key)
    scope = bind_raw_evidence(key, evidence)
    reader = await install_raw_observed_sources(binding=binding, context=context, ingestion=ingestion,
                                               evidence=evidence, scope=scope, new_id=ids())
    return reader, ingestion, evidence, scope


async def read(reader: CaseSourceReader, name: str, resource: str) -> CaseSourceToolObservation:
    definition = reader.registry.resolve(ToolDeclaration(name=name, source_kind=SourceToolKind.CASE))
    assert definition is not None
    observation = await definition.handler(reader.context, SourceToolSelection(resource_id=resource))
    assert isinstance(observation, CaseSourceToolObservation)
    await reader.consume(ToolExecution("original-action", "succeeded", observation, None, True))
    return observation


async def test_raw_source_reads_can_be_checked_without_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("incident_platform.experiments.sources.case_sources.load_incident_state_json",
                        lambda *_: pytest.fail("raw sources cannot load State"))
    monkeypatch.setattr("incident_platform.sop.location_evaluation.load_incident_state_json",
                        lambda *_: pytest.fail("raw source evaluation cannot load State"))
    monkeypatch.setattr("incident_platform.state.assembly.create_initial_incident_state",
                        lambda **_: pytest.fail("raw sources cannot construct State"))
    reader, _, _, _ = await raw_source_reader()
    before = reader.basis
    await read(reader, DIGITAL_TWIN_SOURCE_TOOL, "dt-location-0")
    observed = await read(reader, SOP_MISSING_FACTS_TOOL, "sop-main")
    assert isinstance(observed.artifact, RawCaseSopEvaluation)
    assert observed.schema_id == SourceToolDataKind.CASE_READ
    assert "schema_version" not in observed.model_dump(mode="json")
    assert reader.basis == before and len(reader.delivered_receipt_ids) == 2
    assert len(observed.artifact.steps) == 8
    assert await reader.verify_evaluation(reader.evaluations[0]) == observed.artifact
    assert await reader.verify_context(reader.context_references[0])
    for receipt in reader.source_receipts:
        assert await reader.verify_receipt(receipt.receipt_id) == receipt
    assert "case_id" not in observed.model_dump_json()
    assert "case_id" not in str(await reader.reasoning_input())
    with pytest.raises(ValidationError):
        SourceToolObservation.model_validate(observed.model_dump())


async def test_source_is_released_after_the_last_tool_handler() -> None:
    with reuse_case_source_checks():
        reader, _, _, _ = await raw_source_reader()
        context = reader.context
        reader_reference = ref(reader)
        registry = reader.registry

        del reader
        assert reader_reference() is not None
        tool = registry.resolve(ToolDeclaration(name=DIGITAL_TWIN_SOURCE_TOOL, source_kind=SourceToolKind.CASE))
        assert tool is not None
        del registry
        result = await tool.handler(context, SourceToolSelection(resource_id="dt-location-0"))
        assert isinstance(result, CaseSourceToolObservation)

        # Garbage collection would hide references held after the last caller.
        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            del tool
            assert reader_reference() is None
        finally:
            if gc_was_enabled:
                gc.enable()


async def test_dt_off_keeps_all_requirements_and_denies_both_direct_and_reference_reads() -> None:
    reader, _, _, _ = await raw_source_reader("off")
    assert reader.source_profile.digital_twin == ()
    assert reader.context_references == ()
    definition = reader.registry.resolve(ToolDeclaration(name=DIGITAL_TWIN_SOURCE_TOOL, source_kind=SourceToolKind.CASE))
    assert definition is not None
    with pytest.raises(RawSourceError) as denied:
        await definition.handler(reader.context, SourceToolSelection(resource_id="dt-location-0"))
    assert denied.value.code == "SOURCE_READ_DENIED"
    observed = await read(reader, SOP_CHECK_TOOL, "sop-main")
    assert isinstance(observed.artifact, RawCaseSopEvaluation)
    assert tuple(step.step_id for step in observed.artifact.steps) == reader.binding.step_ids
    assert observed.artifact.steps[1].applicability == SOP_APPLICABILITY_UNKNOWN
    assert all(fact.reason_code == SOURCE_POLICY_UNAVAILABLE for fact in observed.artifact.steps[1].requirements)


async def test_matching_saved_record_does_not_grant_source_access() -> None:
    reader, ingestion, evidence, scope = await raw_source_reader()
    await read(reader, SOP_CHECK_TOOL, "sop-main")
    parsed = load_case_source_read(reader.source_receipts[0].model_dump_json())
    assert parsed == reader.source_receipts[0]
    with pytest.raises(ValidationError, match="schema_version"):
        load_case_source_read(json.dumps(parsed.model_dump(mode="json") | {"schema_version": "unexpected_format"}))
    replacement = await install_raw_observed_sources(binding=reader.binding, context=reader.context,
        ingestion=ingestion, evidence=evidence, scope=scope, new_id=ids())
    with pytest.raises(RawSourceError) as missing_read:
        await replacement.verify_receipt(parsed.receipt_id)
    assert missing_read.value.code == "SOURCE_READ_NOT_SAVED"
    wrong = load_case_sources(ROOT, "smoke-near-power-panel-complete-evidence", DIGITAL_TWIN_ON)
    with pytest.raises(RawSourceError) as mismatched:
        await install_raw_observed_sources(binding=wrong, context=reader.context, ingestion=ingestion,
                                            evidence=evidence, scope=scope, new_id=ids())
    assert mismatched.value.code == "SOURCE_RUN_MISMATCH"


async def test_role_changes_share_receipts_only_inside_the_original_trace_and_basis() -> None:
    reader, _, _, _ = await raw_source_reader()
    tool = ToolDeclaration(name=SOP_CHECK_TOOL, source_kind=SourceToolKind.CASE)
    arguments = SourceToolSelection(resource_id="sop-main")
    role = reader.context.model_copy(update={"role": ROLE_PLANNING})
    assert reader.authorize(role, tool, arguments)
    assert not reader.authorize(role.model_copy(update={"trace_id": "different-trace"}), tool, arguments)
    assert not reader.authorize(role.model_copy(update={"state_version": 1}), tool, arguments)


async def test_original_handler_result_cannot_be_consumed_twice() -> None:
    reader, _, _, _ = await raw_source_reader()
    observed = await read(reader, SOP_CHECK_TOOL, "sop-main")
    with pytest.raises(RawSourceError):
        await reader.consume(ToolExecution("repeated-action", "succeeded", observed, None, True))
    assert len(reader.delivered_receipt_ids) == 1


class ReadOnlyStateStore:
    """The in-memory reader only exposes data. The original B2 session collects it."""

    def __init__(self, state: IncidentState, evidence: tuple[AcceptedEvidence, ...]) -> None:
        self.state, self.records = state, evidence

    async def current_state(self, run_id: str, incident_id: str) -> IncidentState | None:
        return self.state if (run_id, incident_id) == (self.state.run_id, self.state.incident_id) else None

    async def evidence(self, run_id: str, evidence_id: str) -> AcceptedEvidence | None:
        return next((item for item in self.records
                     if (item.delivery.run_id, item.record.evidence_id) == (run_id, evidence_id)), None)

    async def evidence_many(
        self, run_id: str, evidence_ids: tuple[str, ...],
    ) -> tuple[AcceptedEvidence | None, ...]:
        return tuple([await self.evidence(run_id, evidence_id) for evidence_id in evidence_ids])


@pytest.mark.parametrize("mode", ["on", "off"])
async def test_source_reads_leave_incident_state_counts_and_items_unchanged(mode: DigitalTwinCondition) -> None:
    binding = load_case_sources(ROOT, CASE, mode)
    context = RunContext(run_id="state-source-test", incident_id="state-incident", trace_id="state-trace",
                         state_version=0, role=None)
    session = _state_session(context.run_id, context.incident_id, binding.replay_origin)
    ingestion = CaseEvidenceIngestion(binding, context, session)
    _, catalog = install_case_replay(ROOT)
    result = await run_scenario(catalog, RunRequest(binding.scenario_id, binding.scenario_input_id, "clean"),
        ingestion, ReplayConfig(datetime.fromisoformat(binding.replay_origin), "unpaced"), new_run_id=lambda: context.run_id)
    assert result.execution_status == RUN_COMPLETED
    before = session.current_state
    current = context.model_copy(update={"state_version": before.state_version})
    store = ReadOnlyStateStore(before, ingestion.expected_evidence)
    reader = await install_state_observed_sources(binding=binding, context=current, ingestion=ingestion,
        store=cast(PostgresStore, store), new_id=ids())
    if mode == "on":
        await read(reader, DIGITAL_TWIN_SOURCE_TOOL, "dt-location-0")
    observation = await read(reader, SOP_MISSING_FACTS_TOOL, "sop-main")
    assert isinstance(observation.artifact, StateCaseSopEvaluation)
    assert await reader.verify_evaluation(reader.evaluations[0]) == observation.artifact
    assert await reader.verified_state(bind_incident_state(before)) == before
    assert session.current_state == before and store.state == before
    assert store.state.routing_metadata.retrieval_count == 0
    assert store.state.mandatory_missing_information == ()
    assert store.state.sop_applicability == () and store.state.digital_twin_context_refs == ()
    store.state = before.model_copy(update={"state_version": before.state_version + 1})
    with pytest.raises(RawSourceError) as stale:
        await reader.verify_evaluation(reader.evaluations[0])
    assert stale.value.code == "SOURCE_STATE_MISMATCH"


async def test_unacknowledged_ingestion_never_grants_source_access_or_retries() -> None:
    class CancelledSender:
        calls = 0

        async def submit(self, submission: EvidenceSubmission) -> SubmissionResult:
            self.calls += 1
            raise asyncio.CancelledError

    binding = load_case_sources(ROOT, CASE, DIGITAL_TWIN_ON)
    context = RunContext(run_id="cancel-run", incident_id="cancel-incident", trace_id="cancel-trace", state_version=None, role=None)
    sender = CancelledSender()
    ingestion = CaseEvidenceIngestion(binding, context, sender)
    first = ingestion._expected[0]
    with pytest.raises(asyncio.CancelledError):
        await ingestion.submit(first)
    with pytest.raises(RawSourceError):
        ingestion.require_complete()
    with pytest.raises(RawSourceError):
        await ingestion.submit(first)
    assert sender.calls == 1


async def test_definitive_rejection_keeps_original_outcomes_without_source_admission() -> None:
    class RejectedSender:
        calls = 0

        async def submit(self, submission: EvidenceSubmission) -> SubmissionResult:
            self.calls += 1
            return SubmissionResult(SUBMISSION_REJECTED, {"code": "ORIGINAL_REJECTION"})

    binding = load_case_sources(ROOT, CASE, DIGITAL_TWIN_OFF)
    context = RunContext(run_id="rejected-run", incident_id="rejected-incident", trace_id="rejected-trace",
                         state_version=None, role=None)
    sender = RejectedSender()
    ingestion = CaseEvidenceIngestion(binding, context, sender)
    for submission in ingestion._expected:
        observed = await ingestion.submit(submission)
        assert observed == SubmissionResult(SUBMISSION_REJECTED, {"code": "ORIGINAL_REJECTION"})
    assert sender.calls == len(ingestion._expected)
    with pytest.raises(RawSourceError) as refused:
        ingestion.require_complete()
    assert refused.value.code == "EVIDENCE_DELIVERY_INCOMPLETE"
