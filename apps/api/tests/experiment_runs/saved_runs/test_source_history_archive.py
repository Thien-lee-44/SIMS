"""Saved source history checks with independent in-memory readers."""

import dataclasses
import json
from pathlib import Path

import pytest
from sop_evaluation_test_setup import Sources, setup
from test_batch_archive_with_sources import attempts, env, plan, rewrite, write_bundle
from test_digital_twin_context import Environment, _environment
from test_digital_twin_state_integration import change
from test_sop_state_integration import addition

from incident_platform.digital_twin.context import DtContextValidationError
from incident_platform.digital_twin.state_updates import apply_dt_context_delta
from incident_platform.evidence.loader import dump_evidence
from incident_platform.evidence.model import EvidenceKind
from incident_platform.experiments.inputs.paired_plan import PairedRunPlan, ReservedAttempt
from incident_platform.experiments.runs.paired_execution import _unknown_usage, run_paired_batch
from incident_platform.experiments.runs.paired_runner import PairedRunAttempt
from incident_platform.experiments.storage.batch_export import ExportIntegrityError
from incident_platform.experiments.storage.paired_archive import check_saved_paired_runs
from incident_platform.experiments.storage.paired_checkpoints import FileCheckpointStore
from incident_platform.experiments.storage.paired_records import RawAndStateRunRecord
from incident_platform.experiments.storage.run_records import RUN_FAILED, SEED_UNKNOWN
from incident_platform.experiments.storage.source_archive import (
    SourceArchiveDependencies,
    _evaluation_sources,
)
from incident_platform.inference import FakeInferenceAdapter, FakeReply
from incident_platform.sop.definition_hash import hash_sop_definition
from incident_platform.sop.definition_io import load_sop_definition_json
from incident_platform.sop.evaluation import sop_evaluation_json_bytes
from incident_platform.sop.evaluation_sources import EvaluationRef, SopSourceRef
from incident_platform.sop.evaluator import evaluate_sop
from incident_platform.sop.state_updates import apply_sop_missing_information_delta
from incident_platform.state import StateDelta, dump_incident_state, parse_state_delta
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.evidence_session import EvidenceStateHistory
from incident_platform.tracing.model import (
    INCIDENT_STATE_TRACE_BASIS,
    LlmOperation,
    RawAndStateTrace,
)


class SavedSopEvaluations:
    def __init__(self) -> None:
        self.values: dict[str, bytes] = {}

    def load(self, reference: EvaluationRef) -> bytes | None:
        return self.values.get(reference.evaluation_id)


def command(history: EvidenceStateHistory, changes: list[object]) -> StateDelta:
    previous = history.accepted_deltas[-1]
    document = previous.model_dump(mode="json")
    document.update(
        delta_id=f"source-{history.current_state.state_version + 1}",
        from_state_version=history.current_state.state_version,
        to_state_version=history.current_state.state_version + 1,
        changes=changes,
        references={"evidence_refs": [], "sop_refs": [], "digital_twin_refs": []},
    )
    return parse_state_delta(document)


async def source_attempt(kind: str, *, inference: bool = False, declare_unused: bool = False) -> tuple[
    PairedRunPlan, PairedRunAttempt, SourceArchiveDependencies, Sources | None, Environment | None,
]:
    plan_data = plan()
    if not declare_unused:
        document = plan_data.model_dump(mode="python", exclude_unset=True)
        for factor in ("sop", "digital_twin"):
            document["case_plan"]["common_factors"][factor] = {
                "status": "unresolved", "identity": None, "version": None,
                "reason": "Synthetic saved sources; controlled source comparison is not claimed",
            }
        plan_data = PairedRunPlan.model_validate(document)
    original = (await attempts(plan_data))[1]
    assert original.state_history is not None
    history = original.state_history
    sop_sources = None
    saved_evaluations = SavedSopEvaluations()
    dt = None
    if kind in ("dt", "both"):
        dt = _environment(state=bind_incident_state(history.current_state))
        dt.sources.state = dump_incident_state(history.current_state)
        context = dt.service.retrieve(dt.query)
        reference = dt.sources.save_context(context)
        accepted = apply_dt_context_delta(
            history.current_state, command(history, [change(context)]), reference,
            context_service=dt.service,
        )
        history = dataclasses.replace(
            history, accepted_deltas=history.accepted_deltas + (accepted.delta,),
            current_state=accepted.state, final_binding=bind_incident_state(accepted.state),
            verified_dt_contexts=(accepted,),
        )
    if kind in ("sop", "both"):
        records = [dump_evidence(r) for r in history.stored_evidence_records]
        sop_sources, _state, inputs = setup(records, state=dump_incident_state(history.current_state))
        sop_sources.records = {
            (history.current_state.run_id, r["evidence_id"]): json.dumps(r).encode()
            for r in records
        }
        evaluation = evaluate_sop(
            "archive-evaluation", inputs, saved_state=history.current_state, source_reader=sop_sources,
        )
        saved_evaluations.values[evaluation.evaluation_id] = sop_evaluation_json_bytes(evaluation)
        accepted_sop = apply_sop_missing_information_delta(
            history.current_state, command(history, [addition(evaluation.missing_item_proposals[0])]),
            evaluation, source_reader=sop_sources,
        )
        history = dataclasses.replace(
            history, accepted_deltas=history.accepted_deltas + (accepted_sop.delta,),
            current_state=accepted_sop.state, final_binding=bind_incident_state(accepted_sop.state),
            verified_sop_evaluations=(accepted_sop,),
        )
    # Build a synthetic failure-before-inference record. No source-rich runtime or
    # provider execution is claimed by this artifact integration test.
    record = original.record.model_dump(mode="python")
    record.update(
        final_state=history.final_binding, execution_status=RUN_FAILED, failure_class="runner_error",
        failure_details={"code": "SYNTHETIC_BEFORE_INFERENCE"}, final_outcome=None,
        usage=_unknown_usage(), seed=None, seed_support=SEED_UNKNOWN,
    )
    record["artifact_refs"]["raw_output"] = None
    actions = original.action_trace.model_dump(mode="python")
    actions["events"] = tuple(
        e for e in original.action_trace.events if not isinstance(e.details.operation, LlmOperation)
    )
    result = dataclasses.replace(
        original, record=RawAndStateRunRecord.model_validate(record), state_history=history,
        artifacts=dataclasses.replace(original.artifacts, reasoning_input=None, raw_output=None, trace=()),
        action_trace=RawAndStateTrace.model_validate(actions),
    )
    if inference:
        request = original.artifacts.reasoning_input
        assert request is not None
        context = request.context.model_copy(update={"state_version": history.current_state.state_version})
        user = json.dumps({
            "current_state": dump_incident_state(history.current_state),
            "stored_evidence_records": [dump_evidence(r) for r in history.stored_evidence_records],
        }, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        request = request.model_copy(update={
            "context": context,
            "messages": (request.messages[0], request.messages[1].model_copy(update={"content": user})),
        })
        from incident_platform.tracing.model import StateBasis
        trace = original.action_trace.model_copy(update={"events": tuple(
            e.model_copy(update={"basis": StateBasis(kind=INCIDENT_STATE_TRACE_BASIS, state=history.final_binding)})
            if isinstance(e.details.operation, LlmOperation) else e
            for e in original.action_trace.events
        )})
        result = dataclasses.replace(
            original, state_history=history,
            record=original.record.model_copy(update={"final_state": history.final_binding}),
            artifacts=dataclasses.replace(original.artifacts, reasoning_input=request, trace=tuple(
                call.model_copy(update={"context": context}) for call in original.artifacts.trace
            )), action_trace=RawAndStateTrace.model_validate(trace),
        )
    return plan_data, result, SourceArchiveDependencies(
        sop=sop_sources, evaluations=saved_evaluations, contexts=dt.service if dt else None, dt_sources=dt.sources if dt else None,
    ), sop_sources, dt


@pytest.mark.parametrize("kind", ["sop", "dt", "both"])
async def test_source_history_roundtrip_and_independently_configured_checkpoint(
    tmp_path: Path, kind: str,
) -> None:
    plan_data, attempt, dependencies, sources, _dt = await source_attempt(kind)
    directory = tmp_path / "bundle"
    before_history = sources.history.evaluations.copy() if sources else None
    write_bundle(directory, plan_data, (attempt,), source_dependencies=dependencies)
    verified = check_saved_paired_runs(directory, source_dependencies=dependencies)
    assert verified.attempts[0].state_history.final_binding == attempt.state_history.final_binding
    assert verified.manifest.result_refs == ()
    assert any("state/sources/" in p for p in verified.content)
    if sources:
        assert sources.history.evaluations == before_history  # Candidate never promoted.
    with pytest.raises(ExportIntegrityError, match="independent application"):
        check_saved_paired_runs(directory)
    with pytest.raises(ExportIntegrityError, match="independent application"):
        FileCheckpointStore(tmp_path / "unconfigured-store").commit(directory, plan=plan_data, parent=None)
    store = FileCheckpointStore(tmp_path / "store", source_dependencies=dependencies)
    empty = tmp_path / "initial"
    write_bundle(empty, plan_data)
    head = store.commit(empty, plan=plan_data, parent=None)
    reserved = tmp_path / "reserved"
    write_bundle(
        reserved, plan_data, checkpoint_sequence=1, parent_manifest_sha256=head.manifest_sha256,
        in_flight=ReservedAttempt(
            run_id=attempt.record.run_id, trace_id=attempt.record.trace_id,
            config_id=attempt.record.config_id, retry_of_run_id=None, usage=_unknown_usage(),
        ),
    )
    head = store.commit(reserved, plan=plan_data, parent=head)
    committed = tmp_path / "committed"
    write_bundle(committed, plan_data, (attempt,), source_dependencies=dependencies,
                 checkpoint_sequence=2, parent_manifest_sha256=head.manifest_sha256)
    store.commit(committed, plan=plan_data, parent=head)
    restarted = FileCheckpointStore(tmp_path / "store", source_dependencies=dependencies)
    assert restarted.latest(plan_data).verified.attempts[0].state_history.final_binding == attempt.state_history.final_binding
    if kind == "both":
        continued = await run_paired_batch(
            plan_data, env(FakeInferenceAdapter([FakeReply(completion_text="{}")])),
            checkpoint_store=restarted, bundle_directory=tmp_path / "continued",
            source_dependencies=dependencies,
        )
        assert len(continued.verified.attempts) == 2
        assert continued.verified.attempts[0].state_history.final_binding == attempt.state_history.final_binding


@pytest.mark.parametrize("kind,fragment", [
    ("sop", "/sops/"), ("sop", "/evidence/"), ("sop", "/evaluation.json"),
    ("dt", "/building_map.json"), ("dt", "/context.json"), ("dt", "/saved-context.json"),
])
async def test_rehashed_source_tampering_cannot_replace_independent_sources(
    tmp_path: Path, kind: str, fragment: str,
) -> None:
    plan_data, attempt, dependencies, _sources, _dt = await source_attempt(kind)
    directory = tmp_path / "bundle"
    manifest = write_bundle(directory, plan_data, (attempt,), source_dependencies=dependencies)
    path = next(e.path for e in manifest.artifact_index if "state/sources/" in e.path and fragment in e.path)
    document = json.loads((directory / path).read_bytes())
    # A rehashed replacement with an otherwise valid object is still not the
    # saved source supplied by the app. A matching hash alone grants no access.
    if "sop_id" in document:
        document["title"] = "tampered source"
    elif "evidence_id" in document:
        document["payload"] = {"forged": True}
    elif "evaluation_id" in document:
        document["evaluation_id"] = "foreign-evaluation"
    elif "context_id" in document:
        document["context_id"] = "foreign-context"
    else:
        document["map_revision"] = "foreign-version"
    rewrite(directory, path, document)
    with pytest.raises((ExportIntegrityError, DtContextValidationError)):
        check_saved_paired_runs(directory, source_dependencies=dependencies)


async def test_imported_permission_never_authorizes_source_history(tmp_path: Path) -> None:
    plan_data, attempt, dependencies, _sources, dt = await source_attempt("dt")
    assert dt is not None
    directory = tmp_path / "bundle"
    write_bundle(directory, plan_data, (attempt,), source_dependencies=dependencies)
    dt.policy.recorded = None
    with pytest.raises(DtContextValidationError):
        check_saved_paired_runs(directory, source_dependencies=dependencies)
    with pytest.raises(DtContextValidationError):
        write_bundle(tmp_path / "denied", plan_data, (attempt,), source_dependencies=dependencies)
    assert not (tmp_path / "denied").exists()


async def test_duplicate_or_foreign_association_rejects_before_publication(tmp_path: Path) -> None:
    plan_data, attempt, dependencies, _sources, _dt = await source_attempt("sop")
    assert attempt.state_history is not None
    history = dataclasses.replace(
        attempt.state_history,
        verified_sop_evaluations=attempt.state_history.verified_sop_evaluations * 2,
    )
    with pytest.raises(ExportIntegrityError, match="duplicate or outside"):
        write_bundle(tmp_path / "invalid", plan_data, (dataclasses.replace(attempt, state_history=history),),
                     source_dependencies=dependencies)
    assert not (tmp_path / "invalid").exists()


async def test_source_history_matches_exact_synthetic_inference_input(tmp_path: Path) -> None:
    plan_data, attempt, dependencies, _sources, _dt = await source_attempt("both", inference=True)
    directory = tmp_path / "bundle"
    write_bundle(directory, plan_data, (attempt,), source_dependencies=dependencies)
    restored = check_saved_paired_runs(directory, source_dependencies=dependencies).attempts[0]
    assert restored.artifacts.reasoning_input == attempt.artifacts.reasoning_input
    path = f"runs/{attempt.record.run_id}/execution.json"
    document = json.loads((directory / path).read_bytes())
    document["reasoning_input"]["messages"][1]["content"] = "{}"
    rewrite(directory, path, document)
    with pytest.raises(ExportIntegrityError, match="model input differs from the recorded state and evidence"):
        check_saved_paired_runs(directory, source_dependencies=dependencies)


@pytest.mark.parametrize("field", ["sop", "evaluations", "contexts", "dt_sources"])
async def test_missing_independent_port_does_not_fall_back_to_bundle(tmp_path: Path, field: str) -> None:
    plan_data, attempt, dependencies, _sources, _dt = await source_attempt("both")
    directory = tmp_path / "bundle"
    write_bundle(directory, plan_data, (attempt,), source_dependencies=dependencies)
    missing = dataclasses.replace(dependencies, **{field: None})
    with pytest.raises(ExportIntegrityError):
        check_saved_paired_runs(directory, source_dependencies=missing)


@pytest.mark.parametrize("fragment", ["evaluation.json", "sops/", "evidence/"])
async def test_missing_source_companion_is_rejected_even_with_updated_inventory(
    tmp_path: Path, fragment: str,
) -> None:
    plan_data, attempt, dependencies, _sources, _dt = await source_attempt("sop")
    directory = tmp_path / "bundle"
    manifest = write_bundle(directory, plan_data, (attempt,), source_dependencies=dependencies)
    path = next(e.path for e in manifest.artifact_index if "state/sources/" in e.path and fragment in e.path)
    (directory / path).unlink()
    raw = json.loads((directory / "manifest.json").read_bytes())
    raw["artifact_index"] = [e for e in raw["artifact_index"] if e["path"] != path]
    (directory / "manifest.json").write_text(json.dumps(raw))
    with pytest.raises(ExportIntegrityError):
        check_saved_paired_runs(directory, source_dependencies=dependencies)


async def test_source_history_check_rejects_replaced_stored_evidence(tmp_path: Path) -> None:
    plan_data, attempt, dependencies, sources, _dt = await source_attempt("sop")
    assert sources is not None
    directory = tmp_path / "bundle"
    write_bundle(directory, plan_data, (attempt,), source_dependencies=dependencies)
    key = next(iter(sources.records))
    document = json.loads(sources.records[key])
    document["payload"] = {"changed": True}
    sources.records[key] = json.dumps(document).encode()
    with pytest.raises(ExportIntegrityError, match="SOP source differs from accepted reports from the run"):
        check_saved_paired_runs(directory, source_dependencies=dependencies)


@pytest.mark.parametrize("kind", ["sop", "dt"])
async def test_source_use_cannot_claim_a_nonapplicable_shared_factor(tmp_path: Path, kind: str) -> None:
    plan_data, attempt, dependencies, _sources, _dt = await source_attempt(kind, declare_unused=True)
    with pytest.raises(ExportIntegrityError, match="nonapplicable factor"):
        write_bundle(tmp_path / "invalid", plan_data, (attempt,), source_dependencies=dependencies)
    assert not (tmp_path / "invalid").exists()


async def test_b1_rejects_state_history_before_reading_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from incident_platform.experiments.storage import paired_archive

    plan_data, source_rich, dependencies, _sources, _dt = await source_attempt("both")
    raw_b1 = (await attempts(plan_data))[0]
    forbidden = dataclasses.replace(raw_b1, state_history=source_rich.state_history)

    def unexpected(*args: object, **kwargs: object) -> object:
        pytest.fail("B1 must not inspect State/source history")

    monkeypatch.setattr(paired_archive, "source_history_files", unexpected)
    with pytest.raises(ExportIntegrityError, match="B1 cannot export"):
        write_bundle(tmp_path / "forbidden", plan_data, (forbidden,), source_dependencies=dependencies)
    assert not (tmp_path / "forbidden").exists()


async def test_b1_import_rejects_extra_state_artifacts_without_source_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import hashlib

    from incident_platform.experiments.storage import paired_archive

    plan_data = plan()
    raw_b1 = (await attempts(plan_data))[0]
    directory = tmp_path / "b1"
    write_bundle(directory, plan_data, (raw_b1,))
    path = f"runs/{raw_b1.record.run_id}/state/sources/000001/evaluation.json"
    (directory / path).parent.mkdir(parents=True)
    (directory / path).write_bytes(b"{}")
    manifest = json.loads((directory / "manifest.json").read_bytes())
    manifest["artifact_index"].append({"path": path, "sha256": hashlib.sha256(b"{}").hexdigest()})
    (directory / "manifest.json").write_text(json.dumps(manifest))

    def unexpected(*args: object, **kwargs: object) -> object:
        pytest.fail("B1 must not restore a State/source history")

    monkeypatch.setattr(paired_archive, "restore_source_history", unexpected)
    with pytest.raises(ExportIntegrityError, match="unregistered or missing"):
        check_saved_paired_runs(directory)


def test_prior_evaluation_is_saved_without_promoting_current_candidate() -> None:
    from incident_state_test_data import delta, initial_state, ref
    from sop_evaluation_test_setup import History, evidence, existing_input
    from test_sop_state_integration import resolution

    from incident_platform.evidence.loader import load_evidence_json
    from incident_platform.experiments.storage.source_archive import (
        restore_source_history,
        source_history_files,
    )
    from incident_platform.sop.evaluation_sources import EvidenceSourceRef
    from incident_platform.state import apply_state_delta

    root = initial_state()
    actor = {"kind": "service", "actor_id": "b2-state-builder", "role": None}
    first_record = evidence({"samples": [{}]})
    first_delta = delta(0, [{"op": "add_evidence_ref", "evidence_ref": ref("synthetic-a")}], actor=actor)
    before_open = apply_state_delta(root, first_delta)
    sources, _document, inputs = setup([first_record], state=dump_incident_state(before_open))
    opened = evaluate_sop("archive-open", inputs, saved_state=before_open, source_reader=sources)
    opened_delta = delta(1, [addition(opened.missing_item_proposals[0])], actor=actor)
    first = apply_sop_missing_information_delta(before_open, opened_delta, opened, source_reader=sources)
    answer_record = evidence({"samples": [{"flag": True}]}, suffix="b")
    sources.records[(root.run_id, "synthetic-b")] = json.dumps(answer_record).encode()
    answer_delta = delta(2, [{"op": "add_evidence_ref", "evidence_ref": ref("synthetic-b")}], actor=actor)
    before_answer = apply_state_delta(first.state, answer_delta)

    class HistoricalSources:
        resolver_id = sources.resolver_id
        source_rules = sources.source_rules
        sop_json = sources.sop_json
        evidence_json = sources.evidence_json

        def history_for(self, state: object) -> History:
            # The independent reader finds the first candidate only at its original revision,
            # before its accepted delta, nor is the current second candidate.
            return History((opened,)) if state.state_version >= 2 else History()

    history_reader = HistoricalSources()
    linked = existing_input(inputs, opened, dump_incident_state(before_answer))
    linked = linked.model_copy(update={"evidence_sources": linked.evidence_sources + (
        EvidenceSourceRef(schema_id=EvidenceKind.RECORD,
                          run_id=root.run_id, evidence_id="synthetic-b"),
    )})
    answered = evaluate_sop("archive-answer", linked, saved_state=before_answer, source_reader=history_reader)
    resolved_delta = delta(3, [resolution("missing-req-boolean", "synthetic-b")], actor=actor)
    second = apply_sop_missing_information_delta(before_answer, resolved_delta, answered, source_reader=history_reader)
    saved = SavedSopEvaluations()
    saved.values = {e.evaluation_id: sop_evaluation_json_bytes(e) for e in (opened, answered)}
    dependencies = SourceArchiveDependencies(sop=history_reader, evaluations=saved)
    history = EvidenceStateHistory(
        root, (first_delta, opened_delta, answer_delta, resolved_delta), second.state,
        bind_incident_state(second.state),
        tuple(load_evidence_json(json.dumps(r)) for r in (first_record, answer_record)),
        (), (first, second),
    )
    files = source_history_files("runs/test/", history, dependencies)
    assert any("prior-evaluations/" in p for p in files)
    restored, expected = restore_source_history(
        "runs/test/", root, history.accepted_deltas, history.stored_evidence_records,
        files, dependencies,
    )
    assert expected == files
    assert restored.final_binding == history.final_binding
    assert not restored.current_state.mandatory_missing_information
    assert history_reader.history_for(before_answer).evaluation_json(second.evaluation_ref) is None


@pytest.mark.parametrize("return_alternate", [False, True])
def test_source_helper_isolates_sop_selector_from_expected_identity(
    return_alternate: bool,
) -> None:
    sources, state, selection = setup()
    evaluation = evaluate_sop(
        "source-selector-isolation", selection, saved_state=state, source_reader=sources,
    )
    original_evaluation = sop_evaluation_json_bytes(evaluation)
    reference = evaluation.input.sop_sources[0]
    original = sources.sop_json(reference)
    assert original is not None
    document = json.loads(original)
    document["steps"][0]["applicability"] = {"op": "literal", "value": False}
    alternate = json.dumps(document).encode()
    alternate_hash = type(reference.artifact_hash).model_validate(
        dataclasses.asdict(hash_sop_definition(load_sop_definition_json(alternate))),
    )

    class MutatingSources(Sources):
        def sop_json(self, selector: SopSourceRef) -> bytes:
            assert selector is not reference
            assert selector.artifact_hash is not reference.artifact_hash
            object.__setattr__(selector, "artifact_hash", alternate_hash)
            return alternate if return_alternate else original

    callback = MutatingSources(json.loads(original), [])
    callback.records = sources.records
    dependencies = SourceArchiveDependencies(sop=callback)
    if return_alternate:
        with pytest.raises(ExportIntegrityError, match="SOP source differs"):
            _evaluation_sources("source/", evaluation, dependencies)
    else:
        files = _evaluation_sources("source/", evaluation, dependencies)
        assert files == _evaluation_sources(
            "source/", evaluation, SourceArchiveDependencies(sop=sources),
        )
        assert files["source/sops/000001.json"] == original
    assert sop_evaluation_json_bytes(evaluation) == original_evaluation
