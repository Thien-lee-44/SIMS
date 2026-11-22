"""Native observation policy fixtures: source verified, scripted, never quality evidence."""

import json
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256

import pytest
from test_common_runner import EngineeringReplies, installed
from test_output2_metrics import reviewed_inputs
from tool_execution_fixtures import configured

from incident_platform.evaluation.native_observations import (
    POLICY,
    UNAVAILABLE,
    _cells,
    _summary,
    observe_native_dev_archive,
)
from incident_platform.experiments.common_archive import write_common_export
from incident_platform.experiments.common_plan import FrozenCommonPlan
from incident_platform.experiments.common_runner import InMemoryCommonAttemptLog, run_common_attempt
from incident_platform.experiments.identities import hash_event_sequence
from incident_platform.experiments.output_config_identity import config_hash_v5, shared_hash_v5
from incident_platform.experiments.output_execution_records import ExperimentConfigV5
from incident_platform.experiments.paired_execution import _unknown_usage
from incident_platform.experiments.paired_plan import ReservedAttempt
from incident_platform.scenario.variants import EVIDENCE_VARIANTS, generate_variant


def reviews():
    return {k: v for k, v in reviewed_inputs().items() if k != "scope"}


@lru_cache(maxsize=1)
def matrix():
    catalog = reviews()["catalog"]
    configs = []
    for seed in catalog:
        for condition in EVIDENCE_VARIANTS:
            source = generate_variant(seed.base, condition).instance
            for arm in ("B1", "B2"):
                template, _ = configured(arm)
                doc = template.model_dump(mode="json")
                doc["config_id"] = f"{arm}-{source.scenario_instance_id}"
                doc["scenario"].update(
                    scenario_id=source.scenario_id,
                    scenario_version=source.scenario_version,
                    scenario_instance_id=source.scenario_instance_id,
                    evidence_variant=condition,
                    event_sequence_identity=hash_event_sequence(source).model_dump(mode="json"),
                )
                for limits in (
                    doc["common_factors"]["inference"]["limits"],
                    doc["common_factors"]["resources"]["inference_limits"],
                ):
                    limits["max_input_chars"] = 100_000
                doc["common_factors"]["inference"]["retry"].update(
                    max_attempts=3, retry_on=["invalid_output", "timeout"]
                )
                config = ExperimentConfigV5.model_validate(doc)
                doc["config_hash"] = config_hash_v5(config).model_dump(mode="json")
                doc["shared_factors_fingerprint"] = shared_hash_v5(config).model_dump(mode="json")
                configs.append(ExperimentConfigV5.model_validate(doc))
    return FrozenCommonPlan(policy_version="common-output3-matrix-r1", configs=tuple(configs))


class CitedCandidate(EngineeringReplies):
    async def generate(self, request):
        response = await super().generate(request)
        if len(self.received) > 1:
            doc = json.loads(response.completion_text)
            doc["assessment"]["claims"][0]["evidence_ids"] = ["ev-sd-201-alarm"]
            response = response.model_copy(update={"completion_text": json.dumps(doc)})
        return response


class RejectedCandidate(EngineeringReplies):
    async def generate(self, request):
        response = await super().generate(request)
        if len(self.received) > 1:
            doc = json.loads(response.completion_text)
            doc[
                "raw_source_findings"
            ] = []  # Typed native candidate, rejected by actual source scope.
            response = response.model_copy(update={"completion_text": json.dumps(doc)})
        return response


async def archive(tmp_path, mode="uncertain", *, retry=False, pending=False):
    plan = matrix()
    config = next(
        c
        for c in plan.configs
        if c.configuration == "B1"
        and c.scenario.scenario_id == "fire-smoke-room-01"
        and c.scenario.evidence_variant == "clean"
    )
    adapter = (
        RejectedCandidate()
        if mode == "rejected"
        else (
            CitedCandidate()
            if mode == "supported"
            else EngineeringReplies(invalid=mode == "invalid")
        )
    )
    env, assessor = installed(adapter)
    assessor.status = "supported" if mode == "supported" else "uncertain"
    log = InMemoryCommonAttemptLog()
    attempts = []
    if mode != "empty":
        attempts.append(await run_common_attempt(config, env, log))
    if retry:
        replacement = EngineeringReplies()
        env = replace(env, adapter_factory=lambda: replacement)
        attempts.append(
            await run_common_attempt(config, env, log, retry_of_run_id=attempts[-1].record.run_id)
        )
    reservation = None
    if pending:
        reservation = ReservedAttempt(
            run_id="pending-native",
            trace_id="pending-native-trace",
            config_id=config.config_id,
            retry_of_run_id=attempts[-1].record.run_id if attempts else None,
            usage=_unknown_usage(),
        )
    directory = tmp_path / "archive"
    checked = await write_common_export(
        directory,
        plan=plan,
        attempts=tuple(attempts),
        environment=env,
        export_id="native-fixture",
        created_at=env.clock().isoformat(),
        in_flight=reservation,
    )
    return directory, plan, env, assessor, checked


async def observed(tmp_path, mode="uncertain", **options):
    directory, plan, env, assessor, checked = await archive(tmp_path, mode, **options)
    before = assessor.calls

    def forbidden():
        raise AssertionError("observation consumer cannot dispatch a provider")

    report = await observe_native_dev_archive(
        directory,
        expected_plan=plan,
        environment=replace(env, adapter_factory=forbidden),
        **reviews(),
    )
    assert assessor.calls - before == report.offline_assessments
    assert {p: (directory / p).read_bytes() for p in checked.content} == checked.content
    return report, checked


async def test_full_manifest_missing_and_empty_stage_denominators(tmp_path):
    report, _ = await observed(tmp_path, "empty")
    assert report.policy_version == POLICY and report.model_quality_claim == "not_established"
    assert len(report.cells) == 24 and not report.attempts
    summary = report.summaries[0]
    missing = next(r for r in summary.cell_rates if r.name == "missing_planned_cell_ratio")
    assert (missing.numerator, missing.denominator, missing.value) == (24, 24, 1.0)
    assert all(
        r.value is None
        for r in summary.stage_rates
        if r.eligible_population != "all_frozen_planned_cells"
    )
    assert all(p.factor_status == "unavailable" for p in report.pair_eligibility)
    assert len(report.review_references) == 2 and len(report.gold_references) == 12
    assert (
        dict(report.unavailable_metrics)["decision_correctness"]
        == "no_approved_task_alignment_for_gold2_and_native_output3"
    )


@pytest.mark.parametrize("mode", ["supported", "uncertain", "rejected", "invalid"])
async def test_native_candidate_and_accepted_content_are_separate(tmp_path, mode, monkeypatch):
    import incident_platform.output.full_io as full
    import incident_platform.output.loader as old

    def no_cast(*args, **kwargs):
        raise AssertionError("no output1/output2 parsing or conversion")

    monkeypatch.setattr(full, "load_full_output_json", no_cast)
    monkeypatch.setattr(old, "load_structured_output_json", no_cast)
    report, checked = await observed(tmp_path, mode)
    row = report.attempts[0]
    assert row.original_record == checked.content[checked.manifest.runs[0]]
    assert row.authored_gold_review_status == "draft"
    assert row.candidate_overlap.unavailable_reason == (
        "no_structurally_decodable_native_candidate" if mode == "invalid" else None
    )
    if mode not in {"invalid", "supported"}:
        assert row.candidate_overlap.precision == row.candidate_overlap.recall == 0
    if mode == "supported":
        assert row.candidate_overlap.evidence_ids == ("ev-sd-201-alarm",)
        assert row.candidate_overlap.precision == 1
    if mode == "supported":
        assert row.accepted_content_overlap == row.candidate_overlap
    else:
        assert row.accepted_content_overlap.precision is None
        assert row.accepted_content_overlap.unavailable_reason == "no_accepted_output_content"
    if mode == "rejected":
        assert row.execution_status == "failed" and row.acceptance_outcome == "rejected"
        assert row.native_adaptation_succeeded is True and row.semantic_all_supported is None
    if mode == "invalid":
        assert row.native_adaptation_succeeded is False and row.accepted_output_retained is None
    summary = report.summaries[0]
    assert summary.planned_cells == 24 and summary.retained_attempts == 1
    expected_status = "failed" if mode in {"invalid", "rejected"} else "completed"
    rate = next(r for r in summary.cell_rates if r.name == expected_status + "_planned_cell_ratio")
    assert (rate.numerator, rate.denominator, rate.value) == (1, 24, 1 / 24)
    assert sum(r.numerator for r in summary.cell_rates) == 24


async def test_retry_tip_and_all_attempt_usage_remain_distinct(tmp_path):
    report, checked = await observed(tmp_path, "invalid", retry=True)
    assert len(report.attempts) == 2
    cell = next(c for c in report.cells if c.attempt_run_ids)
    assert cell.status == "completed" and cell.final_run_id == report.attempts[1].run_id
    assert cell.attempt_run_ids == tuple(r.run_id for r in report.attempts)
    assert dict(report.summaries[0].attempt_status_counts) == {"completed": 1, "failed": 1}
    assert report.all_recorded_attempt_usage.llm_calls.value == sum(
        a.record.usage.llm_calls.value for a in checked.attempts
    )


async def test_pending_retry_supersedes_failed_parent_but_retains_it(tmp_path):
    report, _ = await observed(tmp_path, "invalid", pending=True)
    cell = next(c for c in report.cells if c.in_flight_run_id)
    assert cell.status == "pending" and cell.final_run_id is None
    assert cell.attempt_run_ids == (report.attempts[0].run_id,)
    rates = {r.name: r for r in report.summaries[0].cell_rates}
    assert rates["pending_planned_cell_ratio"].numerator == 1
    assert rates["failed_planned_cell_ratio"].numerator == 0
    assert dict(report.summaries[0].attempt_status_counts) == {"failed": 1}
    assert report.manifest_usage_including_reservation.llm_calls.value is None


@pytest.mark.parametrize("fault", ["missing", "rehashed"])
async def test_trace_corruption_rejects_archive_not_a_zero_ratio(tmp_path, fault):
    from incident_platform.experiments.export import ExportIntegrityError
    from incident_platform.tracing.errors import TraceValidationError

    directory, plan, env, _, checked = await archive(tmp_path)
    path = checked.attempts[0].record.artifact_refs.trace
    if fault == "missing":
        (directory / path).unlink()
    else:
        doc = json.loads((directory / path).read_bytes())
        doc["run_id"] = "foreign-run"
        raw = json.dumps(doc).encode()
        (directory / path).write_bytes(raw)
        manifest = json.loads((directory / "manifest.json").read_bytes())
        for entry in manifest["artifact_index"]:
            if entry["path"] == path:
                entry["sha256"] = sha256(raw).hexdigest()
        (directory / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises((ValueError, ExportIntegrityError, TraceValidationError)):
        await observe_native_dev_archive(
            directory, expected_plan=plan, environment=env, **reviews()
        )


async def test_pure_status_projection_counts_timeout_and_cancellation_without_cause_loss(tmp_path):
    report, _ = await observed(tmp_path)
    original = report.attempts[0]
    # Hand-checkable projection records only, not asserted source-authorized attempts.
    timeout = replace(
        original, run_id="timeout", execution_status="timeout", failure_class="timeout"
    )
    cancelled = replace(
        original,
        run_id="cancelled",
        config_id="other",
        execution_status="cancelled",
        failure_class="cancelled",
    )
    cells = _cells(
        ((original.config_id, "B1"), ("other", "B1"), ("missing", "B1")), (timeout, cancelled), None
    )
    summary = _summary("all", cells, (timeout, cancelled))
    rates = {r.name: r for r in summary.cell_rates}
    assert (
        rates["timeout_planned_cell_ratio"].value
        == rates["cancelled_planned_cell_ratio"].value
        == 1 / 3
    )
    assert dict(summary.failure_class_counts) == {"cancelled": 1, "timeout": 1}


@pytest.mark.parametrize("fault", ["gold", "scenario", "review_quorum", "incomplete_plan"])
async def test_independent_review_and_complete_plan_required_before_source_work(tmp_path, fault):
    from incident_platform.evaluation.development_review import ReviewInputError
    from incident_platform.evaluation.full_output_analysis import ReviewSelection

    args = reviews()
    plan = matrix()
    if fault in {"gold", "scenario"}:
        sources = args["gold_sources" if fault == "gold" else "scenario_sources"]
        key = next(iter(sources))
        sources[key] = (
            sources[key] + b" "
        )  # Semantic equality cannot replace original byte identity.
    elif fault == "review_quorum":
        args["selection"] = ReviewSelection.model_validate(
            {**args["selection"].model_dump(), "review_ids": ("absent-review",)}
        )
    else:
        plan = plan.model_copy(update={"configs": plan.configs[:-1]})
    env, _ = installed(EngineeringReplies())
    with pytest.raises((ReviewInputError, ValueError)):
        await observe_native_dev_archive(
            tmp_path / "not-opened", expected_plan=plan, environment=env, **args
        )


async def test_all_step_local_sop1_task_is_not_gold2_decision_accuracy():
    # Same all-step selection as local_common_profile.installed_sources; no oracle claim.
    import json
    from copy import deepcopy
    from datetime import datetime
    from pathlib import Path

    from raw_source_fixtures import Environment
    from test_common_output3 import Recorder, raw_setup

    from incident_platform.evidence.loader import dump_evidence
    from incident_platform.ingestion.service import (
        EvidenceIngestionService,
        InMemoryEvidenceCanonicalStore,
    )
    from incident_platform.output.common_acceptance import assess_common_output
    from incident_platform.output.model import DECISION_TERMINAL_STATUS
    from incident_platform.scenario.catalog import load_seed_catalog
    from incident_platform.scenario.runner import RunRequest, run_scenario
    from incident_platform.scenario.scheduler import ReplayConfig
    from incident_platform.scenario.variants import EVIDENCE_VARIANTS

    root = Path(__file__).resolve().parents[3]
    catalog = load_seed_catalog(root / "scenarios")
    incompatible = expressible = 0
    for base, family in [
        ("fire-smoke-room-01", "fire-smoke"),
        ("equipment-ahu-fan-fault-01", "equipment-utility"),
    ]:
        raw = (root / f"sops/synthetic-dev/{family}/r1.json").read_bytes()
        sop = json.loads(raw)
        for variant in EVIDENCE_VARIANTS:
            store = InMemoryEvidenceCanonicalStore()
            replay = await run_scenario(
                catalog,
                RunRequest(base, "r2", variant),
                EvidenceIngestionService(store),
                ReplayConfig(datetime.fromisoformat("2026-10-25T00:00:00+00:00"), "unpaced"),
                new_run_id=lambda: "raw-run",
            )
            assert replay.execution_status == "completed"
            env = Environment(records=[dump_evidence(x.record) for x in store.accepted], sop=sop)
            env.sources.sop = raw
            env.selection = env.selection.model_copy(
                update={"step_ids": tuple(s["step_id"] for s in sop["steps"])}
            )
            env, doc, ctx, binding, _assessor = raw_setup(env)
            ev = env.service.verify_retained(ctx.sop_evaluations[0])
            doc["assessment"]["summary"] = (
                "Synthetic compatibility fixture, not a semantic judgment."
            )
            doc["assessment"]["claims"][0]["statement"] = (
                "The retained observations require review."
            )
            doc["assessment"]["claims"][0]["sop_refs"] = []
            doc["assessment"]["claims"][0]["digital_twin_refs"] = []
            doc["raw_source_findings"] = [
                {
                    "evaluation": ctx.sop_evaluations[0].model_dump(mode="json"),
                    "step_id": step.step_id,
                    "finding": finding.model_dump(mode="json"),
                }
                for step in ev.steps
                for finding in step.requirements
                if finding.requirement_id in step.mandatory_unknown
                or finding.status == "conflicted"
            ]
            gold = json.loads(
                (root / f"evaluation/dev_gold/{base}/r2/{variant}.dev-gold-r2.json").read_bytes()
            )
            outcomes = {}
            for decision in ("recommend_action", "request_information", "human_handoff"):
                candidate = deepcopy(doc)
                candidate["recommended_decision"] = decision
                candidate["terminal"]["status"] = DECISION_TERMINAL_STATUS[decision]
                candidate["terminal"]["operator_decision_requested"] = (
                    "Review incident evidence." if decision == "human_handoff" else None
                )
                if decision != "recommend_action":
                    candidate["proposed_actions"] = []
                result = await assess_common_output(
                    candidate, ctx, binding=binding, recorder=Recorder()
                )
                outcomes[decision] = {
                    "outcome": result.outcome,
                    "output": result.output is not None,
                    "violations": [v.code for v in result.violations],
                }
            assert sum(s.applicability == "unknown" for s in ev.steps) == 8
            assert len(doc["raw_source_findings"]) == 8
            assert outcomes["recommend_action"]["output"] is False
            assert "FINAL_WITH_UNRESOLVED" in outcomes["recommend_action"]["violations"]
            assert outcomes["request_information"]["output"] is True
            assert outcomes["human_handoff"]["output"] is True
            if gold["expected_decision"] == "recommend_action":
                incompatible += 1
            else:
                expressible += 1
    assert (incompatible, expressible) == (10, 2)
    assert dict(UNAVAILABLE)["task_compatibility"].startswith(
        "all_step_local_sop1_profile_mismatch"
    )


async def test_citation_equivalence_and_expanded_finding_metadata_are_distinct(tmp_path):
    from incident_platform.evaluation.gold import load_development_gold_v2_json
    from incident_platform.evaluation.native_observations import _overlap

    _, checked = await observed(tmp_path, "supported")
    output = checked.attempts[0].execution.payload_adaptation.output
    gold = load_development_gold_v2_json(
        reviews()["gold_sources"][("fire-smoke-room-01.duplicate", "r2")]
    )
    claim = output.assessment.claims[0]
    original = claim.evidence_refs[0]
    # Pure arithmetic input only: two selected IDs represent one reviewed evidence group.
    refs = (original, original.model_copy(update={"evidence_id": "ev-sd-201-alarm-copy-01"}))
    candidate = output.model_copy(
        update={
            "assessment": output.assessment.model_copy(
                update={"claims": (claim.model_copy(update={"evidence_refs": refs}),)}
            )
        }
    )
    diagnostic = _overlap(candidate, gold)
    assert diagnostic.precision == 1 and diagnostic.recall == 1 / 4
    assert len(diagnostic.evidence_ids) == 2
    no_selected_refs = candidate.model_copy(
        update={
            "assessment": candidate.assessment.model_copy(
                update={"claims": (claim.model_copy(update={"evidence_refs": ()}),)}
            )
        }
    )
    # Retain all application-expanded source findings, but they confer no selected citation credit.
    assert no_selected_refs.raw_source_findings == candidate.raw_source_findings
    assert _overlap(no_selected_refs, gold).evidence_ids == ()
    assert _overlap(no_selected_refs, gold).recall == 0


@pytest.mark.parametrize("mutation", ["run", "basis", "failed_accepted"])
async def test_private_projection_never_promotes_unbound_or_failed_content(tmp_path, mutation):
    from incident_platform.evaluation.gold import load_development_gold_v2_json
    from incident_platform.evaluation.native_observations import _row

    _, checked = await observed(tmp_path, "supported")
    attempt = checked.attempts[0]
    original = attempt.record
    # Projection-only adversarial fixtures; the public archive verifier must reject tampering.
    if mutation == "failed_accepted":
        record = original.model_copy(update={"execution_status": "failed"})
    elif mutation == "run":
        record = original.model_copy(update={"run_id": "foreign-run"})
    else:
        record = original.model_copy(update={"final_basis": None})
    altered = replace(attempt, record=record)
    gold = load_development_gold_v2_json(
        reviews()["gold_sources"][(original.scenario_instance_id, original.scenario_version)]
    )
    row = _row(altered, gold, "fixture", b"original", "trace", b"trace")
    if mutation == "failed_accepted":
        assert row.accepted_content_overlap.unavailable_reason == "attempt_not_completed"
    else:
        assert (
            row.candidate_overlap.unavailable_reason
            == "candidate_not_bound_to_exact_attempt_and_final_basis"
        )


@pytest.mark.parametrize("fault", ["not_bytes", "wrong_release"])
async def test_original_bytes_and_exact_release_are_required(tmp_path, fault):
    from pathlib import Path

    from incident_platform.scenario.catalog import load_seed_catalog

    args = reviews()
    if fault == "not_bytes":
        key = next(iter(args["gold_sources"]))
        args["gold_sources"][key] = args["gold_sources"][key].decode()
    else:
        args["catalog"] = load_seed_catalog(Path(__file__).resolve().parents[3] / "scenarios")
    env, _ = installed(EngineeringReplies())
    with pytest.raises((TypeError, ValueError)):
        await observe_native_dev_archive(
            tmp_path / "not-opened", expected_plan=matrix(), environment=env, **args
        )
