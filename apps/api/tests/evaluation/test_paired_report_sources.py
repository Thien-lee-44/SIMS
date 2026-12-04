"""Real source-archive reads; scripted observations are not model-quality evidence."""

import json
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256

import pytest
from test_batch_archive_validation import selected
from test_raw_evidence_runs import CATALOG
from test_raw_evidence_workflow import ProcedureSampleReplies, installed
from tool_call_test_setup import configured

from incident_platform.contracts.baselines import B1, B2
from incident_platform.evaluation.paired_report_inputs import paired_efficiency_from_common_archive
from incident_platform.evaluation.paired_run_stats import (
    MEASURED_ATTEMPT_FAILED,
    analyze_paired_runs,
)
from incident_platform.experiments.inputs.input_hashes import hash_event_sequence
from incident_platform.experiments.inputs.tool_run_hashes import (
    hash_tool_comparison_settings,
    hash_tool_run_config,
)
from incident_platform.experiments.inputs.tool_run_plan import SourceToolRunPlan
from incident_platform.experiments.runs.run_tool_cases import (
    InMemoryCommonAttemptLog,
    run_common_attempt,
)
from incident_platform.experiments.storage.output_run_records import SourceToolRunSettings
from incident_platform.experiments.storage.run_records import (
    FACTOR_NOT_USED,
    RUN_TIMED_OUT,
    SEED_SUPPORTED,
    SEED_UNKNOWN,
    SEED_UNSUPPORTED,
)
from incident_platform.experiments.storage.tool_run_archive import write_common_export
from incident_platform.scenario.case_sets import REPORTS_WITH_COPIES, SMOKE_IN_ROOM
from incident_platform.scenario.model import BASE_REPORTS
from incident_platform.scenario.variants import EVIDENCE_VARIANTS, generate_variant


@lru_cache(maxsize=1)
def matrix():
    # Use the saved sources for all eight base cases.
    seeds = [s for s in CATALOG.seeds if s.base.scenario_input_id == REPORTS_WITH_COPIES]
    assert len(seeds) == 8
    configs = []
    for seed in seeds:
        for condition in EVIDENCE_VARIANTS:
            source = generate_variant(seed.base, condition).instance
            for arm in (B1, B2):
                template, _ = configured(arm)
                doc = template.model_dump(mode="json")
                doc["config_id"] = f"{arm}-{source.scenario_instance_id}"
                doc["scenario"].update(
                    scenario_id=source.scenario_id,
                    scenario_input_id=source.scenario_input_id,
                    scenario_instance_id=source.scenario_instance_id,
                    evidence_variant=condition,
                    event_sequence_identity=hash_event_sequence(source).model_dump(mode="json"),
                )
                for limits in (
                    doc["common_factors"]["inference"]["limits"],
                    doc["common_factors"]["resources"]["inference_limits"],
                ):
                    limits["max_input_chars"] = 100_000
                config = SourceToolRunSettings.model_validate(doc)
                doc["config_hash"] = hash_tool_run_config(config).model_dump(mode="json")
                doc["comparison_inputs_hash"] = hash_tool_comparison_settings(config).model_dump(mode="json")
                configs.append(SourceToolRunSettings.model_validate(doc))
    return SourceToolRunPlan(policy_version="source-tool-run-plan", configs=tuple(configs))


async def bundle(tmp_path, *, executed=False):
    plan = matrix()
    adapter = ProcedureSampleReplies()
    env, assessor = installed(adapter)
    attempt = ()
    if executed:
        config = next(
            c
            for c in plan.configs
            if c.configuration == B1
            and c.scenario.scenario_id == SMOKE_IN_ROOM
            and c.scenario.evidence_variant == BASE_REPORTS
        )
        attempt = (await run_common_attempt(config, env, InMemoryCommonAttemptLog()),)
    directory = tmp_path / "archive"
    checked = await write_common_export(
        directory,
        plan=plan,
        attempts=attempt,
        environment=env,
        export_id="source-test",
        created_at=env.clock().isoformat(),
    )
    return plan, env, adapter, assessor, directory, checked


async def test_all_planned_missing_pairs_remain_unavailable_without_any_dispatch(tmp_path):
    plan, env, adapter, assessor, directory, original = await bundle(tmp_path)

    def forbidden():
        raise AssertionError("analysis cannot create a provider")

    env = replace(env, adapter_factory=forbidden)
    result = await paired_efficiency_from_common_archive(
        directory, expected_plan=plan, environment=env, metric="actual_llm_calls"
    )
    assert result.measurement_source == "provided_measurements"
    assert len(result.bases) == 8 and len(result.cells) == 48
    assert all(not c.left.attempts and not c.right.attempts for c in result.cells)
    analysis = analyze_paired_runs(result)
    assert analysis.expected_pairs == 48 and analysis.available_pairs == 0
    assert analysis.mean_effect is analysis.bootstrap is None
    assert analysis.source_authority == "not_established"
    assert not adapter.received and assessor.calls == 0
    assert {p: (directory / p).read_bytes() for p in original.content} == original.content


@pytest.mark.parametrize(
    "metric",
    [
        "actual_llm_calls",
        "actual_input_tokens",
        "actual_output_tokens",
        "cumulative_attempt_duration_ms",
    ],
)
async def test_scoring_rechecks_saved_observations_without_calling_the_model(
    tmp_path, metric
):
    plan, env, adapter, assessor, directory, checked = await bundle(tmp_path, executed=True)
    original = checked.attempts[0].record
    before_calls, before_assessment = len(adapter.received), assessor.calls

    def forbidden():
        raise AssertionError("constructor must never dispatch a provider")

    env = replace(env, adapter_factory=forbidden)
    result = await paired_efficiency_from_common_archive(
        directory, expected_plan=plan, environment=env, metric=metric
    )
    actual = [a for cell in result.cells for a in cell.left.attempts]
    assert len(actual) == 1 and actual[0].run_id == original.run_id
    if metric == "cumulative_attempt_duration_ms":
        expected = original.duration_ms
    else:
        expected = getattr(
            original.usage,
            {
                "actual_llm_calls": "llm_calls",
                "actual_input_tokens": "input_tokens",
                "actual_output_tokens": "output_tokens",
            }[metric],
        ).value
    assert actual[0].measurement.value == (None if expected is None else float(expected))
    assert len(adapter.received) == before_calls
    assert (
        assessor.calls > before_assessment
    )  # Count the checks run during this test.
    assert analyze_paired_runs(result).primary_status == "unavailable"
    assert {p: (directory / p).read_bytes() for p in checked.content} == checked.content


@pytest.mark.parametrize("fault", ["two_bases", "missing_condition", "metric", "model_assessor"])
async def test_preflight_rejects_before_archive_or_installed_callbacks(fault, tmp_path):
    plan = matrix()
    metric = "actual_llm_calls"
    if fault == "two_bases":
        _, plan = selected()
    elif fault == "missing_condition":
        plan = plan.model_copy(update={"configs": plan.configs[:-1]})
    elif fault == "metric":
        metric = "quality_accuracy"
    else:
        doc = plan.model_dump(mode="json")
        for config in doc["configs"]:
            config["common_factors"]["acceptance"]["assessor"]["kind"] = "verification_role"
        from incident_platform.output.reference_output_context import (
            CommonAcceptancePolicy,
            common_policy_hash,
        )

        for config in doc["configs"]:
            common = config["common_factors"]
            common["validator"]["version"] = common_policy_hash(
                CommonAcceptancePolicy.model_validate(common["acceptance"])
            )
        changed = SourceToolRunPlan.model_validate(doc)
        with pytest.raises(ValueError, match="model-backed common assessor"):
            await paired_efficiency_from_common_archive(
                tmp_path / "absent", expected_plan=changed, environment=None, metric=metric
            )
        return
    with pytest.raises(ValueError):
        await paired_efficiency_from_common_archive(
            tmp_path / "absent", expected_plan=plan, environment=None, metric=metric
        )


@pytest.mark.parametrize("fault", ["source", "run", "unknown_file"])
async def test_rehashed_archive_tampering_cannot_supply_arithmetic_authority(tmp_path, fault):
    plan, env, _, _, directory, _ = await bundle(tmp_path, executed=True)
    manifest = json.loads((directory / "manifest.json").read_bytes())
    if fault == "unknown_file":
        (directory / "unindexed.json").write_text("{}")
    else:
        path = (
            next(p["path"] for p in manifest["artifact_index"] if p["path"].startswith("sources/"))
            if fault == "source"
            else manifest["runs"][0]
        )
        doc = json.loads((directory / path).read_bytes())
        if fault == "source":
            doc["scenario_instance_id"] = "substituted"
        else:
            doc["usage"]["llm_calls"]["value"] += 1
        raw = json.dumps(doc).encode()
        (directory / path).write_bytes(raw)
        for entry in manifest["artifact_index"]:
            if entry["path"] == path:
                entry["sha256"] = sha256(raw).hexdigest()
        (directory / "manifest.json").write_text(json.dumps(manifest))
    from incident_platform.experiments.storage.batch_export import ExportIntegrityError

    with pytest.raises((ExportIntegrityError, ValueError)):
        await paired_efficiency_from_common_archive(
            directory, expected_plan=plan, environment=env, metric="actual_llm_calls"
        )


@pytest.mark.parametrize("missing", [False, True])
async def test_timeout_mapping_keeps_cause_and_retry_chain_efficiency(missing):
    from test_paired_efficiency_report import make_paired_score_data as sample_scores

    from incident_platform.evaluation.paired_report_inputs import _arm
    from incident_platform.experiments.storage.output_run_records import SourceToolRunRecord
    from incident_platform.experiments.storage.replay_roles import typed_bytes
    from incident_platform.inference.model import Measurement

    config, _ = selected()
    env, _ = installed(ProcedureSampleReplies())
    original = (await run_common_attempt(config, env, InMemoryCommonAttemptLog())).record
    doc = original.model_dump(mode="json")
    doc.update(
        execution_status="timeout",
        final_outcome=None,
        failure_class="timeout",
        failure_details={"code": "timeout"},
    )
    doc["usage"]["llm_calls"] = (
        Measurement.unavailable("lost_usage") if missing else Measurement.reported(2)
    ).model_dump(mode="json")
    timed_out = SourceToolRunRecord.model_validate(doc)
    # Run the script again to get a basis for a different run.
    second = (await run_common_attempt(config, env, InMemoryCommonAttemptLog())).record
    doc = second.model_dump(mode="json")
    doc.update(retry_of_run_id=timed_out.run_id)
    doc["usage"]["llm_calls"] = Measurement.reported(3).model_dump(mode="json")
    retry = SourceToolRunRecord.model_validate(doc)
    before = typed_bytes(timed_out), typed_bytes(retry)
    arm = _arm((timed_out, retry), None, "actual_llm_calls")
    assert arm.attempts[0].status == MEASURED_ATTEMPT_FAILED and arm.attempts[0].failure_class == "timeout"
    assert arm.attempts[0].run_id == timed_out.run_id
    assert arm.attempts[1].retry_of_run_id == timed_out.run_id
    data = sample_scores()
    first = data.cells[0].model_copy(update={"left": arm})
    data = data.model_copy(update={"cells": (first, *data.cells[1:])})
    result = analyze_paired_runs(data)
    pair = result.pairs[0]
    assert pair.left_contributing_attempts == 2
    assert pair.left_missing_measurements == int(missing)
    assert pair.left_value.value == (None if missing else 5.0)
    if missing:
        assert result.primary_status == "unavailable" and result.mean_effect is None
    assert (typed_bytes(timed_out), typed_bytes(retry)) == before
    assert timed_out.execution_status == RUN_TIMED_OUT


async def test_report_shows_unfinished_original_run_and_missing_measurements(tmp_path):
    from incident_platform.experiments.inputs.paired_plan import ReservedAttempt
    from incident_platform.experiments.runs.paired_execution import _unknown_usage

    plan = matrix()
    env, _ = installed(ProcedureSampleReplies())
    config = plan.configs[0]
    reservation = ReservedAttempt(
        run_id="unfinished-run",
        trace_id="unfinished-trace",
        config_id=config.config_id,
        retry_of_run_id=None,
        usage=_unknown_usage(),
    )
    directory = tmp_path / "reserved"
    await write_common_export(
        directory,
        plan=plan,
        attempts=(),
        environment=env,
        export_id="reserved",
        created_at=env.clock().isoformat(),
        in_flight=reservation,
    )
    result = await paired_efficiency_from_common_archive(
        directory, expected_plan=plan, environment=env, metric="actual_input_tokens"
    )
    reserved = [c.left for c in result.cells if c.left.in_flight is not None]
    assert len(reserved) == 1 and reserved[0].in_flight.run_id == reservation.run_id
    report = analyze_paired_runs(result)
    assert "left_in_flight" in report.unavailable_reasons
    assert report.mean_effect is report.bootstrap is None


async def test_archive_check_cannot_use_a_saved_report_in_place_of_the_judge(tmp_path):
    from incident_platform.experiments.storage.batch_export import ExportIntegrityError

    plan, env, adapter, assessor, directory, original = await bundle(tmp_path, executed=True)
    assessor.status = "unsupported"
    calls = len(adapter.received)
    with pytest.raises(ExportIntegrityError, match="new check does not match the saved result"):
        await paired_efficiency_from_common_archive(
            directory, expected_plan=plan, environment=env, metric="actual_llm_calls"
        )
    assert len(adapter.received) == calls
    assert {p: (directory / p).read_bytes() for p in original.content} == original.content


@pytest.mark.parametrize(
    "case,status",
    [
        ("equal", "declared_aligned"),
        ("unknown_seed", "unverified"),
        ("seed_difference", "not_comparable"),
        ("source_difference", "not_comparable"),
        ("unresolved", "unverified"),
    ],
)
async def test_effective_factor_and_observed_seed_comparability(case, status):
    from incident_platform.evaluation.paired_report_inputs import _factor_status
    from incident_platform.experiments.storage.run_records import FactorReference

    left, _ = selected()
    right = left.model_copy(update={"configuration": B2})
    env, _ = installed(ProcedureSampleReplies())
    record = (await run_common_attempt(left, env, InMemoryCommonAttemptLog())).record
    # Pure factor arithmetic: explicit known seed and named efficiency-only factor.
    record = record.model_copy(update={"seed": None, "seed_support": SEED_UNSUPPORTED})
    common = left.common_factors.model_copy(
        update={
            "evaluation": FactorReference(
                status=FACTOR_NOT_USED, identity=None, version=None, reason="usage test data"
            )
        }
    )
    left, right = (c.model_copy(update={"common_factors": common}) for c in (left, right))
    lrecords, rrecords = (record,), (record,)
    if case == "unknown_seed":
        rrecords = (record.model_copy(update={"seed": None, "seed_support": SEED_UNKNOWN}),)
    elif case == "seed_difference":
        lrecords = (record.model_copy(update={"seed": 1, "seed_support": SEED_SUPPORTED}),)
        rrecords = (record.model_copy(update={"seed": 2, "seed_support": SEED_SUPPORTED}),)
    elif case == "source_difference":
        right = right.model_copy(
            update={"scenario": right.scenario.model_copy(update={"scenario_input_id": "different_reports"})}
        )
    elif case == "unresolved":
        common = left.common_factors.model_copy(
            update={
                "evaluation": FactorReference(
                    status="unresolved", identity=None, version=None, reason="not installed"
                )
            }
        )
        left, right = (c.model_copy(update={"common_factors": common}) for c in (left, right))
    actual, reason = _factor_status(left, right, lrecords, rrecords)
    assert actual == status and reason


async def test_original_measurement_overflow_is_rejected_not_rounded():
    from incident_platform.evaluation.paired_report_inputs import _measurement
    from incident_platform.inference.model import Measurement

    config, _ = selected()
    env, _ = installed(ProcedureSampleReplies())
    record = (await run_common_attempt(config, env, InMemoryCommonAttemptLog())).record
    record = record.model_copy(
        update={
            "usage": record.usage.model_copy(
                update={"input_tokens": Measurement.reported(10**12 + 1)}
            )
        }
    )
    with pytest.raises(ValueError, match="exceeds the limit for paired runs"):
        _measurement(record, "actual_input_tokens")


async def test_evaluation_cases_cannot_enter_a_review_comparison(tmp_path):
    from pathlib import Path

    from incident_platform.scenario.catalog import load_seed_catalog

    # Authored source copies go through the actual catalog reader; no fabricated
    # ValidatedCatalog or verifier result supplies the source split.
    root = tmp_path / "catalog"
    for seed in CATALOG.seeds:
        if seed.base.scenario_input_id != REPORTS_WITH_COPIES:
            continue
        path = root / seed.file_path
        path.parent.mkdir(parents=True, exist_ok=True)
        doc = seed.base.model_dump(mode="json", exclude_unset=True)
        doc["split"] = "evaluation"
        path.write_text(json.dumps(doc))
    env, _ = installed(ProcedureSampleReplies())
    env = replace(env, catalog=load_seed_catalog(Path(root)))
    with pytest.raises(ValueError, match="need the checked test case sources"):
        await paired_efficiency_from_common_archive(
            tmp_path / "absent", expected_plan=matrix(), environment=env, metric="actual_llm_calls"
        )


@pytest.mark.parametrize("fault", ["retry_policy", "source_revision", "repetition"])
def test_matrix_preflight_keeps_exact_global_arithmetic_contract(fault):
    from incident_platform.evaluation.paired_report_inputs import _plan

    doc = matrix().model_dump(mode="json")
    first = doc["configs"][0]["scenario"]["scenario_instance_id"]
    for config in doc["configs"]:
        if config["scenario"]["scenario_instance_id"] != first:
            continue
        if fault == "retry_policy":
            config["common_factors"]["inference"]["retry"]["policy_version"] = "different-retry"
        elif fault == "source_revision":
            config["scenario"]["scenario_input_id"] = "different_reports"
        else:
            config["repetition_index"] = 21
    plan = SourceToolRunPlan.model_validate(doc)
    with pytest.raises(
        ValueError,
        match={
            "retry_policy": "must use the same retry policy",
            "source_revision": "one exact source revision",
            "repetition": "eight base cases and 1 to 20 repeats",
        }[fault],
    ):
        _plan(plan)


@pytest.mark.parametrize("contradiction", ["seed", "support", "none"])
@pytest.mark.parametrize("unknown_first", [False, True])
async def test_unknown_retry_cannot_mask_known_observed_contradictions(
    contradiction, unknown_first
):
    from incident_platform.evaluation.paired_report_inputs import _factor_status
    from incident_platform.experiments.storage.output_run_records import SourceToolRunRecord
    from incident_platform.experiments.storage.replay_roles import typed_bytes

    config, _ = selected()
    env, _ = installed(ProcedureSampleReplies())
    original = (await run_common_attempt(config, env, InMemoryCommonAttemptLog())).record

    def observed(seed, support):
        doc = original.model_dump(mode="json")
        doc.update(seed=seed, seed_support=support)
        return SourceToolRunRecord.model_validate(doc)

    known = observed(1, "supported")
    other = (
        observed(2, "supported")
        if contradiction == "seed"
        else (observed(None, "unsupported") if contradiction == "support" else known)
    )
    unknown = observed(None, "unknown")
    left = (unknown, known) if unknown_first else (known, unknown)
    right = (other,)
    before = tuple(typed_bytes(r) for r in (*left, *right))
    status, reason = _factor_status(config, config, left, right)
    assert status == ("unverified" if contradiction == "none" else "not_comparable")
    assert reason == (
        "Seed support is unknown for at least one saved attempt."
        if contradiction == "none"
        else "The saved attempts have different random seeds or seed support."
    )
    assert tuple(typed_bytes(r) for r in (*left, *right)) == before
