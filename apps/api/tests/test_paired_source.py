"""Real source-archive reads; scripted observations are not model-quality evidence."""

import json
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256

import pytest
from test_b1_pilot_runner import CATALOG
from test_common_archive_boundaries import selected
from test_common_runner import EngineeringReplies, installed
from tool_execution_fixtures import configured

from incident_platform.evaluation.paired_dev import analyze_paired_dev
from incident_platform.evaluation.paired_source import paired_efficiency_from_common_archive
from incident_platform.experiments.common_archive import write_common_export
from incident_platform.experiments.common_plan import FrozenCommonPlan
from incident_platform.experiments.common_runner import InMemoryCommonAttemptLog, run_common_attempt
from incident_platform.experiments.identities import hash_event_sequence
from incident_platform.experiments.output_config_identity import config_hash_v5, shared_hash_v5
from incident_platform.experiments.output_execution_records import ExperimentConfigV5
from incident_platform.scenario.variants import EVIDENCE_VARIANTS, generate_variant


@lru_cache(maxsize=1)
def matrix():
    # All eight actual authored bases, explicit retained r1 sources in this test.
    seeds = [s for s in CATALOG.seeds if s.base.scenario_version == "r1"]
    assert len(seeds) == 8
    configs = []
    for seed in seeds:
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
                config = ExperimentConfigV5.model_validate(doc)
                doc["config_hash"] = config_hash_v5(config).model_dump(mode="json")
                doc["shared_factors_fingerprint"] = shared_hash_v5(config).model_dump(mode="json")
                configs.append(ExperimentConfigV5.model_validate(doc))
    return FrozenCommonPlan(policy_version="common-output3-matrix-r1", configs=tuple(configs))


async def bundle(tmp_path, *, executed=False):
    plan = matrix()
    adapter = EngineeringReplies()
    env, assessor = installed(adapter)
    attempt = ()
    if executed:
        config = next(
            c
            for c in plan.configs
            if c.configuration == "B1"
            and c.scenario.scenario_id == "fire-smoke-room-01"
            and c.scenario.evidence_variant == "clean"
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
    assert result.provenance == "declared_arithmetic_only_not_source_authorized"
    assert len(result.bases) == 8 and len(result.cells) == 48
    assert all(not c.left.attempts and not c.right.attempts for c in result.cells)
    analysis = analyze_paired_dev(result)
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
async def test_actual_raw_observations_are_freshly_verified_without_becoming_quality(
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
    )  # Fresh in-process semantic checks, not historical usage.
    assert analyze_paired_dev(result).primary_status == "unavailable"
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
        from incident_platform.output.common_context import (
            CommonAcceptancePolicy,
            common_policy_version,
        )

        for config in doc["configs"]:
            common = config["common_factors"]
            common["validator"]["version"] = common_policy_version(
                CommonAcceptancePolicy.model_validate(common["acceptance"])
            )
        changed = FrozenCommonPlan.model_validate(doc)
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
    from incident_platform.experiments.export import ExportIntegrityError

    with pytest.raises((ExportIntegrityError, ValueError)):
        await paired_efficiency_from_common_archive(
            directory, expected_plan=plan, environment=env, metric="actual_llm_calls"
        )


@pytest.mark.parametrize("missing", [False, True])
async def test_timeout_mapping_preserves_cause_and_retry_chain_efficiency(missing):
    from test_paired_dev import fixture as arithmetic_fixture

    from incident_platform.evaluation.paired_source import _arm
    from incident_platform.experiments.output_execution_records import RunRecordV5
    from incident_platform.experiments.role_replay import typed_bytes
    from incident_platform.inference.model import Measurement

    config, _ = selected()
    env, _ = installed(EngineeringReplies())
    original = (await run_common_attempt(config, env, InMemoryCommonAttemptLog())).record
    doc = original.model_dump(mode="json")
    doc.update(
        execution_status="timeout",
        terminal_outcome=None,
        failure_class="timeout",
        failure_details={"code": "timeout"},
    )
    doc["usage"]["llm_calls"] = (
        Measurement.unavailable("lost_usage") if missing else Measurement.reported(2)
    ).model_dump(mode="json")
    timed_out = RunRecordV5.model_validate(doc)
    # Separate real scripted attempt supplies a correctly bound, distinct basis.
    second = (await run_common_attempt(config, env, InMemoryCommonAttemptLog())).record
    doc = second.model_dump(mode="json")
    doc.update(retry_of_run_id=timed_out.run_id)
    doc["usage"]["llm_calls"] = Measurement.reported(3).model_dump(mode="json")
    retry = RunRecordV5.model_validate(doc)
    before = typed_bytes(timed_out), typed_bytes(retry)
    arm = _arm((timed_out, retry), None, "actual_llm_calls")
    assert arm.attempts[0].status == "failed" and arm.attempts[0].failure_class == "timeout"
    assert arm.attempts[0].run_id == timed_out.run_id
    assert arm.attempts[1].retry_of_run_id == timed_out.run_id
    data = arithmetic_fixture()
    first = data.cells[0].model_copy(update={"left": arm})
    data = data.model_copy(update={"cells": (first, *data.cells[1:])})
    result = analyze_paired_dev(data)
    pair = result.pairs[0]
    assert pair.left_contributing_attempts == 2
    assert pair.left_missing_measurements == int(missing)
    assert pair.left_value.value == (None if missing else 5.0)
    if missing:
        assert result.primary_status == "unavailable" and result.mean_effect is None
    assert (typed_bytes(timed_out), typed_bytes(retry)) == before
    assert timed_out.execution_status == "timeout"


async def test_pending_original_and_unavailable_measurements_remain_explicit(tmp_path):
    from incident_platform.experiments.paired_execution import _unknown_usage
    from incident_platform.experiments.paired_plan import ReservedAttempt

    plan = matrix()
    env, _ = installed(EngineeringReplies())
    config = plan.configs[0]
    reservation = ReservedAttempt(
        run_id="pending",
        trace_id="pending-trace",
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
    report = analyze_paired_dev(result)
    assert "left_in_flight" in report.unavailable_reasons
    assert report.mean_effect is report.bootstrap is None


async def test_changed_fresh_assessor_cannot_be_replaced_with_a_parsed_report(tmp_path):
    from incident_platform.experiments.export import ExportIntegrityError

    plan, env, adapter, assessor, directory, original = await bundle(tmp_path, executed=True)
    assessor.status = "unsupported"
    calls = len(adapter.received)
    with pytest.raises(ExportIntegrityError, match="fresh independent acceptance"):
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
    from incident_platform.evaluation.paired_source import _factor_status
    from incident_platform.experiments.records import FactorReference

    left, _ = selected()
    right = left.model_copy(update={"configuration": "B2"})
    env, _ = installed(EngineeringReplies())
    record = (await run_common_attempt(left, env, InMemoryCommonAttemptLog())).record
    # Pure factor arithmetic: explicit known seed and named efficiency-only factor.
    record = record.model_copy(update={"seed": None, "seed_support": "unsupported"})
    common = left.common_factors.model_copy(
        update={
            "evaluation": FactorReference(
                status="not_applicable", identity=None, version=None, reason="usage-only fixture"
            )
        }
    )
    left, right = (c.model_copy(update={"common_factors": common}) for c in (left, right))
    lrecords, rrecords = (record,), (record,)
    if case == "unknown_seed":
        rrecords = (record.model_copy(update={"seed": None, "seed_support": "unknown"}),)
    elif case == "seed_difference":
        lrecords = (record.model_copy(update={"seed": 1, "seed_support": "supported"}),)
        rrecords = (record.model_copy(update={"seed": 2, "seed_support": "supported"}),)
    elif case == "source_difference":
        right = right.model_copy(
            update={"scenario": right.scenario.model_copy(update={"scenario_version": "r999"})}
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
    from incident_platform.evaluation.paired_source import _measurement
    from incident_platform.inference.model import Measurement

    config, _ = selected()
    env, _ = installed(EngineeringReplies())
    record = (await run_common_attempt(config, env, InMemoryCommonAttemptLog())).record
    record = record.model_copy(
        update={
            "usage": record.usage.model_copy(
                update={"input_tokens": Measurement.reported(10**12 + 1)}
            )
        }
    )
    with pytest.raises(ValueError, match="unchanged paired arithmetic bound"):
        _measurement(record, "actual_input_tokens")


async def test_evaluation_split_is_not_admitted_by_development_batch_label(tmp_path):
    from pathlib import Path

    from incident_platform.scenario.catalog import load_seed_catalog

    # Authored source copies go through the actual catalog reader; no fabricated
    # ValidatedCatalog or verifier result supplies the source split.
    root = tmp_path / "catalog"
    for seed in CATALOG.seeds:
        if seed.base.scenario_version != "r1":
            continue
        path = root / seed.path
        path.parent.mkdir(parents=True, exist_ok=True)
        doc = seed.base.model_dump(mode="json", exclude_unset=True)
        doc["split"] = "evaluation"
        path.write_text(json.dumps(doc))
    env, _ = installed(EngineeringReplies())
    env = replace(env, catalog=load_seed_catalog(Path(root)))
    with pytest.raises(ValueError, match="development sources"):
        await paired_efficiency_from_common_archive(
            tmp_path / "absent", expected_plan=matrix(), environment=env, metric="actual_llm_calls"
        )


@pytest.mark.parametrize("fault", ["retry_policy", "source_revision", "repetition"])
def test_matrix_preflight_preserves_exact_global_arithmetic_contract(fault):
    from incident_platform.evaluation.paired_source import _plan

    doc = matrix().model_dump(mode="json")
    first = doc["configs"][0]["scenario"]["scenario_instance_id"]
    for config in doc["configs"]:
        if config["scenario"]["scenario_instance_id"] != first:
            continue
        if fault == "retry_policy":
            config["common_factors"]["inference"]["retry"]["policy_version"] = "different-retry"
        elif fault == "source_revision":
            config["scenario"]["scenario_version"] = "r999"
        else:
            config["repetition_index"] = 21
    plan = FrozenCommonPlan.model_validate(doc)
    with pytest.raises(
        ValueError,
        match={
            "retry_policy": "one exact frozen retry policy",
            "source_revision": "one exact source revision",
            "repetition": "eight bases and 1-20 repetitions",
        }[fault],
    ):
        _plan(plan)


@pytest.mark.parametrize("contradiction", ["seed", "support", "none"])
@pytest.mark.parametrize("unknown_first", [False, True])
async def test_unknown_retry_cannot_mask_known_observed_contradictions(
    contradiction, unknown_first
):
    from incident_platform.evaluation.paired_source import _factor_status
    from incident_platform.experiments.output_execution_records import RunRecordV5
    from incident_platform.experiments.role_replay import typed_bytes

    config, _ = selected()
    env, _ = installed(EngineeringReplies())
    original = (await run_common_attempt(config, env, InMemoryCommonAttemptLog())).record

    def observed(seed, support):
        doc = original.model_dump(mode="json")
        doc.update(seed=seed, seed_support=support)
        return RunRecordV5.model_validate(doc)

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
        "unknown observed seed support remains unknown, not a known mismatch"
        if contradiction == "none"
        else "observed seed or support differs across retained attempts"
    )
    assert tuple(typed_bytes(r) for r in (*left, *right)) == before
