"""Run B1 with fixed model replies and check the files it saves."""

import asyncio
import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from test_paired_batch_plans import make_plan_with_replay_start
from test_raw_evidence_runs import (
    CATALOG,
    ORIGIN,
    REPO_SCENARIOS,
    SCENARIO_IDS,
    StubValidator,
    environment,
)

from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.experiments.inputs.evidence_run_records import (
    EVIDENCE_RUN_RECORD_KIND,
    dump_evidence_run_settings,
    load_evidence_run_record_json,
    load_evidence_run_settings_json,
    parse_evidence_run_settings,
)
from incident_platform.experiments.inputs.input_hashes import (
    hash_comparison_factors,
    hash_experiment_config,
)
from incident_platform.experiments.runs import run_evidence_cases as runner_module
from incident_platform.experiments.runs.evidence_attempt import OutputCheck
from incident_platform.experiments.runs.evidence_batch import (
    BatchPreflightError,
    PlannedInstance,
)
from incident_platform.experiments.runs.prepare_evidence_batch import build_evidence_run_settings
from incident_platform.experiments.runs.run_evidence_cases import (
    CheckedEvidenceBatch,
    EvidenceAttemptLog,
    check_evidence_batch,
    run_checked_evidence_attempt,
    run_checked_evidence_batch,
)
from incident_platform.experiments.storage.batch_export import (
    ExportIntegrityError,
)
from incident_platform.experiments.storage.evidence_archive import (
    check_evidence_run_archive,
    save_evidence_results,
)
from incident_platform.experiments.storage.final_records import FINAL_RESULT_NAME
from incident_platform.experiments.storage.publish_files import load_final_result
from incident_platform.experiments.storage.run_records import (
    ACTION_TRACE_KIND,
    EVIDENCE_RUN_MANIFEST_KIND,
    RUN_CANCELLED,
    RUN_COMPLETED,
    SEED_SUPPORTED,
    SEED_UNSUPPORTED,
    MissingHash,
    RetryPolicy,
)
from incident_platform.inference import FakeInferenceAdapter, FakeReply, ProviderError
from incident_platform.ingestion.service import EvidenceIngestionService
from incident_platform.scenario.case_sets import REPORTS_WITH_COPIES
from incident_platform.scenario.catalog import load_seed_catalog
from incident_platform.scenario.loader import load_scenario_json
from incident_platform.scenario.model import BASE_REPORTS
from incident_platform.scenario.variants import EVIDENCE_VARIANTS

# Any: tamper helpers deliberately edit heterogeneous, untrusted archive documents.
Doc = dict[str, Any]
RETRY = RetryPolicy(policy_version="retry_provider_error", max_attempts=2, retry_on=("provider_error",))


def write_result(tmp_path: Path, result: CheckedEvidenceBatch, *, catalog: object = CATALOG) -> Path:
    directory = tmp_path / "export"
    save_evidence_results(
        directory,
        plan=result.plan,
        catalog=catalog,
        export_id="saved_evidence_run",
        created_at=ORIGIN.isoformat(),
        attempts=result.attempts,
    )
    return directory


def rewrite(directory: Path, path: str, doc: Doc) -> None:
    content = (json.dumps(doc, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    (directory / path).write_bytes(content)
    manifest = json.loads((directory / "manifest.json").read_text("utf-8"))
    for entry in manifest["artifact_index"]:
        if entry["path"] == path:
            entry["sha256"] = hashlib.sha256(content).hexdigest()
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


@pytest.mark.parametrize("revision", ["sensor_and_staff_reports", REPORTS_WITH_COPIES])
@pytest.mark.parametrize("scenario_id", SCENARIO_IDS)
@pytest.mark.parametrize("variant", EVIDENCE_VARIANTS)
async def test_new_paired_archive_keeps_original_sources_and_format(
    tmp_path: Path,
    revision: str,
    scenario_id: str,
    variant: str,
) -> None:
    plan = make_plan_with_replay_start(
        instances=(
            PlannedInstance(
                scenario_id=scenario_id,
                scenario_input_id=revision,
                evidence_variant=variant,
            ),
        )
    )
    before = plan.model_dump(mode="json", exclude_unset=True)
    adapter = FakeInferenceAdapter([FakeReply(completion_text="{}")])
    env = environment(adapter)
    result = await run_checked_evidence_batch(plan, env, EvidenceAttemptLog())
    directory = write_result(tmp_path, result)
    manifest = check_evidence_run_archive(directory)
    (attempt,) = result.attempts
    assert attempt.record.schema_id == EVIDENCE_RUN_RECORD_KIND
    assert attempt.record.execution_status == RUN_COMPLETED
    assert attempt.record.usage.llm_calls.value == 1 == len(adapter.received)
    assert attempt.record.usage.input_tokens.value is None
    assert attempt.record.usage.provider_cost.amount is None
    assert attempt.record.config_hash == result.configs[0].config_hash
    assert (
        load_evidence_run_settings_json((directory / manifest.config_refs[0]).read_bytes())
        == result.configs[0]
    )
    assert load_evidence_run_record_json((directory / manifest.runs[0]).read_bytes()) == attempt.record
    source = load_scenario_json(
        (directory / f"sources/{result.configs[0].config_id}.json").read_bytes()
    )
    assert source == attempt.planned_scenario
    assert (
        len(source.events) == attempt.artifacts.scenario_run["scenario_run"]["planned_event_count"]
    )
    trace = json.loads((directory / attempt.record.artifact_refs.trace).read_text("utf-8"))
    assert trace["schema_id"] == ACTION_TRACE_KIND
    assert manifest.schema_id == EVIDENCE_RUN_MANIFEST_KIND
    assert "schema_version" not in trace and "schema_version" not in manifest.model_dump()
    assert "expected_answer" not in source.model_dump()
    assert plan.model_dump(mode="json", exclude_unset=True) == before



@pytest.mark.parametrize("kind", ["provider", "timeout", "invalid-output", "empty-output", "caps"])
async def test_failed_attempts_export_actual_calls_and_unknown_usage(
    tmp_path: Path, kind: str
) -> None:
    plan = make_plan_with_replay_start()
    validator = StubValidator()
    reply = FakeReply(completion_text="{}")
    kwargs = {}
    if kind == "provider":
        reply = FakeReply(error=ProviderError(provider_code="test-down"))
    elif kind == "timeout":
        plan = make_plan_with_replay_start(
            common_factors=make_plan_with_replay_start().common_factors.model_copy(
                update={
                    "inference": make_plan_with_replay_start().common_factors.inference.model_copy(
                        update={"timeout_ms": 1}
                    )
                }
            )
        )
        reply = FakeReply(hang=True)
    elif kind == "invalid-output":
        validator = StubValidator(iter([OutputCheck(False, ("TEST_INVALID",), None)]))
    elif kind == "empty-output":
        reply = FakeReply(completion_text=None)
    else:
        limits = plan.common_factors.inference.limits.model_copy(update={"max_input_chars": 1})
        inference = plan.common_factors.inference.model_copy(update={"limits": limits})
        plan = make_plan_with_replay_start(
            common_factors=plan.common_factors.model_copy(update={"inference": inference})
        )
        kwargs["limits"] = limits
    adapter = FakeInferenceAdapter([reply])
    result = await run_checked_evidence_batch(
        plan, environment(adapter, validator, **kwargs), EvidenceAttemptLog()
    )
    record = result.attempts[0].record
    assert (
        record.failure_class
        == {
            "provider": "provider_error",
            "timeout": "timeout",
            "invalid-output": "invalid_output",
            "empty-output": "invalid_output",
            "caps": "inference_rejected",
        }[kind]
    )
    assert record.usage.llm_calls.value == (0 if kind == "caps" else 1)
    assert len(adapter.received) == record.usage.llm_calls.value
    check_evidence_run_archive(write_result(tmp_path, result))


@pytest.mark.parametrize("seed_supported", [False, True])
async def test_retry_checks_its_input_and_keeps_seed_with_new_ids(
    tmp_path: Path, seed_supported: bool
) -> None:
    plan = make_plan_with_replay_start(
        common_factors=make_plan_with_replay_start().common_factors.model_copy(
            update={
                "inference": make_plan_with_replay_start().common_factors.inference.model_copy(
                    update={"retry": RETRY}
                )
            }
        ),
        seeds=(7,),
        declared_seed_support=SEED_SUPPORTED,
    )
    adapter = FakeInferenceAdapter(
        [
            FakeReply(error=ProviderError(provider_code="test-down")),
            FakeReply(completion_text="{}"),
        ],
        supported_settings=frozenset(
            {"temperature", "top_p", "max_output_tokens", *({"seed"} if seed_supported else set())}
        ),
    )
    result = await run_checked_evidence_batch(plan, environment(adapter), EvidenceAttemptLog())
    first, second = result.attempts
    assert second.record.retry_of_run_id == first.record.run_id != second.record.run_id
    assert first.record.config_hash == second.record.config_hash
    assert first.planned_scenario == second.planned_scenario
    assert second.record.seed == (7 if seed_supported else None)
    assert second.record.seed_support == (SEED_SUPPORTED if seed_supported else SEED_UNSUPPORTED)
    assert all(a.record.usage.llm_calls.value == 1 for a in result.attempts)
    check_evidence_run_archive(write_result(tmp_path, result))


@pytest.mark.parametrize("stage", ["inference", "scenario"])
async def test_cancelled_batch_keeps_its_full_plan_and_raises_cancellation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    plan = make_plan_with_replay_start()
    config = build_evidence_run_settings(plan, CATALOG)[0]
    adapter = FakeInferenceAdapter([FakeReply(hang=True)])
    log = EvidenceAttemptLog()
    if stage == "scenario":
        original = EvidenceIngestionService.submit
        count = 0

        async def cancel_second(self: EvidenceIngestionService, submission: object) -> object:
            nonlocal count
            count += 1
            if count == 2:
                raise asyncio.CancelledError()
            return await original(self, submission)

        monkeypatch.setattr(EvidenceIngestionService, "submit", cancel_second)
    task = asyncio.create_task(run_checked_evidence_attempt(config, environment(adapter), log))
    if stage == "inference":
        await adapter.call_started(0).wait()
        task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    (attempt,) = log.attempts
    assert attempt.record.execution_status == RUN_CANCELLED
    assert attempt.record.schema_id == EVIDENCE_RUN_RECORD_KIND
    assert len(attempt.planned_scenario.events) > 1
    assert attempt.record.usage.llm_calls.value == (1 if stage == "inference" else 0)
    if stage == "scenario":
        assert attempt.artifacts.scenario_run["recorded"] is False
    result = CheckedEvidenceBatch(plan, (config,), log.attempts)
    check_evidence_run_archive(write_result(tmp_path, result))


async def test_partial_evidence_delivery_stops_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = EvidenceIngestionService.submit
    count = 0

    async def fail_second(self: EvidenceIngestionService, submission: object) -> object:
        nonlocal count
        count += 1
        if count == 2:
            raise RuntimeError("private-driver-detail")
        return await original(self, submission)

    monkeypatch.setattr(EvidenceIngestionService, "submit", fail_second)
    plan = make_plan_with_replay_start()
    adapter = FakeInferenceAdapter([])
    result = await run_checked_evidence_batch(plan, environment(adapter), EvidenceAttemptLog())
    attempt = result.attempts[0]
    raw = attempt.artifacts.scenario_run["scenario_run"]
    assert attempt.record.failure_class == "scenario_failed"
    assert len(raw["outcomes"]) == 1 < len(attempt.planned_scenario.events)
    assert attempt.artifacts.reasoning_input is None and not adapter.received
    assert "private-driver-detail" not in json.dumps(attempt.artifacts.scenario_run)
    check_evidence_run_archive(write_result(tmp_path, result))


@pytest.mark.parametrize("identity", ["event", "config", "shared"])
@pytest.mark.parametrize("unavailable", [False, True])
async def test_unverified_input_stops_before_requesting_ids_or_time(
    identity: str, unavailable: bool
) -> None:
    plan = make_plan_with_replay_start()
    config = build_evidence_run_settings(plan, CATALOG)[0]
    value = (
        MissingHash.unavailable("test-unavailable")
        if unavailable
        else config.config_hash.model_copy(update={"value": "0" * 64})
    )
    if identity == "event":
        if not unavailable:
            value = config.scenario.event_sequence_identity.model_copy(update={"value": "0" * 64})
        config = config.model_copy(
            update={
                "scenario": config.scenario.model_copy(update={"event_sequence_identity": value})
            }
        )
    elif identity == "shared":
        if not unavailable:
            value = config.comparison_inputs_hash.model_copy(update={"value": "0" * 64})
        config = config.model_copy(update={"comparison_inputs_hash": value})
    else:
        config = config.model_copy(update={"config_hash": value})

    def forbidden() -> Any:
        raise AssertionError("preflight caused an attempt effect")

    adapter = FakeInferenceAdapter([])
    env = dataclasses.replace(
        environment(adapter), new_id=forbidden, clock=forbidden, monotonic=forbidden
    )
    log = EvidenceAttemptLog()
    with pytest.raises(ArtifactRejectedError):
        await run_checked_evidence_attempt(config, env, log)
    assert log.attempts == () and adapter.received == []


@pytest.mark.parametrize("problem", ["origin", "naive", "prompt", "provider", "limits", "timeout"])
async def test_wrong_installed_settings_stop_before_any_attempt_runs(problem: str) -> None:
    plan = make_plan_with_replay_start()
    config = build_evidence_run_settings(plan, CATALOG)[0]
    adapter = FakeInferenceAdapter([], provider="other" if problem == "provider" else "fake")
    env = environment(adapter)
    if problem == "origin":
        env = dataclasses.replace(env, replay_origin=ORIGIN.replace(year=2025))
    elif problem == "naive":
        env = dataclasses.replace(env, replay_origin=ORIGIN.replace(tzinfo=None))
    elif problem == "prompt":
        env = dataclasses.replace(
            env,
            prompt=env.prompt.model_copy(
                update={"prompt": env.prompt.prompt.model_copy(update={"instruction_set": "other"})}
            ),
        )
    elif problem == "limits":
        env = environment(
            adapter,
            limits=config.common_factors.inference.limits.model_copy(update={"max_input_chars": 1}),
        )
    elif problem == "timeout":
        doc = dump_evidence_run_settings(config)
        doc["common_factors"]["inference"]["timeout_ms"] = 60_001
        staged = parse_evidence_run_settings(doc)
        source = runner_module._planned_source(staged, CATALOG).scenario
        doc["config_hash"] = hash_experiment_config(staged, source).model_dump(mode="json")
        doc["comparison_inputs_hash"] = hash_comparison_factors(staged, source).model_dump(
            mode="json"
        )
        config = parse_evidence_run_settings(doc)

    def forbidden() -> Any:
        raise AssertionError("preflight caused an attempt effect")

    env = dataclasses.replace(env, new_id=forbidden, clock=forbidden, monotonic=forbidden)
    with pytest.raises((ArtifactRejectedError, BatchPreflightError)):
        await run_checked_evidence_attempt(config, env, EvidenceAttemptLog())
    assert not adapter.received


async def test_changed_input_after_setup_keeps_the_checked_source_and_origin() -> None:
    history = load_seed_catalog(REPO_SCENARIOS)
    plan = make_plan_with_replay_start()
    config = build_evidence_run_settings(plan, history)[0]
    seed = history.find(SCENARIO_IDS[0], "sensor_and_staff_reports")
    assert seed is not None
    original = seed.base
    adapter = FakeInferenceAdapter([FakeReply(completion_text="{}")])
    env = dataclasses.replace(environment(adapter), catalog=history)
    new_id = env.new_id

    def mutate_then_id() -> str:
        event = original.events[0]
        evidence = event.evidence_input.model_copy(
            update={"payload": {"changed-after-preflight": True}}
        )
        object.__setattr__(
            seed,
            "base",
            original.model_copy(
                update={
                    "events": (
                        event.model_copy(update={"evidence_input": evidence}),
                        *original.events[1:],
                    )
                }
            ),
        )
        object.__setattr__(env, "replay_origin", ORIGIN.replace(year=2025))
        return new_id()

    object.__setattr__(env, "new_id", mutate_then_id)
    attempt = await run_checked_evidence_attempt(config, env, EvidenceAttemptLog())
    assert attempt.record.execution_status == RUN_COMPLETED
    assert (
        attempt.planned_scenario.events[0].evidence_input.payload
        == original.events[0].evidence_input.payload
    )
    assert "changed-after-preflight" not in adapter.received[0].messages[1].content
    assert attempt.artifacts.scenario_run["scenario_run"]["run_origin"].startswith("2026-10-22")


@pytest.mark.parametrize("problem", ["empty", "duplicate", "missing", "seed", "mixed-release"])
def test_invalid_case_matrix_is_rejected_before_running(problem: str) -> None:
    plan = make_plan_with_replay_start(repetitions=2, seeds=(None, None))
    configs = build_evidence_run_settings(plan, CATALOG)
    if problem == "empty":
        configs = ()
    elif problem == "duplicate":
        configs = (configs[0], configs[0])
    elif problem == "missing":
        configs = configs[:1]
    elif problem == "seed":
        configs = (
            configs[0].model_copy(
                update={
                    "randomness": configs[0].randomness.model_copy(update={"requested_seed": 7})
                }
            ),
            configs[1],
        )
    else:
        plan = make_plan_with_replay_start(
            instances=(
                PlannedInstance(
                    scenario_id=SCENARIO_IDS[0], scenario_input_id="sensor_and_staff_reports", evidence_variant=BASE_REPORTS
                ),
                PlannedInstance(
                    scenario_id=SCENARIO_IDS[0], scenario_input_id=REPORTS_WITH_COPIES, evidence_variant="duplicate"
                ),
            )
        )
    with pytest.raises((ArtifactRejectedError, BatchPreflightError)):
        check_evidence_batch(plan, configs, environment(FakeInferenceAdapter([])))


async def exported(tmp_path: Path) -> tuple[Path, CheckedEvidenceBatch]:
    result = await run_checked_evidence_batch(
        make_plan_with_replay_start(),
        environment(FakeInferenceAdapter([FakeReply(completion_text="{}")])),
        EvidenceAttemptLog(),
    )
    return write_result(tmp_path, result), result


@pytest.mark.parametrize(
    "tamper",
    [
        "source-payload",
        "source-audit",
        "source-version",
        "origin",
        "input-prefix",
        "outcome",
        "planned-count",
        "partial-status",
        "rejected-outcome",
        "recorded-false",
        "missing-source",
        "extra-indexed",
        "settings_with_format_number",
        "result_with_format_number",
        "unavailable",
        "digest",
        "invalid-recorded",
        "invalid-origin",
    ],
)
async def test_archive_rejects_changed_source_execution_and_format_after_rehash(
    tmp_path: Path, tamper: str
) -> None:
    directory, result = await exported(tmp_path)
    # Exercise source and record checks through the historical reader.
    (directory / FINAL_RESULT_NAME).unlink()
    config = result.configs[0]
    attempt = result.attempts[0]
    source_path = f"sources/{config.config_id}.json"
    trace_path = attempt.record.artifact_refs.trace
    config_path = f"configs/{config.config_id}.json"
    if tamper.startswith("source-"):
        doc = json.loads((directory / source_path).read_text("utf-8"))
        if tamper == "source-payload":
            doc["events"][0]["evidence_input"]["payload"] = {"changed": True}
        elif tamper == "source-audit":
            doc["events"][0]["event_id"] = "other-audit-id"
        else:
            doc["schema_version"] = "unexpected_format"
        rewrite(directory, source_path, doc)
    elif tamper in {
        "origin",
        "input-prefix",
        "outcome",
        "planned-count",
        "partial-status",
        "rejected-outcome",
        "recorded-false",
        "invalid-recorded",
        "invalid-origin",
    }:
        doc = json.loads((directory / trace_path).read_text("utf-8"))
        raw = doc["scenario_run"]["scenario_run"]
        if tamper == "origin":
            raw["run_origin"] = "2025-01-01T00:00:00.000000Z"
        elif tamper == "invalid-origin":
            raw["run_origin"] = 1
        elif tamper == "input-prefix":
            user = json.loads(doc["reasoning_input"]["messages"][1]["content"])
            user["evidence"] = user["evidence"][:1]
            doc["reasoning_input"]["messages"][1]["content"] = json.dumps(
                user, sort_keys=True, separators=(",", ":")
            )
        elif tamper == "outcome":
            raw["outcomes"][0]["event_id"] = "other-event"
        elif tamper == "planned-count":
            raw["planned_event_count"] = True
        elif tamper == "partial-status":
            raw["execution_status"] = "failed"
        elif tamper == "rejected-outcome":
            raw["outcomes"][0]["result"]["status"] = "rejected"
        elif tamper == "recorded-false":
            doc["scenario_run"] = {"recorded": False, "reason": "missing"}
        else:
            doc["scenario_run"] = {"recorded": 1}
        rewrite(directory, trace_path, doc)
    elif tamper == "missing-source":
        (directory / source_path).unlink()
        doc = json.loads((directory / "manifest.json").read_text("utf-8"))
        doc["artifact_index"] = [e for e in doc["artifact_index"] if e["path"] != source_path]
        (directory / "manifest.json").write_text(json.dumps(doc), encoding="utf-8")
    elif tamper == "extra-indexed":
        content = b"extra"
        (directory / "extra.txt").write_bytes(content)
        doc = json.loads((directory / "manifest.json").read_text("utf-8"))
        doc["artifact_index"].append(
            {"path": "extra.txt", "sha256": hashlib.sha256(content).hexdigest()}
        )
        (directory / "manifest.json").write_text(json.dumps(doc), encoding="utf-8")
    else:
        path = (
            f"runs/{attempt.record.run_id}/run-record.json" if tamper == "result_with_format_number" else config_path
        )
        doc = json.loads((directory / path).read_text("utf-8"))
        if tamper in {"settings_with_format_number", "result_with_format_number"}:
            doc["schema_version"] = "unexpected_format"
        elif tamper == "unavailable":
            doc["config_hash"] = MissingHash.unavailable("missing").model_dump()
        else:
            doc["config_hash"]["value"] = "0" * 64
        rewrite(directory, path, doc)
    with pytest.raises((ArtifactRejectedError, ExportIntegrityError)):
        check_evidence_run_archive(directory)


async def test_missing_attempts_keep_all_the_planned_sources(tmp_path: Path) -> None:
    plan = make_plan_with_replay_start(repetitions=2, seeds=(None, None))
    configs = build_evidence_run_settings(plan, CATALOG)
    result = CheckedEvidenceBatch(plan, configs, ())
    directory = write_result(tmp_path, result)
    manifest = check_evidence_run_archive(directory)
    assert manifest.planned_run_count == len(manifest.missing_or_unexecuted) == 2
    assert all((directory / f"sources/{c.config_id}.json").is_file() for c in configs)


async def test_final_record_requires_the_original_manifest_bytes(tmp_path: Path) -> None:
    directory, _ = await exported(tmp_path)
    manifest = directory / "manifest.json"
    original = check_evidence_run_archive(directory)
    assert load_final_result(directory, expected_entry="manifest.json") is not None
    with manifest.open("ab") as saved:
        saved.write(b"\n")
    with pytest.raises(ExportIntegrityError):
        check_evidence_run_archive(directory)
    (directory / FINAL_RESULT_NAME).unlink()
    assert check_evidence_run_archive(directory) == original


async def test_source_mismatch_leaves_no_partial_export(tmp_path: Path) -> None:
    result = await run_checked_evidence_batch(
        make_plan_with_replay_start(),
        environment(FakeInferenceAdapter([FakeReply(completion_text="{}")])),
        EvidenceAttemptLog(),
    )
    attempt = result.attempts[0]
    source = attempt.planned_scenario
    event = source.events[0].model_copy(update={"event_id": "different-audit-id"})
    changed = dataclasses.replace(
        attempt, planned_scenario=source.model_copy(update={"events": (event, *source.events[1:])})
    )
    with pytest.raises(ExportIntegrityError):
        write_result(tmp_path, dataclasses.replace(result, attempts=(changed,)))
    assert not list(tmp_path.iterdir())




@pytest.mark.parametrize(
    "tamper",
    [
        "unknown-parent",
        "completed-parent",
        "duplicate-root",
        "parent-identity",
        "prompt-text",
        "limit",
    ],
)
async def test_changed_retry_policy_or_input_stops_before_redispatch(tamper: str) -> None:
    factors = make_plan_with_replay_start().common_factors
    plan = make_plan_with_replay_start(
        common_factors=factors.model_copy(
            update={"inference": factors.inference.model_copy(update={"retry": RETRY})}
        )
    )
    config = build_evidence_run_settings(plan, CATALOG)[0]
    adapter = FakeInferenceAdapter(
        [FakeReply(error=ProviderError(provider_code="down")), FakeReply(completion_text="{}")]
    )
    env = environment(adapter)
    log = EvidenceAttemptLog()
    first = await run_checked_evidence_attempt(config, env, log)
    parent_id = first.record.run_id
    if tamper == "unknown-parent":
        parent_id = "missing-parent"
    elif tamper == "completed-parent":
        record = first.record.model_copy(
            update={
                "failure_class": None,
                "failure_details": None,
                "execution_status": RUN_COMPLETED,
                "final_outcome": "final_recommendation",
            }
        )
        log._attempts[0] = dataclasses.replace(first, record=record)
    elif tamper == "duplicate-root":
        parent_id = None
    elif tamper == "parent-identity":
        log._attempts[0] = dataclasses.replace(
            first,
            record=first.record.model_copy(update={"scenario_instance_id": "forged-instance"}),
        )
    elif tamper == "prompt-text":
        env = dataclasses.replace(
            env, prompt=env.prompt.model_copy(update={"system_text": "different instructions"})
        )
    else:
        second = await run_checked_evidence_attempt(config, env, log, retry_of_run_id=parent_id)
        parent_id = second.record.run_id
    before = len(adapter.received)
    with pytest.raises((ArtifactRejectedError, BatchPreflightError, ExportIntegrityError)):
        await run_checked_evidence_attempt(config, env, log, retry_of_run_id=parent_id)
    assert len(adapter.received) == before


async def test_batch_rejects_a_used_log_without_dispatching() -> None:
    plan = make_plan_with_replay_start()
    adapter = FakeInferenceAdapter([FakeReply(completion_text="{}")])
    env = environment(adapter)
    log = EvidenceAttemptLog()
    await run_checked_evidence_batch(plan, env, log)
    with pytest.raises(BatchPreflightError):
        await run_checked_evidence_batch(plan, env, log)
    assert len(adapter.received) == 1


async def test_archive_rejects_changed_shared_settings_after_rehash(tmp_path: Path) -> None:
    plan = make_plan_with_replay_start(
        instances=(
            PlannedInstance(
                scenario_id=SCENARIO_IDS[0], scenario_input_id="sensor_and_staff_reports", evidence_variant=BASE_REPORTS
            ),
            PlannedInstance(
                scenario_id=SCENARIO_IDS[0], scenario_input_id="sensor_and_staff_reports", evidence_variant="duplicate"
            ),
        )
    )
    result = await run_checked_evidence_batch(
        plan,
        environment(
            FakeInferenceAdapter([FakeReply(completion_text="{}"), FakeReply(completion_text="{}")])
        ),
        EvidenceAttemptLog(),
    )
    directory = write_result(tmp_path, result)
    (directory / FINAL_RESULT_NAME).unlink()
    config = result.configs[1]
    doc = dump_evidence_run_settings(config)
    doc["common_factors"]["evaluation"]["reason"] = "different unresolved factor"
    staged = parse_evidence_run_settings(doc)
    source = result.attempts[1].planned_scenario
    doc["config_hash"] = hash_experiment_config(staged, source).model_dump(mode="json")
    doc["comparison_inputs_hash"] = hash_comparison_factors(staged, source).model_dump(mode="json")
    rewrite(directory, f"configs/{config.config_id}.json", doc)
    attempt = result.attempts[1]
    runpath = f"runs/{attempt.record.run_id}/run-record.json"
    run = json.loads((directory / runpath).read_text("utf-8"))
    run["config_hash"] = doc["config_hash"]
    run["comparison_inputs_hash"] = doc["comparison_inputs_hash"]
    rewrite(directory, runpath, run)
    with pytest.raises(ExportIntegrityError, match="different settings for the same comparison"):
        check_evidence_run_archive(directory)


async def test_invalid_case_key_stops_before_requesting_an_id() -> None:
    config = build_evidence_run_settings(make_plan_with_replay_start(), CATALOG)[0].model_copy(
        update={"config_id": "forged-config-id"}
    )

    def forbidden() -> Any:
        raise AssertionError("must not start")

    env = dataclasses.replace(environment(FakeInferenceAdapter([])), new_id=forbidden)
    with pytest.raises(BatchPreflightError, match="settings ID does not match the planned case"):
        await run_checked_evidence_attempt(config, env, EvidenceAttemptLog())


async def test_stored_sources_are_checked_before_record_callbacks() -> None:
    history = load_seed_catalog(REPO_SCENARIOS)
    config = build_evidence_run_settings(make_plan_with_replay_start(), history)[0]
    seed = history.find(SCENARIO_IDS[0], "sensor_and_staff_reports")
    assert seed is not None
    calls: list[str] = []

    class HostileStorage(dict[str, object]):
        def __contains__(self, key: object) -> bool:
            calls.append("contains")
            raise AssertionError("private-callback-detail")

    base = seed.base.model_copy()
    hostile = HostileStorage(vars(base))
    object.__setattr__(base, "__dict__", hostile)
    object.__setattr__(seed, "base", base)
    adapter = FakeInferenceAdapter([])
    with pytest.raises(ArtifactRejectedError):
        await run_checked_evidence_attempt(
            config,
            dataclasses.replace(environment(adapter), catalog=history),
            EvidenceAttemptLog(),
        )
    assert calls == [] and adapter.received == []


@pytest.mark.parametrize("change", ["audit-id", "declared-set-order"])
async def test_retry_keeps_the_exact_saved_input_when_hashes_match(
    change: str,
) -> None:
    history = load_seed_catalog(REPO_SCENARIOS)
    seed = history.find(SCENARIO_IDS[0], "sensor_and_staff_reports")
    assert seed is not None
    base = seed.base
    first = base.events[0]
    evidence = first.evidence_input.model_copy(update={"entity_refs": ("room-a", "room-b")})
    base = base.model_copy(
        update={"events": (first.model_copy(update={"evidence_input": evidence}), *base.events[1:])}
    )
    object.__setattr__(seed, "base", base)
    factors = make_plan_with_replay_start().common_factors
    plan = make_plan_with_replay_start(
        common_factors=factors.model_copy(
            update={"inference": factors.inference.model_copy(update={"retry": RETRY})}
        )
    )
    config = build_evidence_run_settings(plan, history)[0]
    adapter = FakeInferenceAdapter([FakeReply(error=ProviderError(provider_code="down"))])
    env = dataclasses.replace(environment(adapter), catalog=history)
    log = EvidenceAttemptLog()
    attempt = await run_checked_evidence_attempt(config, env, log)
    event = base.events[0]
    if change == "audit-id":
        event = event.model_copy(update={"event_id": "renamed-audit-id"})
    else:
        event = event.model_copy(
            update={
                "evidence_input": event.evidence_input.model_copy(
                    update={"entity_refs": ("room-b", "room-a")}
                )
            }
        )
    object.__setattr__(seed, "base", base.model_copy(update={"events": (event, *base.events[1:])}))
    assert build_evidence_run_settings(plan, history)[0].config_hash == config.config_hash
    with pytest.raises(BatchPreflightError, match="source copy changed before retry"):
        await run_checked_evidence_attempt(config, env, log, retry_of_run_id=attempt.record.run_id)
    assert len(adapter.received) == 1 and len(log.attempts) == 1
