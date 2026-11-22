"""Fresh v2 B1 execution/archive tests: scripted providers, no live calls."""

import asyncio
import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from test_b1_pilot_runner import (
    CATALOG,
    ORIGIN,
    REPO_SCENARIOS,
    SCENARIO_IDS,
    StubValidator,
    environment,
    make_plan,
)
from test_paired_batch_planning import make_v2_plan

from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.experiments import pilot_runner as runner_module
from incident_platform.experiments.batch import BatchPreflightError, PlannedInstance, plan_configs
from incident_platform.experiments.export import ExportIntegrityError, verify_batch_export
from incident_platform.experiments.identities import hash_experiment_config, hash_shared_factors
from incident_platform.experiments.pilot_archive import (
    verify_batch_export_v2,
    write_batch_export_v2,
)
from incident_platform.experiments.pilot_batch import plan_configs_v2
from incident_platform.experiments.pilot_records import (
    dump_experiment_config_v2,
    load_experiment_config_v2_json,
    load_run_record_v2_json,
    parse_experiment_config_v2,
)
from incident_platform.experiments.pilot_runner import (
    BatchResultV2,
    InMemoryAttemptLogV2,
    preflight_v2,
    run_b1_attempt_v2,
    run_b1_batch_v2,
)
from incident_platform.experiments.records import DerivedIdentity, RetryPolicy
from incident_platform.experiments.runner import OutputCheck
from incident_platform.inference import FakeInferenceAdapter, FakeReply, ProviderError
from incident_platform.ingestion.service import EvidenceIngestionService
from incident_platform.scenario.catalog import load_seed_catalog
from incident_platform.scenario.loader import load_scenario_json
from incident_platform.scenario.variants import EVIDENCE_VARIANTS

# Any: tamper helpers deliberately edit heterogeneous, untrusted archive documents.
Doc = dict[str, Any]
RETRY = RetryPolicy(policy_version="v2-test-retry-r1", max_attempts=2, retry_on=("provider_error",))


def write_result(tmp_path: Path, result: BatchResultV2, *, catalog: object = CATALOG) -> Path:
    directory = tmp_path / "export"
    write_batch_export_v2(
        directory,
        plan=result.plan,
        catalog=catalog,
        export_id="v2-test-export",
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


@pytest.mark.parametrize("revision", ["r1", "r2"])
@pytest.mark.parametrize("scenario_id", SCENARIO_IDS)
@pytest.mark.parametrize("variant", EVIDENCE_VARIANTS)
async def test_fresh_v2_run_export_verify_keeps_exact_versions_and_full_sources(
    tmp_path: Path,
    revision: str,
    scenario_id: str,
    variant: str,
) -> None:
    plan = make_v2_plan(
        instances=(
            PlannedInstance(
                scenario_id=scenario_id,
                scenario_version=revision,
                evidence_variant=variant,
            ),
        )
    )
    before = plan.model_dump(mode="json", exclude_unset=True)
    adapter = FakeInferenceAdapter([FakeReply(completion_text="{}")])
    env = environment(adapter)
    result = await run_b1_batch_v2(plan, env, InMemoryAttemptLogV2())
    directory = write_result(tmp_path, result)
    manifest = verify_batch_export_v2(directory)
    (attempt,) = result.attempts
    assert attempt.record.schema_version == "2.0.0"
    assert attempt.record.execution_status == "completed"
    assert attempt.record.usage.llm_calls.value == 1 == len(adapter.received)
    assert attempt.record.usage.input_tokens.value is None
    assert attempt.record.usage.provider_cost.amount is None
    assert attempt.record.config_hash == result.configs[0].config_hash
    assert (
        load_experiment_config_v2_json((directory / manifest.config_refs[0]).read_bytes())
        == result.configs[0]
    )
    assert load_run_record_v2_json((directory / manifest.runs[0]).read_bytes()) == attempt.record
    source = load_scenario_json(
        (directory / f"sources/{result.configs[0].config_id}.json").read_bytes()
    )
    assert source == attempt.planned_scenario
    assert (
        len(source.events) == attempt.artifacts.scenario_run["scenario_run"]["planned_event_count"]
    )
    trace = json.loads((directory / attempt.record.artifact_refs.trace).read_text("utf-8"))
    assert trace["schema_version"] == manifest.schema_version == "1.0.0"
    assert "oracle" not in (directory / f"sources/{result.configs[0].config_id}.json").read_text(
        "utf-8"
    )
    assert plan.model_dump(mode="json", exclude_unset=True) == before
    with pytest.raises(ArtifactRejectedError):
        verify_batch_export(directory)


@pytest.mark.parametrize("kind", ["provider", "timeout", "invalid-output", "empty-output", "caps"])
async def test_v2_failed_attempts_export_actual_calls_and_unknown_usage(
    tmp_path: Path, kind: str
) -> None:
    plan = make_v2_plan()
    validator = StubValidator()
    reply = FakeReply(completion_text="{}")
    kwargs = {}
    if kind == "provider":
        reply = FakeReply(error=ProviderError(provider_code="test-down"))
    elif kind == "timeout":
        plan = make_v2_plan(
            common_factors=make_v2_plan().common_factors.model_copy(
                update={
                    "inference": make_v2_plan().common_factors.inference.model_copy(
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
        plan = make_v2_plan(
            common_factors=plan.common_factors.model_copy(update={"inference": inference})
        )
        kwargs["limits"] = limits
    adapter = FakeInferenceAdapter([reply])
    result = await run_b1_batch_v2(
        plan, environment(adapter, validator, **kwargs), InMemoryAttemptLogV2()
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
    verify_batch_export_v2(write_result(tmp_path, result))


@pytest.mark.parametrize("seed_supported", [False, True])
async def test_v2_retry_revalidates_and_retains_actual_seed_and_new_ids(
    tmp_path: Path, seed_supported: bool
) -> None:
    plan = make_v2_plan(
        common_factors=make_v2_plan().common_factors.model_copy(
            update={
                "inference": make_v2_plan().common_factors.inference.model_copy(
                    update={"retry": RETRY}
                )
            }
        ),
        seeds=(7,),
        declared_seed_support="supported",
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
    result = await run_b1_batch_v2(plan, environment(adapter), InMemoryAttemptLogV2())
    first, second = result.attempts
    assert second.record.retry_of_run_id == first.record.run_id != second.record.run_id
    assert first.record.config_hash == second.record.config_hash
    assert first.planned_scenario == second.planned_scenario
    assert second.record.seed == (7 if seed_supported else None)
    assert second.record.seed_support == ("supported" if seed_supported else "unsupported")
    assert all(a.record.usage.llm_calls.value == 1 for a in result.attempts)
    verify_batch_export_v2(write_result(tmp_path, result))


@pytest.mark.parametrize("stage", ["inference", "scenario"])
async def test_v2_cancellation_retains_full_plan_and_propagates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    plan = make_v2_plan()
    config = plan_configs_v2(plan, CATALOG)[0]
    adapter = FakeInferenceAdapter([FakeReply(hang=True)])
    log = InMemoryAttemptLogV2()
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
    task = asyncio.create_task(run_b1_attempt_v2(config, environment(adapter), log))
    if stage == "inference":
        await adapter.call_started(0).wait()
        task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    (attempt,) = log.attempts
    assert attempt.record.execution_status == "cancelled"
    assert attempt.record.schema_version == "2.0.0"
    assert len(attempt.planned_scenario.events) > 1
    assert attempt.record.usage.llm_calls.value == (1 if stage == "inference" else 0)
    if stage == "scenario":
        assert attempt.artifacts.scenario_run["recorded"] is False
    result = BatchResultV2(plan, (config,), log.attempts)
    verify_batch_export_v2(write_result(tmp_path, result))


async def test_v2_partial_ingestion_failure_never_runs_on_a_prefix(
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
    plan = make_v2_plan()
    adapter = FakeInferenceAdapter([])
    result = await run_b1_batch_v2(plan, environment(adapter), InMemoryAttemptLogV2())
    attempt = result.attempts[0]
    raw = attempt.artifacts.scenario_run["scenario_run"]
    assert attempt.record.failure_class == "scenario_failed"
    assert len(raw["outcomes"]) == 1 < len(attempt.planned_scenario.events)
    assert attempt.artifacts.reasoning_input is None and not adapter.received
    assert "private-driver-detail" not in json.dumps(attempt.artifacts.scenario_run)
    verify_batch_export_v2(write_result(tmp_path, result))


@pytest.mark.parametrize("identity", ["event", "config", "shared"])
@pytest.mark.parametrize("unavailable", [False, True])
async def test_v2_untrusted_identity_cannot_launch_before_ids_or_clocks(
    identity: str, unavailable: bool
) -> None:
    plan = make_v2_plan()
    config = plan_configs_v2(plan, CATALOG)[0]
    value = (
        DerivedIdentity.unavailable("test-unavailable")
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
            value = config.shared_factors_fingerprint.model_copy(update={"value": "0" * 64})
        config = config.model_copy(update={"shared_factors_fingerprint": value})
    else:
        config = config.model_copy(update={"config_hash": value})

    def forbidden() -> Any:
        raise AssertionError("preflight caused an attempt effect")

    adapter = FakeInferenceAdapter([])
    env = dataclasses.replace(
        environment(adapter), new_id=forbidden, clock=forbidden, monotonic=forbidden
    )
    log = InMemoryAttemptLogV2()
    with pytest.raises(ArtifactRejectedError):
        await run_b1_attempt_v2(config, env, log)
    assert log.attempts == () and adapter.received == []


@pytest.mark.parametrize("problem", ["origin", "naive", "prompt", "provider", "limits", "timeout"])
async def test_v2_environment_mismatch_rejects_before_attempt_effects(problem: str) -> None:
    plan = make_v2_plan()
    config = plan_configs_v2(plan, CATALOG)[0]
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
                update={"prompt": env.prompt.prompt.model_copy(update={"prompt_version": "other"})}
            ),
        )
    elif problem == "limits":
        env = environment(
            adapter,
            limits=config.common_factors.inference.limits.model_copy(update={"max_input_chars": 1}),
        )
    elif problem == "timeout":
        doc = dump_experiment_config_v2(config)
        doc["common_factors"]["inference"]["timeout_ms"] = 60_001
        staged = parse_experiment_config_v2(doc)
        source = runner_module._planned_source(staged, CATALOG).scenario
        doc["config_hash"] = hash_experiment_config(staged, source).model_dump(mode="json")
        doc["shared_factors_fingerprint"] = hash_shared_factors(staged, source).model_dump(
            mode="json"
        )
        config = parse_experiment_config_v2(doc)

    def forbidden() -> Any:
        raise AssertionError("preflight caused an attempt effect")

    env = dataclasses.replace(env, new_id=forbidden, clock=forbidden, monotonic=forbidden)
    with pytest.raises((ArtifactRejectedError, BatchPreflightError)):
        await run_b1_attempt_v2(config, env, InMemoryAttemptLogV2())
    assert not adapter.received


async def test_v2_uses_private_sources_and_origin_after_preflight_mutation() -> None:
    history = load_seed_catalog(REPO_SCENARIOS)
    plan = make_v2_plan()
    config = plan_configs_v2(plan, history)[0]
    seed = history.find(SCENARIO_IDS[0], "r1")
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
    attempt = await run_b1_attempt_v2(config, env, InMemoryAttemptLogV2())
    assert attempt.record.execution_status == "completed"
    assert (
        attempt.planned_scenario.events[0].evidence_input.payload
        == original.events[0].evidence_input.payload
    )
    assert "changed-after-preflight" not in adapter.received[0].messages[1].content
    assert attempt.artifacts.scenario_run["scenario_run"]["run_origin"].startswith("2026-10-22")


@pytest.mark.parametrize("problem", ["empty", "duplicate", "missing", "seed", "mixed-release"])
def test_v2_full_matrix_preflight_rejects_before_effects(problem: str) -> None:
    plan = make_v2_plan(repetitions=2, seeds=(None, None))
    configs = plan_configs_v2(plan, CATALOG)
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
        plan = make_v2_plan(
            instances=(
                PlannedInstance(
                    scenario_id=SCENARIO_IDS[0], scenario_version="r1", evidence_variant="clean"
                ),
                PlannedInstance(
                    scenario_id=SCENARIO_IDS[0], scenario_version="r2", evidence_variant="duplicate"
                ),
            )
        )
    with pytest.raises((ArtifactRejectedError, BatchPreflightError)):
        preflight_v2(plan, configs, environment(FakeInferenceAdapter([])))


async def exported(tmp_path: Path) -> tuple[Path, BatchResultV2]:
    result = await run_b1_batch_v2(
        make_v2_plan(),
        environment(FakeInferenceAdapter([FakeReply(completion_text="{}")])),
        InMemoryAttemptLogV2(),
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
        "v1-config",
        "v1-run",
        "unavailable",
        "digest",
        "invalid-recorded",
        "invalid-origin",
    ],
)
async def test_v2_archive_rejects_reindexed_source_execution_and_version_tampering(
    tmp_path: Path, tamper: str
) -> None:
    directory, result = await exported(tmp_path)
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
            doc["schema_version"] = "9.0.0"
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
            f"runs/{attempt.record.run_id}/run-record.json" if tamper == "v1-run" else config_path
        )
        doc = json.loads((directory / path).read_text("utf-8"))
        if tamper in {"v1-config", "v1-run"}:
            doc["schema_version"] = "1.0.0"
        elif tamper == "unavailable":
            doc["config_hash"] = DerivedIdentity.unavailable("missing").model_dump()
        else:
            doc["config_hash"]["value"] = "0" * 64
        rewrite(directory, path, doc)
    with pytest.raises((ArtifactRejectedError, ExportIntegrityError)):
        verify_batch_export_v2(directory)


async def test_v2_missing_attempts_still_retain_complete_planned_sources(tmp_path: Path) -> None:
    plan = make_v2_plan(repetitions=2, seeds=(None, None))
    configs = plan_configs_v2(plan, CATALOG)
    result = BatchResultV2(plan, configs, ())
    directory = write_result(tmp_path, result)
    manifest = verify_batch_export_v2(directory)
    assert manifest.planned_run_count == len(manifest.missing_or_unexecuted) == 2
    assert all((directory / f"sources/{c.config_id}.json").is_file() for c in configs)


async def test_v2_export_keeps_staging_atomic_on_source_mismatch(tmp_path: Path) -> None:
    result = await run_b1_batch_v2(
        make_v2_plan(),
        environment(FakeInferenceAdapter([FakeReply(completion_text="{}")])),
        InMemoryAttemptLogV2(),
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


async def test_v2_does_not_relabel_legacy_attempts(tmp_path: Path) -> None:
    from test_b1_pilot_runner import one_attempt

    legacy, _, _ = await one_attempt(FakeReply(completion_text="{}"))
    before = legacy.record.model_dump_json()
    with pytest.raises(ArtifactRejectedError):
        write_batch_export_v2(
            tmp_path / "export",
            plan=make_v2_plan(),
            catalog=CATALOG,
            export_id="v2-test",
            created_at=ORIGIN.isoformat(),
            attempts=(legacy,),
        )
    assert legacy.record.model_dump_json() == before
    assert plan_configs(make_plan(), CATALOG)[0].schema_version == "1.0.0"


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
async def test_v2_retry_policy_and_retained_inputs_reject_before_new_dispatch(tamper: str) -> None:
    factors = make_v2_plan().common_factors
    plan = make_v2_plan(
        common_factors=factors.model_copy(
            update={"inference": factors.inference.model_copy(update={"retry": RETRY})}
        )
    )
    config = plan_configs_v2(plan, CATALOG)[0]
    adapter = FakeInferenceAdapter(
        [FakeReply(error=ProviderError(provider_code="down")), FakeReply(completion_text="{}")]
    )
    env = environment(adapter)
    log = InMemoryAttemptLogV2()
    first = await run_b1_attempt_v2(config, env, log)
    parent_id = first.record.run_id
    if tamper == "unknown-parent":
        parent_id = "missing-parent"
    elif tamper == "completed-parent":
        record = first.record.model_copy(
            update={
                "failure_class": None,
                "failure_details": None,
                "execution_status": "completed",
                "terminal_outcome": "final_recommendation",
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
        second = await run_b1_attempt_v2(config, env, log, retry_of_run_id=parent_id)
        parent_id = second.record.run_id
    before = len(adapter.received)
    with pytest.raises((ArtifactRejectedError, BatchPreflightError, ExportIntegrityError)):
        await run_b1_attempt_v2(config, env, log, retry_of_run_id=parent_id)
    assert len(adapter.received) == before


async def test_v2_batch_rejects_nonempty_log_without_new_dispatch() -> None:
    plan = make_v2_plan()
    adapter = FakeInferenceAdapter([FakeReply(completion_text="{}")])
    env = environment(adapter)
    log = InMemoryAttemptLogV2()
    await run_b1_batch_v2(plan, env, log)
    with pytest.raises(BatchPreflightError):
        await run_b1_batch_v2(plan, env, log)
    assert len(adapter.received) == 1


async def test_v2_archive_rejects_recomputed_shared_factor_drift(tmp_path: Path) -> None:
    plan = make_v2_plan(
        instances=(
            PlannedInstance(
                scenario_id=SCENARIO_IDS[0], scenario_version="r1", evidence_variant="clean"
            ),
            PlannedInstance(
                scenario_id=SCENARIO_IDS[0], scenario_version="r1", evidence_variant="duplicate"
            ),
        )
    )
    result = await run_b1_batch_v2(
        plan,
        environment(
            FakeInferenceAdapter([FakeReply(completion_text="{}"), FakeReply(completion_text="{}")])
        ),
        InMemoryAttemptLogV2(),
    )
    directory = write_result(tmp_path, result)
    config = result.configs[1]
    doc = dump_experiment_config_v2(config)
    doc["common_factors"]["evaluation"]["reason"] = "different unresolved factor"
    staged = parse_experiment_config_v2(doc)
    source = result.attempts[1].planned_scenario
    doc["config_hash"] = hash_experiment_config(staged, source).model_dump(mode="json")
    doc["shared_factors_fingerprint"] = hash_shared_factors(staged, source).model_dump(mode="json")
    rewrite(directory, f"configs/{config.config_id}.json", doc)
    attempt = result.attempts[1]
    runpath = f"runs/{attempt.record.run_id}/run-record.json"
    run = json.loads((directory / runpath).read_text("utf-8"))
    run["config_hash"] = doc["config_hash"]
    run["shared_factors_fingerprint"] = doc["shared_factors_fingerprint"]
    rewrite(directory, runpath, run)
    with pytest.raises(ExportIntegrityError, match="shared factor"):
        verify_batch_export_v2(directory)


async def test_v2_config_cell_id_is_checked_before_id_source() -> None:
    config = plan_configs_v2(make_v2_plan(), CATALOG)[0].model_copy(
        update={"config_id": "forged-config-id"}
    )

    def forbidden() -> Any:
        raise AssertionError("must not start")

    env = dataclasses.replace(environment(FakeInferenceAdapter([])), new_id=forbidden)
    with pytest.raises(BatchPreflightError, match="planned cell"):
        await run_b1_attempt_v2(config, env, InMemoryAttemptLogV2())


async def test_v2_source_storage_is_checked_before_envelope_callbacks() -> None:
    history = load_seed_catalog(REPO_SCENARIOS)
    config = plan_configs_v2(make_v2_plan(), history)[0]
    seed = history.find(SCENARIO_IDS[0], "r1")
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
        await run_b1_attempt_v2(
            config,
            dataclasses.replace(environment(adapter), catalog=history),
            InMemoryAttemptLogV2(),
        )
    assert calls == [] and adapter.received == []


@pytest.mark.parametrize("change", ["audit-id", "declared-set-order"])
async def test_v2_retry_preserves_frozen_snapshot_when_semantic_hashes_are_equal(
    change: str,
) -> None:
    history = load_seed_catalog(REPO_SCENARIOS)
    seed = history.find(SCENARIO_IDS[0], "r1")
    assert seed is not None
    base = seed.base
    first = base.events[0]
    evidence = first.evidence_input.model_copy(update={"entity_refs": ("room-a", "room-b")})
    base = base.model_copy(
        update={"events": (first.model_copy(update={"evidence_input": evidence}), *base.events[1:])}
    )
    object.__setattr__(seed, "base", base)
    factors = make_v2_plan().common_factors
    plan = make_v2_plan(
        common_factors=factors.model_copy(
            update={"inference": factors.inference.model_copy(update={"retry": RETRY})}
        )
    )
    config = plan_configs_v2(plan, history)[0]
    adapter = FakeInferenceAdapter([FakeReply(error=ProviderError(provider_code="down"))])
    env = dataclasses.replace(environment(adapter), catalog=history)
    log = InMemoryAttemptLogV2()
    attempt = await run_b1_attempt_v2(config, env, log)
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
    assert plan_configs_v2(plan, history)[0].config_hash == config.config_hash
    with pytest.raises(BatchPreflightError, match="retained frozen source"):
        await run_b1_attempt_v2(config, env, log, retry_of_run_id=attempt.record.run_id)
    assert len(adapter.received) == 1 and len(log.attempts) == 1
