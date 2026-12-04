"""Check B1 on Modal with a fake HTTP transport."""

import json
from functools import partial
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr
from test_raw_evidence_runs import REPO_SCENARIOS

from incident_platform.experiments.runs import modal_evidence_run
from incident_platform.experiments.runs.modal_evidence_run import (
    EXPECTED_CALLS,
    INFERENCE_LIMITS,
    MAX_OUTPUT_TOKENS,
    PROMPT,
    TIMEOUT_MS,
    build_adapter,
    environment_profile,
    modal_call_plan,
)
from incident_platform.experiments.storage.evidence_archive import (
    EVIDENCE_RESULT_KIND,
    check_evidence_run_archive,
)
from incident_platform.experiments.storage.publish_files import load_final_result
from incident_platform.experiments.storage.run_records import SEED_UNSUPPORTED
from incident_platform.inference.modal_chat import ModalChatAdapter


def test_modal_profile_covers_each_case_without_retry_or_seed() -> None:
    adapter, settings, model = build_adapter(
        endpoint_url="http://localhost:20128/v1",
        api_key=SecretStr("synthetic-test-key"),
        model_id="cx/gpt-6-luna",
    )
    plan = modal_call_plan("synthetic-batch", model=model, settings=settings)

    assert len(plan.instances) == EXPECTED_CALLS
    assert len({(item.scenario_id, item.evidence_variant) for item in plan.instances}) == 48
    assert plan.seeds == (None,)
    assert plan.declared_seed_support == SEED_UNSUPPORTED
    assert plan.common_factors.inference.retry.max_attempts == 1
    assert plan.common_factors.inference.retry.retry_on == ()
    assert plan.common_factors.inference.timeout_ms == TIMEOUT_MS
    assert plan.common_factors.inference.limits == INFERENCE_LIMITS
    assert settings.temperature == 0.0
    assert settings.top_p is None
    assert settings.seed is None
    assert settings.max_output_tokens == MAX_OUTPUT_TOKENS
    assert settings.settings_id == adapter.settings_id(settings)
    assert plan.prompt.instruction_set == "assess_evidence_and_list_open_issues"


def test_raw_evidence_prompt_gives_objects_for_open_issues() -> None:
    assert '"conflict_id":"conflict-1"' in PROMPT.system_text
    assert '"propositions":["TEXT","TEXT"]' in PROMPT.system_text
    assert '"missing_information_id":"missing-1"' in PROMPT.system_text
    assert '"question":"TEXT","required_by":"TEXT"' in PROMPT.system_text
    assert "Never put a string directly" in PROMPT.system_text


def test_transport_identity_never_contains_credential() -> None:
    secret = "synthetic-secret-must-not-be-saved"
    adapter, settings, _ = build_adapter(
        endpoint_url="http://localhost:20128/v1",
        api_key=SecretStr(secret),
        model_id="cx/gpt-6-luna",
    )

    assert secret not in json.dumps(adapter.transport_identity(settings))


def test_environment_rejects_model_drift(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODAL_ENDPOINT_URL", "http://localhost:20128/v1")
    monkeypatch.setenv("MODAL_BEARER_TOKEN", "synthetic-secret")
    monkeypatch.setenv("MODAL_MODEL_ID", "different/model")

    with pytest.raises(ValueError, match="saved settings for this run"):
        environment_profile()


async def test_text_only_run_saves_all_calls_and_rejected_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "sample-token-for-fake-http"
    monkeypatch.setenv("MODAL_ENDPOINT_URL", "http://localhost:20128/v1")
    monkeypatch.setenv("MODAL_BEARER_TOKEN", secret)
    monkeypatch.setenv("MODAL_MODEL_ID", "cx/gpt-6-luna")
    replies: dict[str, str] = {}

    def reply(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "http://localhost:20128/v1/chat/completions"
        sent = json.loads(request.content)
        assert request.method == "POST"
        assert sent["max_tokens"] == MAX_OUTPUT_TOKENS
        assert "tools" not in sent
        user = json.loads(sent["messages"][-1]["content"])
        run_id = user["run_id"]
        content = "{}"
        if not replies:
            content = json.dumps({
                "schema_id": "report_output",
                "run_id": run_id, "incident_id": user["incident_id"], "state_version": None,
                "assessment": {
                    "summary": "Review the evidence.",
                    "claims": [{
                        "claim_id": "observation",
                        "statement": "The incident has a report.",
                        "evidence_refs": [{"evidence_id": user["evidence"][0]["evidence_id"]}],
                    }],
                },
                "recommended_decision": "human_handoff",
                "proposed_actions": [], "unresolved_conflicts": [],
                "mandatory_missing_information": [],
                "outcome": {
                    "status": "human_handoff", "reason": "Review is needed.",
                    "operator_decision_requested": "Review the incident evidence.",
                },
            })
        replies[run_id] = content
        return httpx.Response(200, json={
            "object": "chat.completion", "model": "gpt-6-luna",
            "choices": [{
                "index": 0, "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }],
        })

    monkeypatch.setattr(
        modal_evidence_run, "ModalChatAdapter",
        partial(ModalChatAdapter, transport=httpx.MockTransport(reply)),
    )
    output = tmp_path / "run"
    summary = await modal_evidence_run.run_modal_calls(scenarios=REPO_SCENARIOS, output=output)
    bundle = output / "bundle"
    final = load_final_result(bundle, expected_kind=EVIDENCE_RESULT_KIND, expected_entry="manifest.json")
    assert final is not None
    manifest = check_evidence_run_archive(bundle)
    assert summary["recorded_attempts"] == len(manifest.runs) == len(replies) == EXPECTED_CALLS
    assert not manifest.missing_or_unexecuted and summary["bundle_verified"] is True
    assert summary["failure_counts"] == {"invalid_output": EXPECTED_CALLS - 1}
    for name in manifest.runs:
        record = json.loads((bundle / name).read_bytes())
        raw = (bundle / record["artifact_refs"]["raw_output"]).read_text()
        assert raw == replies[record["run_id"]]
        assert record["usage"]["llm_calls"]["value"] == 1
    assert all(secret.encode() not in path.read_bytes() for path in output.rglob("*.json"))
