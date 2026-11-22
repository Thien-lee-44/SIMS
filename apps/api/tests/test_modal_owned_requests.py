"""Mock HTTP codec checks on genuine owned requests; no Modal profile or model activation."""

import json
from dataclasses import replace

import httpx
import pytest
from pydantic import SecretStr

from incident_platform.experiments.benchmark_execution import OwnedBenchmarkProducer
from incident_platform.experiments.benchmark_plan import FrozenBenchmarkPlan
from incident_platform.experiments.local_common_profile import DECLARATIONS, transport_registry
from incident_platform.inference.modal_chat import ModalChatAdapter, ModalChatLimits
from incident_platform.inference.model import GenerationSettings, ModelIdentity


async def owned_requests(arm, monkeypatch, tmp_path):
    if arm == "B4":
        from test_owned_adaptive_workflow import sourceful

        workflow, _snapshot, _storage, adapter = await sourceful(monkeypatch)
        result = await workflow.run("workflow")
        assert result.disposition == "assessed_terminal"
        assert result.assessed.disposition == "committed"
        assert len(adapter.received) == 4
        assert await workflow.recover("workflow") == result
        return tuple(adapter.received)

    from neutral_matrix_fixtures import matrix
    from neutral_role_benchmark_probe import installed as roles_installed
    from neutral_terminal_probe import installed as state_installed
    from test_neutral_benchmark import NeutralEngineeringReplies, raw_environment

    matrix_plan, _ = matrix()
    if arm == "B3":
        plan, environment, adapter, *_ = roles_installed(monkeypatch)
    else:
        config = next(config for config in matrix_plan.configs if config.configuration == arm)
        plan = FrozenBenchmarkPlan(policy_version=matrix_plan.policy_version, configs=(config,))
        if arm == "B2":
            _, environment, adapter, *_ = state_installed(monkeypatch)
        else:
            adapter = NeutralEngineeringReplies()
            environment, _ = raw_environment(config, adapter)
    environment = replace(environment, common=replace(environment.common, adapter_factory=lambda: adapter))
    owner = OwnedBenchmarkProducer(plan, environment, authority_directory=tmp_path / "authority",
        bundle_directory=tmp_path / "bundles", owner_id="scripted-common-owner")
    result = await owner.execute()
    attempt, = result.verified.attempts
    assert attempt.record.execution_status == "completed", attempt.record.failure_details
    assert (await owner.inspect()).manifest_sha256 == result.manifest_sha256
    assert len(adapter.received) == (6 if arm == "B3" else 3)
    return tuple(adapter.received)


@pytest.mark.parametrize("arm", ["B1", "B2", "B3", "B4"])
async def test_stateless_modal_preserves_actual_owned_envelopes_and_one_settings_identity(
    arm, monkeypatch, tmp_path,
):
    originals = await owned_requests(arm, monkeypatch, tmp_path)
    before = tuple(request.model_dump_json() for request in originals)
    wire_requests = []

    def respond(request: httpx.Request) -> httpx.Response:
        document = json.loads(request.content)
        wire_requests.append(document)
        tools = document.get("tools", [])
        # Explicit synthetic replies test only transport mapping. No proposed
        # tool executes and this response is never fed back into owned acceptance.
        message = {"role": "assistant", "content": "Mock transport response only."}
        if tools:
            message = {"role": "assistant", "content": None, "tool_calls": [{
                "id": "mock-original-call-id", "type": "function", "function": {
                    "name": tools[0]["function"]["name"], "arguments": '{"resource_id":"sop-main"}',
                },
            }]}
        return httpx.Response(200, json={"object": "chat.completion", "model": "mock-model",
            "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if tools else "stop"}]})

    model = ModelIdentity(provider="modal", model_id="mock-model", revision=None,
                          revision_status="provider_managed")
    adapter = ModalChatAdapter(
        endpoint_url="https://fixture.invalid", allowed_endpoint_urls=("https://fixture.invalid",),
        api_key=SecretStr("mock-credential"), model=model, output_token_field="max_tokens",
        allowed_resolved_model_ids=(model.model_id,),
        registry=transport_registry(), catalog=DECLARATIONS,
        limits=ModalChatLimits(max_request_bytes=1_000_000, max_response_bytes=100_000,
                               max_output_tokens=1024, max_timeout_ms=120_000),
        transport=httpx.MockTransport(respond),
    )
    settings = GenerationSettings(settings_version="mock-unfrozen", temperature=0.0,
                                  top_p=None, max_output_tokens=1024, seed=None)
    version = adapter.settings_version(settings, DECLARATIONS)
    settings = settings.model_copy(update={"settings_version": version})
    for original in originals:
        assert adapter.settings_version(settings, original.allowed_tools) == version
        # This deliberately detached codec probe does not mutate any frozen
        # config, original provider record, source, prompt or State/role context.
        request = original.model_copy(update={"model": model, "settings": settings})
        assert adapter.input_size(request) >= request.input_size()
        result = await adapter.generate(request)
        wire = wire_requests[-1]
        assert wire["messages"] == [message.model_dump(mode="json") for message in original.messages]
        assert len(wire["messages"]) == 2
        assert wire["stream"] is wire["store"] is False and wire["n"] == 1
        assert wire["max_tokens"] == 1024
        assert len(wire.get("tools", [])) == len(original.allowed_tools)
        assert all(tool["function"]["parameters"]["type"] == "object" for tool in wire.get("tools", []))
        assert len(result.tool_requests) == int(bool(original.allowed_tools))
        if result.tool_requests:
            assert result.tool_requests[0].name in {tool.name for tool in original.allowed_tools}
            assert result.tool_requests[0].arguments_json == '{"resource_id":"sop-main"}'
        assert request.context == original.context and request.prompt == original.prompt
        assert result.resolved_model.revision is None
        assert result.resolved_model.revision_status == "unavailable"
        for measurement in (result.usage.input_tokens, result.usage.output_tokens, result.usage.provider_latency_ms):
            assert measurement.value is None and measurement.reason == "not-reported-by-provider"
    assert tuple(request.model_dump_json() for request in originals) == before
    assert len(wire_requests) == len(originals)
    verifier, = [request for request in originals if request.context.role == "verification"]
    assert verifier.allowed_tools == ()
    if arm == "B1":
        assert all(request.context.state_version is None for request in originals)
    else:
        assert all(request.context.state_version is not None for request in originals)
    if arm in ("B1", "B2"):
        continuation = json.loads(originals[1].messages[1].content)
        assert continuation["within_run_tool_transcript"]
        if arm == "B2":
            assert continuation["within_run_tool_transcript"][0]["application_update"]
