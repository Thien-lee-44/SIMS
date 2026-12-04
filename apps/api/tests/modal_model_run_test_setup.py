"""Provide sample settings for Modal model calls."""

import inspect
import json
from collections.abc import Awaitable, Callable

import httpx
from pydantic import SecretStr

from incident_platform.contracts.baselines import B3
from incident_platform.experiments.inputs.benchmark_hashes import (
    hash_benchmark_comparison_settings,
    hash_benchmark_config,
)
from incident_platform.experiments.inputs.benchmark_plan import BenchmarkPlan
from incident_platform.experiments.inputs.benchmark_settings import ModelBenchmarkRunSettings
from incident_platform.experiments.inputs.model_tool_settings import (
    transport_registry,
)
from incident_platform.inference.fake import FakeReply
from incident_platform.inference.modal_chat import ModalChatAdapter, ModalChatLimits
from incident_platform.inference.model import (
    AdapterResponse,
    GenerationSettings,
    InferenceRequest,
    ModelIdentity,
)
from incident_platform.output.reference_output_context import (
    common_policy_hash,
    parse_common_policy,
)
from incident_platform.output.shared_verifier import NeutralVerifierProfile, verifier_identity
from incident_platform.persistence.roles.shared_verifier_run_records import NeutralRoleProfile
from incident_platform.tools.source_contracts import SOURCE_TOOL_DECLARATIONS

MOCK_MODEL = ModelIdentity(provider="modal", model_id="unsupported-composition-adapter",
                           revision=None, revision_status="unavailable")
MOCK_SETTINGS = GenerationSettings(settings_id="test_model_settings", temperature=0.0,
                                   top_p=None, max_output_tokens=1024, seed=None)
ReplyFactory = Callable[[InferenceRequest], FakeReply | AdapterResponse | Awaitable[FakeReply | AdapterResponse]]


class ModalTestAdapter(ModalChatAdapter):
    """Actual HTTP adapter, scripted HTTP server, truthful unreported provider metadata."""

    def __init__(self, *, reply_factory: ReplyFactory, model: ModelIdentity,
                 fail_first_request: bool = False) -> None:
        self.model = model
        self.requests: list[InferenceRequest] = []
        self.wire_requests: list[dict[str, object]] = []
        self._request_in_progress: InferenceRequest | None = None

        async def respond(sent: httpx.Request) -> httpx.Response:
            request = self._request_in_progress
            assert request is not None
            document = json.loads(sent.content)
            self.wire_requests.append(document)
            assert document["messages"] == [message.model_dump(mode="json") for message in request.messages]
            if fail_first_request and len(self.wire_requests) == 1:
                raise httpx.ConnectError("synthetic transport unavailable", request=sent)
            returned = reply_factory(request)
            reply = await returned if inspect.isawaitable(returned) else returned
            assert isinstance(reply, (FakeReply, AdapterResponse))
            aliases = {tool: f"tool_{index}" for index, tool in enumerate(sorted(SOURCE_TOOL_DECLARATIONS, key=lambda tool: tool.name))}
            calls = [{"id": f"mock-call-{index}", "type": "function", "function": {
                "name": aliases[next(tool for tool in SOURCE_TOOL_DECLARATIONS if tool == proposal.declaration)],
                "arguments": proposal.arguments_json,
            }} for index, proposal in enumerate(reply.tool_requests)]
            # Only scripted content/proposals cross HTTP. FakeReply/AdapterResponse
            # applied settings and usage are deliberately never copied into metadata.
            return httpx.Response(200, json={"object": "chat.completion", "model": model.model_id,
                "choices": [{"index": 0, "finish_reason": "tool_calls" if calls else "stop",
                    "message": {"role": "assistant", "content": reply.completion_text, "tool_calls": calls}}]})

        super().__init__(endpoint_url="https://unsupported-modal-adapter.invalid",
            allowed_endpoint_urls=("https://unsupported-modal-adapter.invalid",),
            api_key=SecretStr("synthetic-adapter-credential"), model=model,
            allowed_resolved_model_ids=(model.model_id,), output_token_field="max_tokens",
            registry=transport_registry(), catalog=SOURCE_TOOL_DECLARATIONS,
            limits=ModalChatLimits(max_request_bytes=1_000_000, max_response_bytes=1_000_000,
                                   max_output_tokens=1024, max_timeout_ms=120_000),
            transport=httpx.MockTransport(respond))
        self.settings = MOCK_SETTINGS.model_copy(update={"settings_id": self.settings_id(MOCK_SETTINGS, SOURCE_TOOL_DECLARATIONS)})

    async def generate(self, request: InferenceRequest) -> AdapterResponse:
        assert self._request_in_progress is None
        self.requests.append(request)
        self._request_in_progress = request
        try:
            return await super().generate(request)
        finally:
            self._request_in_progress = None


def rebind_neutral_profile(profile: NeutralRoleProfile, adapter: ModalTestAdapter) -> NeutralRoleProfile:
    """An adapter with an unsupported record kind for rejection tests."""
    document = profile.model_dump(mode="json")
    verifier = NeutralVerifierProfile.model_validate({**document["verifier"],
        "model": adapter.model.model_dump(mode="json"), "settings": adapter.settings.model_dump(mode="json")})
    document.update(model=adapter.model.model_dump(mode="json"), settings=adapter.settings.model_dump(mode="json"),
                    verifier=verifier.model_dump(mode="json"))
    document["acceptance"]["assessor"] = verifier_identity(verifier).model_dump(mode="json")
    return NeutralRoleProfile.model_validate(document)


def rebind_plan(plan: BenchmarkPlan, adapter: ModalTestAdapter, *, batch_id: str) -> BenchmarkPlan:
    """Build a test plan with valid fields and unsupported claims."""
    configs = []
    for config in plan.configs:
        document = config.model_dump(mode="json")
        document["batch_id"] = batch_id
        common = document["common_factors"]
        common["model"] = adapter.model.model_dump(mode="json")
        common["inference"]["settings"] = adapter.settings.model_dump(mode="json")
        verifier = NeutralVerifierProfile.model_validate({**common["verifier"],
            "model": common["model"], "settings": common["inference"]["settings"]})
        common["verifier"] = verifier.model_dump(mode="json")
        common["acceptance"]["assessor"] = verifier_identity(verifier).model_dump(mode="json")
        common["validator"]["version"] = common_policy_hash(parse_common_policy(common["acceptance"]))
        if config.configuration == B3:
            document["configuration_specific"]["profile"] = rebind_neutral_profile(config.configuration_specific.profile, adapter).model_dump(mode="json")
        candidate = ModelBenchmarkRunSettings.model_validate(document)
        configs.append(ModelBenchmarkRunSettings.model_validate(candidate.model_copy(update={
            "config_hash": hash_benchmark_config(candidate), "comparison_inputs_hash": hash_benchmark_comparison_settings(candidate)})))
    return BenchmarkPlan(policy_version=plan.policy_version, configs=tuple(configs))
