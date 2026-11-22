"""Unsupported Modal/legacy-verifier composition probes, never activation profiles.

Only these tests deliberately combine the legacy shared-native verifier discriminator
with MockTransport to observe its exact rejection. No accepted contract is changed.
"""

import inspect
import json
from collections.abc import Awaitable, Callable

import httpx
from pydantic import SecretStr

from incident_platform.experiments.benchmark_config import ExperimentConfigV6
from incident_platform.experiments.benchmark_config_identity import config_hash_v6, shared_hash_v6
from incident_platform.experiments.benchmark_plan import FrozenBenchmarkPlan
from incident_platform.experiments.local_common_profile import DECLARATIONS, transport_registry
from incident_platform.inference.fake import FakeReply
from incident_platform.inference.modal_chat import ModalChatAdapter, ModalChatLimits
from incident_platform.inference.model import (
    AdapterResponse,
    GenerationSettings,
    InferenceRequest,
    ModelIdentity,
)
from incident_platform.output.common_context import common_policy_version, parse_common_policy
from incident_platform.output.neutral_verifier import NeutralVerifierProfile, verifier_identity
from incident_platform.persistence.neutral_role_records import NeutralRoleProfile

MOCK_MODEL = ModelIdentity(provider="modal", model_id="unsupported-composition-probe",
                           revision=None, revision_status="unavailable")
MOCK_SETTINGS = GenerationSettings(settings_version="unfrozen-test-only", temperature=0.0,
                                   top_p=None, max_output_tokens=1024, seed=None)
ReplyFactory = Callable[[InferenceRequest], FakeReply | AdapterResponse | Awaitable[FakeReply | AdapterResponse]]


class ModalProbe(ModalChatAdapter):
    """Actual HTTP adapter, scripted HTTP server, truthful unreported provider metadata."""

    def __init__(self, *, reply_factory: ReplyFactory, model: ModelIdentity,
                 fail_first_request: bool = False) -> None:
        self.model = model
        self.requests: list[InferenceRequest] = []
        self.wire_requests: list[dict[str, object]] = []
        self._pending: InferenceRequest | None = None

        async def respond(sent: httpx.Request) -> httpx.Response:
            request = self._pending
            assert request is not None
            document = json.loads(sent.content)
            self.wire_requests.append(document)
            assert document["messages"] == [message.model_dump(mode="json") for message in request.messages]
            if fail_first_request and len(self.wire_requests) == 1:
                raise httpx.ConnectError("synthetic transport unavailable", request=sent)
            returned = reply_factory(request)
            reply = await returned if inspect.isawaitable(returned) else returned
            assert isinstance(reply, (FakeReply, AdapterResponse))
            aliases = {tool: f"tool_{index}" for index, tool in enumerate(sorted(DECLARATIONS, key=lambda tool: (tool.name, tool.version)))}
            calls = [{"id": f"mock-call-{index}", "type": "function", "function": {
                "name": aliases[next(tool for tool in DECLARATIONS if (tool.name, tool.version) == (proposal.name, proposal.version))],
                "arguments": proposal.arguments_json,
            }} for index, proposal in enumerate(reply.tool_requests)]
            # Only scripted content/proposals cross HTTP. FakeReply/AdapterResponse
            # applied settings and usage are deliberately never copied into metadata.
            return httpx.Response(200, json={"object": "chat.completion", "model": model.model_id,
                "choices": [{"index": 0, "finish_reason": "tool_calls" if calls else "stop",
                    "message": {"role": "assistant", "content": reply.completion_text, "tool_calls": calls}}]})

        super().__init__(endpoint_url="https://unsupported-modal-probe.invalid",
            allowed_endpoint_urls=("https://unsupported-modal-probe.invalid",),
            api_key=SecretStr("synthetic-probe-credential"), model=model,
            allowed_resolved_model_ids=(model.model_id,), output_token_field="max_tokens",
            registry=transport_registry(), catalog=DECLARATIONS,
            limits=ModalChatLimits(max_request_bytes=1_000_000, max_response_bytes=1_000_000,
                                   max_output_tokens=1024, max_timeout_ms=120_000),
            transport=httpx.MockTransport(respond))
        self.settings = MOCK_SETTINGS.model_copy(update={"settings_version": self.settings_version(MOCK_SETTINGS, DECLARATIONS)})

    async def generate(self, request: InferenceRequest) -> AdapterResponse:
        assert self._pending is None
        self.requests.append(request)
        self._pending = request
        try:
            return await super().generate(request)
        finally:
            self._pending = None


def rebind_neutral_profile(profile: NeutralRoleProfile, probe: ModalProbe) -> NeutralRoleProfile:
    """Negative probe only: preserve legacy discriminator and demonstrate parser rejection."""
    document = profile.model_dump(mode="json")
    verifier = NeutralVerifierProfile.model_validate({**document["verifier"],
        "model": probe.model.model_dump(mode="json"), "settings": probe.settings.model_dump(mode="json")})
    document.update(model=probe.model.model_dump(mode="json"), settings=probe.settings.model_dump(mode="json"),
                    verifier=verifier.model_dump(mode="json"))
    document["acceptance"]["assessor"] = verifier_identity(verifier).model_dump(mode="json")
    return NeutralRoleProfile.model_validate(document)


def rebind_plan(plan: FrozenBenchmarkPlan, probe: ModalProbe, *, batch_id: str) -> FrozenBenchmarkPlan:
    """Schema-valid but semantically unsupported fixture, not an approved Modal plan."""
    configs = []
    for config in plan.configs:
        document = config.model_dump(mode="json")
        document["batch_id"] = batch_id
        common = document["common_factors"]
        common["model"] = probe.model.model_dump(mode="json")
        common["inference"]["settings"] = probe.settings.model_dump(mode="json")
        verifier = NeutralVerifierProfile.model_validate({**common["verifier"],
            "model": common["model"], "settings": common["inference"]["settings"]})
        common["verifier"] = verifier.model_dump(mode="json")
        common["acceptance"]["assessor"] = verifier_identity(verifier).model_dump(mode="json")
        common["validator"]["version"] = common_policy_version(parse_common_policy(common["acceptance"]))
        if config.configuration == "B3":
            document["configuration_specific"]["profile"] = rebind_neutral_profile(config.configuration_specific.profile, probe).model_dump(mode="json")
        candidate = ExperimentConfigV6.model_validate(document)
        configs.append(ExperimentConfigV6.model_validate(candidate.model_copy(update={
            "config_hash": config_hash_v6(candidate), "shared_factors_fingerprint": shared_hash_v6(candidate)})))
    return FrozenBenchmarkPlan(policy_version=plan.policy_version, configs=tuple(configs))
