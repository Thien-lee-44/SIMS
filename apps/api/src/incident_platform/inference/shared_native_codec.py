"""Explicit installed projections for the new common native transport, not legacy widening."""

import json
from typing import Literal, Self

import rfc8785
from pydantic import JsonValue, model_validator

from incident_platform.contracts.fields import StableId
from incident_platform.contracts.source_snapshot import source_snapshot
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.text import NonBlankText
from incident_platform.inference.local_tool_codec import LocalToolCodec
from incident_platform.inference.model import InferenceRequest, PromptReference, ToolDeclaration
from incident_platform.output.full_model import FullRecord
from incident_platform.output.neutral_verifier import (
    VERIFIER_PROMPT,
    NeutralVerifierInput,
    NeutralVerifierResponse,
    verifier_system_message,
)
from incident_platform.state.binding import StateBinding
from incident_platform.tools.executor import ToolRegistry

CODEC_VERSION = "shared-native-projections-r1"


def _schema_bytes(raw: str) -> bytes:
    value = strict_json_loads(raw)
    if not isinstance(value, dict):
        raise TypeError("exact response schema object required")
    return rfc8785.dumps(value)


class InstalledProjection(FullRecord):
    schema_id: Literal["native_call_projection"]
    schema_version: Literal["1.0.0"]
    projection_id: StableId
    mode: Literal["single_agent", "role", "neutral_verifier"]
    role: StableId | None
    prompt: PromptReference
    system_message: NonBlankText
    allowed_tools: tuple[ToolDeclaration, ...]
    response_schema_json: NonBlankText

    @model_validator(mode="after")
    def _selection(self) -> Self:
        if len({tool.name for tool in self.allowed_tools}) != len(self.allowed_tools):
            raise ValueError("duplicate installed tool selection")
        if not isinstance(strict_json_loads(self.response_schema_json), dict):
            raise TypeError("exact response schema object required")
        if self.mode == "neutral_verifier" and (
            self.role != "verification" or self.prompt != VERIFIER_PROMPT
            or self.system_message != verifier_system_message() or self.allowed_tools
            or _schema_bytes(self.response_schema_json) != rfc8785.dumps(NeutralVerifierResponse.model_json_schema())
        ):
            raise ValueError("neutral verifier projection must use the exact shared instructions")
        if self.mode == "role" and self.role in (None, "verification"):
            raise ValueError("only non-verification roles use State role projections")
        if self.mode == "role":
            marker = "\nResponse JSON Schema: "
            if (marker not in self.system_message
                or _schema_bytes(self.system_message.rsplit(marker, 1)[1]) != _schema_bytes(self.response_schema_json)):
                raise ValueError("role instructions differ from installed response schema")
        if self.mode == "single_agent" and self.role is not None:
            raise ValueError("single-agent projection has no role")
        return self


class SharedNativeCodec(LocalToolCodec):
    """One installed per-call capability, with a separately retained common catalog."""

    def __init__(self, registry: ToolRegistry, catalog: tuple[ToolDeclaration, ...],
                 projection: InstalledProjection) -> None:
        selected = InstalledProjection.model_validate(source_snapshot(projection))
        self._projection = selected
        self._expected = selected.model_dump_json()
        self._catalog_codec = LocalToolCodec(registry, catalog)
        self._catalog_schema = self._catalog_codec.tool_schema_json
        if any(tool not in catalog for tool in selected.allowed_tools):
            raise ValueError("installed projection tools exceed shared catalog")
        super().__init__(registry, selected.allowed_tools)

    def payload(self, request: InferenceRequest) -> dict[str, JsonValue]:
        request = InferenceRequest.model_validate(source_snapshot(request))
        selected = InstalledProjection.model_validate(source_snapshot(self._projection))
        if (selected.model_dump_json() != self._expected
            or self._catalog_codec._resolve() != self._catalog_schema
            or request.allowed_tools != selected.allowed_tools
            or self._resolve() != self.tool_schema_json
            or request.context.role != selected.role or request.prompt != selected.prompt
            or len(request.messages) != 2
            or tuple(message.role for message in request.messages) != ("system", "user")
            or request.messages[0].content != selected.system_message):
            raise ValueError("request differs from installed native projection")
        document = strict_json_loads(request.messages[1].content)
        if not isinstance(document, dict):
            raise TypeError("exact native user projection required")
        if selected.mode == "single_agent":
            if set(document) != {"reasoning_input", "within_run_tool_transcript",
                "semantic_response_contract", "available_sop_steps", "available_raw_findings"}:
                raise ValueError("single-agent projection fields differ")
            if (not isinstance(document["semantic_response_contract"], dict)
                or rfc8785.dumps(document["semantic_response_contract"]) != _schema_bytes(selected.response_schema_json)):
                raise ValueError("single-agent response contract differs")
            return super().payload(request)
        if selected.mode == "role":
            if set(document) != {"projection", "installed_actor", "permitted_delta_operations",
                "source_material", "source_resources", "payload_scope"}:
                raise ValueError("role projection fields differ")
            projection = document["projection"]
            if not isinstance(projection, dict) or not isinstance(projection.get("basis"), dict):
                raise TypeError("actual role State projection required")
            basis = StateBinding.model_validate(source_snapshot(projection["basis"]))
            if (request.context.state_version is None or projection.get("role_id") != selected.role
                or (basis.run_id, basis.incident_id, basis.state_version) != (
                    request.context.run_id, request.context.incident_id, request.context.state_version)):
                raise ValueError("role projection differs from actual request identity")
        else:
            value = NeutralVerifierInput.model_validate(document)
            common_basis = value.context.basis
            version = common_basis.state.state_version if common_basis.kind == "state" else None
            if (request.context.run_id, request.context.incident_id, request.context.state_version) != (
                value.context.run_id, value.context.incident_id, version
            ):
                raise ValueError("neutral verifier projection basis differs")
        # Native role/verifier input is already explicit: no invented prior messages.
        return {"messages": [message.model_dump(mode="json") for message in request.messages],
                "tools": json.loads(self.tool_schema_json)}
