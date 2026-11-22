"""Pinned Qwen transport over explicit config5 tool I/O, never conversation memory."""

import json
from collections.abc import Mapping

from pydantic import JsonValue

from incident_platform.contracts.strict_json import InvalidJsonError, strict_json_loads
from incident_platform.inference.model import InferenceRequest, ToolDeclaration, ToolRequest
from incident_platform.tools.executor import ToolRegistry

CODEC_VERSION = "qwen-native-common-tools-r1"


class LocalToolCodec:
    """Snapshot installed schemas; request content cannot install a tool or version."""

    def __init__(self, registry: ToolRegistry, declarations: tuple[ToolDeclaration, ...]) -> None:
        self._registry = registry
        self._declarations = tuple(
            ToolDeclaration.model_validate(d.model_dump()) for d in declarations
        )
        if len({d.name for d in declarations}) != len(declarations):
            raise ValueError("tool names must be unique")
        self._schemas = self._resolve()

    @property
    def tool_schema_json(self) -> str:
        """Exact installed readonly schema bytes represented as immutable UTF-8 text."""
        return self._schemas

    def _resolve(self) -> str:
        tools = []
        for declaration in self._declarations:
            definition = self._registry.resolve(declaration)
            if definition is None or definition.effects != "read-only":
                raise ValueError("local tools require installed read-only definitions")
            schema = definition.input_type.model_json_schema(mode="validation")
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": declaration.name,
                        "description": f"{declaration.name} version {declaration.version}",
                        "parameters": schema,
                    },
                }
            )
        return json.dumps(tools, ensure_ascii=False, sort_keys=True, allow_nan=False)

    def payload(self, request: InferenceRequest) -> dict[str, JsonValue]:
        if request.allowed_tools != self._declarations or self._resolve() != self._schemas:
            raise ValueError("installed local tool schemas differ")
        messages: list[JsonValue] = [m.model_dump(mode="json") for m in request.messages]
        # Relocate only the explicit transcript into native messages, exactly once.
        # The independently retained InferenceRequest remains unchanged.
        if len(request.messages) != 2 or tuple(m.role for m in request.messages) != (
            "system",
            "user",
        ):
            raise ValueError("common tool transport requires the exact two-message projection")
        document = strict_json_loads(request.messages[1].content)
        if not isinstance(document, dict) or not isinstance(
            document.get("within_run_tool_transcript"), list
        ):
            raise TypeError("common tool transcript is required")
        transcript = document.pop("within_run_tool_transcript")
        messages[1] = {
            "role": "user",
            "content": json.dumps(
                document, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
            ),
        }
        if len(transcript) > 2:
            raise ValueError("local transcript bound exceeded")
        seen: set[tuple[str, int]] = set()
        for entry in transcript:
            if not isinstance(entry, dict) or set(entry) not in (
                {"call_id", "ordinal", "tool", "status", "result", "error_code"},
                {
                    "call_id",
                    "ordinal",
                    "tool",
                    "status",
                    "result",
                    "error_code",
                    "application_update",
                },
            ):
                raise ValueError("invalid retained tool transcript")
            call_id, ordinal = entry["call_id"], entry["ordinal"]
            if (
                not isinstance(call_id, str)
                or not call_id
                or type(ordinal) is not int
                or ordinal != 0
            ):
                raise ValueError("invalid retained tool identity")
            identity = (call_id, ordinal)
            if identity in seen:
                raise ValueError("duplicate retained tool identity")
            seen.add(identity)
            proposal = ToolRequest.model_validate(entry["tool"])
            declaration = ToolDeclaration(name=proposal.name, version=proposal.version)
            if declaration not in self._declarations:
                raise ValueError("transcript tool is outside installed profile")
            arguments = strict_json_loads(proposal.arguments_json)
            if not isinstance(arguments, dict):
                raise TypeError("native tool arguments must be an object")
            messages.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {"name": proposal.name, "arguments": arguments},
                        }
                    ],
                }
            )
            # Include failures and original-basis/refresh distinctions verbatim.
            messages.append(
                {
                    "role": "tool",
                    "content": json.dumps(
                        entry,
                        ensure_ascii=False,
                        sort_keys=True,
                        allow_nan=False,
                        separators=(",", ":"),
                    ),
                }
            )
        return {"messages": messages, "tools": json.loads(self._schemas)}

    def proposals(self, completion: str) -> tuple[ToolRequest, ...]:
        """Only one complete native frame is executable. All other bytes stay output.

        Returning no proposal is not repair: the original completion goes to the
        unchanged semantic-payload validator and remains in the attempt archive.
        """
        value = completion.strip()
        if not value.startswith("<tool_call>") or not value.endswith("</tool_call>"):
            return ()
        try:
            content = strict_json_loads(value[len("<tool_call>") : -len("</tool_call>")])
        except (InvalidJsonError, ValueError, TypeError):
            return ()
        if not isinstance(content, Mapping) or set(content) != {"name", "arguments"}:
            return ()
        if not isinstance(content["arguments"], dict):
            return ()
        declaration = next((d for d in self._declarations if d.name == content["name"]), None)
        if declaration is None:
            return ()
        return (
            ToolRequest(
                name=declaration.name,
                version=declaration.version,
                arguments_json=json.dumps(content["arguments"], ensure_ascii=False),
            ),
        )
