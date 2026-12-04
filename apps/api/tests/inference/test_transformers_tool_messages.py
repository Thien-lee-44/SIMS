"""Check how the transport formats tool messages using fixed test replies."""

import json
from dataclasses import replace

import pytest
from pydantic import BaseModel
from test_inference_port import make_request

from incident_platform.contracts.source_operations import (
    DIGITAL_TWIN_SOURCE_TOOL,
    SOP_CHECK_TOOL,
    SOP_MISSING_FACTS_TOOL,
)
from incident_platform.inference.model import Message, RunContext, SourceToolKind, ToolDeclaration
from incident_platform.inference.transformers_tool_messages import TransformersToolCodec
from incident_platform.tools.executor import ToolRegistry
from incident_platform.tools.source_contracts import source_tool_definition


async def forbidden(context: RunContext, arguments: BaseModel) -> object:
    raise AssertionError("the codec cannot execute a tool")


DECLARATIONS = tuple(
    ToolDeclaration(name=name, source_kind=SourceToolKind.INCIDENT)
    for name in (
        DIGITAL_TWIN_SOURCE_TOOL,
        SOP_CHECK_TOOL,
        SOP_MISSING_FACTS_TOOL,
    )
)


def registry() -> ToolRegistry:
    return ToolRegistry(source_tool_definition(d.name, forbidden) for d in DECLARATIONS)


def request(transcript=()):
    return make_request(tools=DECLARATIONS).model_copy(
        update={
            "messages": (
                Message(role="system", content="Read only actual inputs."),
                Message(
                    role="user",
                    content=json.dumps(
                        {
                            "within_run_tool_transcript": list(transcript),
                            "reasoning_input": {"evidence": []},
                        }
                    ),
                ),
            )
        }
    )


def entry():
    return {
        "call_id": "call-1",
        "ordinal": 0,
        "tool": {
            "name": SOP_CHECK_TOOL,
            "source_kind": SourceToolKind.INCIDENT,
            "arguments_json": '{"resource_id":"sop-main"}',
        },
        "status": "succeeded",
        "result": {"observed": "unknown"},
        "error_code": None,
        "application_update": {"original_basis": "n", "refresh_basis": "n+1"},
    }


def test_tool_follow_up_keeps_original_messages_and_matches_the_schema():
    codec = TransformersToolCodec(registry(), DECLARATIONS)
    req = request([entry()])
    output = codec.payload(req)
    assert output["messages"][0] == req.messages[0].model_dump()
    original = json.loads(req.messages[1].content)
    relocated = original.pop("within_run_tool_transcript")
    assert relocated == [entry()]
    assert json.loads(output["messages"][1]["content"]) == original
    assert json.loads(req.messages[1].content)["within_run_tool_transcript"] == relocated
    assert output["tools"][1]["function"]["parameters"]["properties"]["resource_id"]
    assert output["messages"][2]["tool_calls"][0]["function"] == {
        "name": SOP_CHECK_TOOL,
        "arguments": {"resource_id": "sop-main"},
    }
    assert json.loads(output["messages"][3]["content"]) == entry()
    assert len(codec.payload(request())["messages"]) == 2  # No hidden carryover.


@pytest.mark.parametrize(
    "text",
    [
        '<tool_call>{"name":"source.sop.evaluate","arguments":{"resource_id":"sop-main"}}</tool_call>',
        '\n<tool_call>\n{"name":"source.sop.evaluate","arguments":{"resource_id":"sop-main"}}\n</tool_call>\n',
    ],
)
def test_one_native_frame_resolves_the_installed_source_kind(text):
    proposed = TransformersToolCodec(registry(), DECLARATIONS).proposals(text)
    assert len(proposed) == 1
    assert proposed[0].source_kind is SourceToolKind.INCIDENT
    assert json.loads(proposed[0].arguments_json) == {"resource_id": "sop-main"}


@pytest.mark.parametrize(
    "text",
    [
        "```json\n{}\n```",
        "{}",
        "<tool_call>{}</tool_call>",
        '<tool_call>{"name":"unknown","arguments":{}}</tool_call>',
        '<tool_call>{"name":"source.sop.evaluate","arguments":[]}</tool_call>',
        '<tool_call>{"name":"source.sop.evaluate","arguments":{},"extra":1}</tool_call>',
        '<tool_call>{"name":"source.sop.evaluate","arguments":{"a":1,"a":2}}</tool_call>',
        '<tool_call>{"name":"source.sop.evaluate","arguments":{"a":NaN}}</tool_call>',
        '<tool_call>{"name":"source.sop.evaluate","arguments":{}}</tool_call>\nExplanation',
        '<tool_call>{"name":"source.sop.evaluate","arguments":{}}</tool_call>' * 2,
        '<tool_call>{"name":"source.sop.evaluate","arguments":{}}',
    ],
)
def test_non_native_invalid_or_multiple_frames_never_execute(text):
    assert TransformersToolCodec(registry(), DECLARATIONS).proposals(text) == ()


@pytest.mark.parametrize(
    "change", ["duplicate", "ordinal", "tool", "extra", "arguments", "too-many"]
)
def test_transcript_cannot_change_installed_selection_or_identity(change):
    row = entry()
    if change == "ordinal":
        row["ordinal"] = True
    if change == "tool":
        row["tool"]["source_kind"] = SourceToolKind.CASE
    if change == "extra":
        row["unsaved"] = "unsafe"
    if change == "arguments":
        row["tool"]["arguments_json"] = "[]"
    rows = [row] * (3 if change == "too-many" else 2 if change == "duplicate" else 1)
    with pytest.raises((ValueError, TypeError)):
        TransformersToolCodec(registry(), DECLARATIONS).payload(request(rows))


def test_schema_drift_and_request_allowlist_are_rejected():
    installed = registry()
    codec = TransformersToolCodec(installed, DECLARATIONS)
    with pytest.raises(ValueError, match="schemas"):
        codec.payload(request().model_copy(update={"allowed_tools": ()}))
    installed._definitions[DECLARATIONS[0].key] = replace(
        installed.resolve(DECLARATIONS[0]), effects="not-read-only"
    )
    with pytest.raises(ValueError, match="read-only"):
        codec.payload(request())


def test_multiple_error_continuations_relocate_every_field_without_loss():
    first = entry()
    second = {
        **entry(),
        "call_id": "call-2",
        "status": "failed",
        "result": None,
        "error_code": "TIMEOUT",
    }
    second.pop("application_update")
    req = request([first, second])
    before = req.model_dump_json()
    payload = TransformersToolCodec(registry(), DECLARATIONS).payload(req)
    original = json.loads(req.messages[1].content)
    original.pop("within_run_tool_transcript")
    assert json.loads(payload["messages"][1]["content"]) == original
    assert [json.loads(payload["messages"][i]["content"]) for i in (3, 5)] == [first, second]
    assert len(payload["messages"]) == 6
    assert req.model_dump_json() == before


@pytest.mark.parametrize("state_version", [None, 4])
def test_original_request_roundtrip_reconstructs_effective_native_bytes(state_version):
    from incident_platform.inference.model import InferenceRequest

    first = entry()
    first["result"] = {"text": "  Khói phòng — λ\n\t", "boolean": True, "number": 1}
    req = request([first])
    req = req.model_copy(
        update={"context": req.context.model_copy(update={"state_version": state_version})}
    )
    archived = req.model_dump_json().encode()
    codec = TransformersToolCodec(registry(), DECLARATIONS)
    rendered = json.dumps(codec.payload(req), ensure_ascii=False).encode()
    import rfc8785

    restored = InferenceRequest.model_validate_json(rfc8785.dumps(json.loads(archived)))
    other_codec = TransformersToolCodec(registry(), DECLARATIONS)
    assert json.dumps(other_codec.payload(restored), ensure_ascii=False).encode() == rendered
    assert req.model_dump_json().encode() == archived
    assert json.loads(other_codec.payload(restored)["messages"][3]["content"]) == first


def test_tool_request_setup_rejects_duplicate_tools_and_wrong_message_shape():
    with pytest.raises(ValueError, match="unique"):
        TransformersToolCodec(registry(), (DECLARATIONS[0], DECLARATIONS[0]))
    codec = TransformersToolCodec(registry(), DECLARATIONS)
    with pytest.raises(ValueError, match="a system message followed by a user message"):
        codec.payload(
            request().model_copy(update={"messages": (Message(role="user", content="{}"),)})
        )
    with pytest.raises(TypeError, match="include a list of tool calls"):
        codec.payload(
            request().model_copy(
                update={
                    "messages": (
                        Message(role="system", content="s"),
                        Message(role="user", content="{}"),
                    )
                }
            )
        )
