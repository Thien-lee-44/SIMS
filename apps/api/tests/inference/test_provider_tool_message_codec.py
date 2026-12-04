"""Check the messages and allowed tools supplied to the comparison worker."""

import pytest
from test_inference_port import make_request
from test_transformers_tool_messages import DECLARATIONS, registry

from incident_platform.inference.comparison_worker import ComparisonWorkerMessages
from incident_platform.inference.model import InferenceRequest, Message


def _request() -> InferenceRequest:
    request = make_request()
    return request.model_copy(update={
        "messages": (
            Message(role="system", content="Check the reported evidence."),
            Message(role="user", content='{"raw_evidence":[{"evidence_id": "smoke_report"}]}'),
        ),
        "allowed_tools": DECLARATIONS,
    })


def test_worker_receives_exact_messages_and_only_the_allowed_tools() -> None:
    request = _request()
    codec = ComparisonWorkerMessages(registry(), DECLARATIONS)
    with_tools = codec.payload(request)
    tool_names = {tool["function"]["name"] for tool in with_tools["tools"]}
    assert tool_names == {tool.name for tool in DECLARATIONS}

    without_tools = codec.payload(request.model_copy(update={"allowed_tools": ()}))
    assert without_tools["tools"] == []
    assert with_tools["messages"] == without_tools["messages"] == [
        message.model_dump(mode="json") for message in request.messages
    ]


@pytest.mark.parametrize(("fault", "error", "detail"), [
    ("unknown_tool", ValueError, "needs the installed read-only tools"),
    ("bad_role_order", ValueError, "needs instructions and a user message"),
    ("non_object_input", TypeError, "needs a JSON object"),
])
def test_worker_checks_tools_and_messages_before_dispatch(
    fault: str, error: type[Exception], detail: str
) -> None:
    request = _request()
    if fault == "unknown_tool":
        new_tool = DECLARATIONS[0].model_copy(update={"name": "unlisted_tool"})
        request = request.model_copy(update={"allowed_tools": (new_tool,)})
    elif fault == "bad_role_order":
        request = request.model_copy(update={"messages": request.messages[::-1]})
    else:
        request = request.model_copy(update={
            "messages": (request.messages[0], Message(role="user", content="[]")),
        })
    with pytest.raises(error, match=detail):
        ComparisonWorkerMessages(registry(), DECLARATIONS).payload(request)
