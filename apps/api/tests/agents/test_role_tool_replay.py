"""Replay work stays linear without changing original history or response checks."""

import json
from copy import deepcopy

import pytest
from test_fixed_role_execution import installed
from test_fixed_workflow import response
from test_role_archive_import import neutral_reply, profile
from test_role_tool_commands import installed_tools

from incident_platform.common.json_bytes import write_model_json
from incident_platform.contracts.strict_json import InvalidJsonError
from incident_platform.inference.fake import FakeReply
from incident_platform.persistence.roles import role_tool_history
from incident_platform.persistence.roles.fixed_roles_shared_verifier import (
    build_neutral_role_runner,
)
from incident_platform.persistence.roles.role_episode_records import ResponseConsumed
from incident_platform.persistence.roles.role_execution_records import digest
from incident_platform.state.binding import StateHashRef


@pytest.mark.parametrize("family", ["tool", "five", "neutral"])
async def test_replay_hashes_each_original_event_once_and_keeps_history(
    monkeypatch: pytest.MonkeyPatch, family: str,
) -> None:
    if family == "tool":
        producer, storage, read_setup, adapter = await installed_tools(monkeypatch)
        for ordinal in range(4):
            await producer.admit_next("execution")
            current = deepcopy(read_setup)
            current.state = storage.state.model_dump(mode="json")
            adapter._replies.append(FakeReply(completion_text=json.dumps(response(ordinal, current))))
            call = await producer.invoke("execution")
            await producer.consume("execution", call.call_id, f"consume-{ordinal}")
        history = await producer.inspect("execution")
        replay = role_tool_history.replay_tool_episodes
    else:
        if family == "neutral":
            producer, _storage, _test_setup, adapter = await installed(monkeypatch, profile=profile(),
                producer_type=build_neutral_role_runner, reply_factory=neutral_reply)
            replay = role_tool_history.replay_neutral_roles
        else:
            producer, _storage, _test_setup, adapter = await installed(monkeypatch)
            replay = role_tool_history.replay_five_roles
        history = await producer.run("execution")

    hashed: list[bytes] = []

    def record_digest(document: bytes) -> StateHashRef:
        hashed.append(document)
        return digest(document)

    monkeypatch.setattr(role_tool_history, "digest", record_digest)
    # Check progressively larger consumed prefixes, not a wall-clock threshold.
    lengths = {index + 1 for index, event in enumerate(history.events)
               if isinstance(event.observation, ResponseConsumed)} | {len(history.events)}
    original_calls = len(adapter.received)
    for length in sorted(lengths):
        prefix = history.events[:length]
        expected_bytes = [write_model_json(history.execution), *(write_model_json(event) for event in prefix)]
        hashed.clear()
        restored = replay(history.execution, prefix)
        assert hashed == expected_bytes
        assert restored.events == prefix
        assert restored.last_hash == digest(expected_bytes[-1])
        if isinstance(prefix[-1].observation, ResponseConsumed):
            before = replay(history.execution, prefix[:-1])
            assert restored.response() == before.response()
        if length == len(history.events):
            assert restored == history
    assert len(adapter.received) == original_calls


async def test_malformed_original_response_cannot_be_consumed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    producer, storage, _test_setup, adapter = await installed_tools(monkeypatch)
    await producer.admit_next("execution")
    adapter._replies.append(FakeReply(completion_text="not-json"))
    call = await producer.invoke("execution")
    before = await producer.inspect("execution")
    with pytest.raises(InvalidJsonError):
        await producer.consume("execution", call.call_id, "cannot-consume")
    assert await producer.inspect("execution") == before
    assert not storage.receipts
    assert len(adapter.received) == 1
