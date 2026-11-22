"""B3 owned journal role progression on versioned OpenAI prompts, without provider or DB I/O."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock

import pytest
import rfc8785
from observed_native_fixtures import ROOT
from state_fixtures import initial_state
from test_action_trace_runtime import scope
from test_inference_port import make_port, make_request

from incident_platform.experiments.dev30_profile import openai_defaults_template
from incident_platform.experiments.dev30_source_observations import Dev30ObservedSources
from incident_platform.experiments.observed_call_integration import OwnedObservedCalls
from incident_platform.experiments.owned_common_calls import PendingCallCapture
from incident_platform.experiments.role_configuration import freeze_role
from incident_platform.inference import FakeInferenceAdapter, FakeReply
from incident_platform.output.full_model import StateOutputBasis
from incident_platform.persistence import observed_role_journal
from incident_platform.persistence.observed_role_journal import ObservedRoleHistory, ObservedRoleJournal
from incident_platform.persistence.observed_role_records import (
    OBSERVED_ROLE_VERSION,
    ObservedRoleEvent,
    ObservedRoleExecution,
    ObservedRoleProfile,
    ObservedRoleReserved,
    ObservedRoleRound,
    observed_roles,
)
from incident_platform.persistence.role_execution_records import digest, exact_bytes
from incident_platform.persistence.store import PostgresStore
from incident_platform.state.binding import bind_incident_state
from incident_platform.tracing.model import StateBasis


async def test_fresh_r6_owned_journal_consumes_first_role_then_reserves_second(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = initial_state()
    basis = bind_incident_state(state)
    template = openai_defaults_template(ROOT, "gpt-6-luna")
    assert template.single_agent_prompt.prompt_version == "openai-defaults-r10"
    first, second, *_ = roles = tuple(freeze_role(role) for role in observed_roles(contract_r5=True))
    resources = template.common_factors.resources
    profile = ObservedRoleProfile(
        schema_id="owned_role_episode_profile", schema_version="5.0.0",
        config_id="fresh-b3-r6", config_hash=digest(b"synthetic r6 config").value, configuration="B3",
        roles=roles, orchestration=template.fixed_policy, max_agent_calls=resources.max_calls,
        bounds=template.common_factors.acceptance.policy,
    )
    execution = ObservedRoleExecution(
        schema_id="owned_role_episode_execution", schema_version="5.0.0",
        execution_id="r6-execution", owner_id="fixture-owner", trace_id="r6-trace",
        initial_basis=basis, profile=profile, profile_hash=digest(exact_bytes(profile)),
    )
    history = ObservedRoleHistory(execution, ())
    call_port = SimpleNamespace(
        _calls=object(), resources=resources, prefix=(), settled=True,
        require_source_owner=lambda _source: None, verify_call_selection=AsyncMock(),
    )
    calls = cast(OwnedObservedCalls, call_port)
    sources = cast(Dev30ObservedSources, SimpleNamespace(basis=StateOutputBasis(kind="state", state=basis)))
    store = cast(PostgresStore, SimpleNamespace(engine=object()))
    journal = ObservedRoleJournal(store, owner_id="fixture-owner", profile=profile, calls=calls, clock=lambda: "")

    @asynccontextmanager
    async def transaction(_engine: object) -> AsyncIterator[object]:
        yield object()

    async def append(
        _connection: object, loaded: ObservedRoleHistory,
        observation: ObservedRoleReserved | ObservedRoleRound,
    ) -> ObservedRoleHistory:
        nonlocal history
        hash_before = digest(exact_bytes(loaded.events[-1])) if loaded.events else digest(exact_bytes(execution))
        event = ObservedRoleEvent(
            schema_id="owned_role_episode_event", schema_version="5.0.0",
            execution_id=execution.execution_id, sequence=len(loaded.events),
            previous_hash=hash_before, observation=observation,
        )
        history = ObservedRoleHistory(execution, (*loaded.events, event))
        return history

    async def load(*_args: object, **_kwargs: object) -> ObservedRoleHistory:
        return history

    monkeypatch.setattr(observed_role_journal, "write_transaction", transaction)
    monkeypatch.setattr(observed_role_journal, "_current", AsyncMock(return_value=state))
    monkeypatch.setattr(journal, "_active", AsyncMock(return_value=state))
    monkeypatch.setattr(journal, "_load", load)
    monkeypatch.setattr(journal, "_append", append)

    await journal.start_role(execution.execution_id, first.role_id)
    raw = rfc8785.dumps({
        "schema_id": "role_response", "schema_version": "3.0.0", "role_id": first.role_id,
        "role_version": OBSERVED_ROLE_VERSION, "basis": basis.model_dump(mode="json"),
        "reason": "No grounded mutation.", "proposals": [], "output": None, "judgments": [],
    }).decode()
    request = make_request(call_id="first-r6-role")
    request = request.model_copy(update={
        "prompt": first.prompt,
        "context": request.context.model_copy(update={
            "run_id": state.run_id, "incident_id": state.incident_id, "trace_id": execution.trace_id,
            "state_version": state.state_version, "role": first.role_id,
        }),
    })
    result = await make_port(FakeInferenceAdapter([FakeReply(completion_text=raw)])).invoke(request)
    assert result.status == "completed"
    matching = PendingCallCapture(
        request=request, result=result, scope=scope(basis=StateBasis(kind="incident_state", state=basis)),
    )
    tampered = matching.model_copy(update={
        "request": request.model_copy(update={"prompt": observed_roles()[0].prompt}),
    })
    call_port.prefix = (tampered,)
    with pytest.raises(ValueError, match="actual role prompt/tools differ"):
        await journal.consume_response(execution.execution_id, first.role_id, request.call_id, calls=calls, sources=sources)
    assert len(history.events) == 1 and history.pending_role is not None

    call_port.prefix = (matching,)
    completed = await journal.consume_response(
        execution.execution_id, first.role_id, request.call_id, calls=calls, sources=sources,
    )
    assert completed.complete and completed.before == completed.after == basis
    assert history.pending_role is None
    following = await journal.start_role(execution.execution_id, second.role_id)
    assert following.pending_role is not None
    assert following.pending_role.role_id == second.role_id
    assert following.pending_role.call_offset == 1
