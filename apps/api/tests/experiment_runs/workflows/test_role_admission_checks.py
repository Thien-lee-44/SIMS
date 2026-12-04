"""Check how the fixed workflow starts and completes roles in order."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock

import pytest
import rfc8785
from incident_state_test_data import initial_state
from test_action_trace_runtime import scope
from test_inference_port import make_port, make_request
from workflow_plan_setup import ROOT

from incident_platform.agents.role_settings import get_role_settings
from incident_platform.agents.roles import RoleProfile
from incident_platform.agents.workflow import WORKFLOW_COMPLETED
from incident_platform.common.json_bytes import write_model_json
from incident_platform.contracts.baselines import B3
from incident_platform.experiments.inputs.comparison_profile import make_responses_defaults_template
from incident_platform.experiments.runs.call_history import ModelCallRecord
from incident_platform.experiments.runs.model_calls import CaseModelCalls
from incident_platform.experiments.sources.source_reads import CaseSourceReader
from incident_platform.inference import FakeInferenceAdapter, FakeReply
from incident_platform.output.full_model import StateOutputBasis
from incident_platform.persistence.roles import (
    source_role_history_store,
)
from incident_platform.persistence.roles.role_execution_records import digest
from incident_platform.persistence.roles.role_record_kinds import RoleRecordKind
from incident_platform.persistence.roles.source_role_history_store import (
    ObservedRoleHistory,
    SourceRoleHistoryStore,
)
from incident_platform.persistence.roles.source_role_records import (
    ObservedRoleEvent,
    ObservedRoleExecution,
    ObservedRoleProfile,
    ObservedRoleReserved,
    ObservedRoleRound,
    observed_roles,
)
from incident_platform.persistence.state_store import PostgresStore
from incident_platform.state.binding import bind_incident_state
from incident_platform.tracing.model import INCIDENT_STATE_TRACE_BASIS, StateBasis


async def test_first_role_result_is_saved_before_starting_the_next_role(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = initial_state()
    basis = bind_incident_state(state)
    template = make_responses_defaults_template(ROOT, "gpt-6-luna")
    assert template.single_agent_prompt.instruction_set == "copy-source-findings"
    first, second, *_ = roles = tuple(get_role_settings(role) for role in observed_roles(require_state_binding=True))
    resources = template.common_factors.resources
    profile = ObservedRoleProfile(
        schema_id=RoleRecordKind.COMPARISON_PROFILE,
        config_id="fixed_role_admission", config_hash=digest(b"fixed role admission settings").value, configuration=B3,
        roles=roles, orchestration=template.fixed_policy, max_agent_calls=resources.max_calls,
        run_limits=template.common_factors.acceptance.policy,
    )
    execution = ObservedRoleExecution(
        schema_id=RoleRecordKind.COMPARISON_RUN,
        execution_id="fixed_role_execution", service_id="sample-role-store", trace_id="fixed_role_trace",
        initial_basis=basis, profile=profile, profile_hash=digest(write_model_json(profile)),
    )
    history = ObservedRoleHistory(execution, ())
    call_port = SimpleNamespace(
        _calls=object(), resources=resources, prefix=(), settled=True,
        require_current_sources=lambda _source: None, verify_call_selection=AsyncMock(),
    )
    calls = cast(CaseModelCalls, call_port)
    sources = cast(CaseSourceReader, SimpleNamespace(basis=StateOutputBasis(kind="state", state=basis)))
    store = cast(PostgresStore, SimpleNamespace(engine=object()))
    role_store = SourceRoleHistoryStore(store, service_id="sample-role-store", profile=profile, calls=calls, clock=lambda: "")

    @asynccontextmanager
    async def transaction(_engine: object) -> AsyncIterator[object]:
        yield object()

    async def append(
        _connection: object, loaded: ObservedRoleHistory,
        observation: ObservedRoleReserved | ObservedRoleRound,
    ) -> ObservedRoleHistory:
        nonlocal history
        hash_before = digest(write_model_json(loaded.events[-1])) if loaded.events else digest(write_model_json(execution))
        event = ObservedRoleEvent(
            schema_id=RoleRecordKind.COMPARISON_STEP,
            execution_id=execution.execution_id, sequence=len(loaded.events),
            previous_hash=hash_before, observation=observation,
        )
        history = ObservedRoleHistory(execution, (*loaded.events, event))
        return history

    async def load(*_args: object, **_kwargs: object) -> ObservedRoleHistory:
        return history

    monkeypatch.setattr(source_role_history_store, "write_transaction", transaction)
    monkeypatch.setattr(source_role_history_store, "_current", AsyncMock(return_value=state))
    monkeypatch.setattr(role_store, "_active", AsyncMock(return_value=state))
    monkeypatch.setattr(role_store, "_load", load)
    monkeypatch.setattr(role_store, "_append", append)

    with pytest.raises(ValueError, match="fixed five-role sequence"):
        await role_store.start_role(execution.execution_id, second.role_id)
    assert not history.events

    await role_store.start_role(execution.execution_id, first.role_id)
    raw = rfc8785.dumps({
        "schema_id": "source_run_role_reply", "role_id": first.role_id,
        "role_profile": RoleProfile.CHECK_SOURCES, "basis": basis.model_dump(mode="json"),
        "reason": "No grounded mutation.", "proposals": [], "output": None, "claim_checks": [],
    }).decode()
    request = make_request(call_id="first_fixed_role")
    request = request.model_copy(update={
        "prompt": first.prompt,
        "context": request.context.model_copy(update={
            "run_id": state.run_id, "incident_id": state.incident_id, "trace_id": execution.trace_id,
            "state_version": state.state_version, "role": first.role_id,
        }),
    })
    result = await make_port(FakeInferenceAdapter([FakeReply(completion_text=raw)])).invoke(request)
    assert result.status == WORKFLOW_COMPLETED
    matching = ModelCallRecord(
        request=request, result=result, scope=scope(basis=StateBasis(kind=INCIDENT_STATE_TRACE_BASIS, state=basis)),
    )
    tampered = matching.model_copy(update={
        "request": request.model_copy(update={"prompt": observed_roles()[0].prompt}),
    })
    call_port.prefix = (tampered,)
    with pytest.raises(ValueError, match="role prompt or tools differ"):
        await role_store.consume_response(execution.execution_id, first.role_id, request.call_id, calls=calls, sources=sources)
    assert len(history.events) == 1 and history.reserved_role is not None

    call_port.prefix = (matching,)
    completed = await role_store.consume_response(
        execution.execution_id, first.role_id, request.call_id, calls=calls, sources=sources,
    )
    assert completed.complete and completed.before == completed.after == basis
    assert history.reserved_role is None
    following = await role_store.start_role(execution.execution_id, second.role_id)
    assert following.reserved_role is not None
    assert following.reserved_role.role_id == second.role_id
    assert following.reserved_role.call_offset == 1
