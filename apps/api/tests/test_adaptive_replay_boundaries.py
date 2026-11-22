"""Exact replay boundary negatives from one genuinely produced scripted history."""

from dataclasses import replace

import pytest
from test_owned_adaptive_admission import terminal_setup

from incident_platform.persistence.adaptive_records import (
    AdaptiveAcceptance,
    AdaptiveAdmissionProfile,
    AdaptiveExecution,
    EpisodeObserved,
    RouteAdmitted,
    VerificationEntry,
    VerificationObserved,
    VerificationReserved,
    VerificationStarted,
    replay_adaptive,
)
from incident_platform.persistence.role_execution_records import digest, exact_bytes


async def test_exact_replay_rejects_each_rebound_admission_and_observation(monkeypatch):
    _service, _request, history, _storage, _adapter = await terminal_setup(monkeypatch)
    cases = []
    for index, event in enumerate(history.events):
        item = event.observation
        def add(changed, reason, index=index, event=event):
            cases.append((index, event.model_copy(update={"observation": changed}), reason))
        if isinstance(item, RouteAdmitted):
            add(item.model_copy(update={"before": item.before.model_copy(update={"state_version": 999})}), "original resolved State")
            add(item.model_copy(update={"facts": item.facts.model_copy(update={"derivation_id": "other"})}), "derivation differs")
            add(item.model_copy(update={"remaining_calls": item.remaining_calls + 1}), "remaining global budgets")
            if item.disposition == "episode_pending":
                add(item.model_copy(update={"child_execution_id": None}), "unique bounded child")
                if item.counter_receipt_id is not None:
                    add(item.model_copy(update={"counter_receipt_id": None}), "owns one counter")
                    add(item.model_copy(update={"after": item.before}), "adjacent State")
                else:
                    add(item.model_copy(update={"after": item.after.model_copy(update={"state_version": 999})}), "ordinary admission")
            elif item.disposition == "verification_pending":
                add(item.model_copy(update={"action": "a6"}), "bounded original verification")
            else:
                add(item.model_copy(update={"child_execution_id": "foreign"}), "router stop")
        elif isinstance(item, EpisodeObserved):
            add(item.model_copy(update={"child_execution_id": "foreign"}), "reserved identity/budget")
        elif isinstance(item, VerificationEntry):
            add(item.model_copy(update={"entry": item.entry.model_copy(update={"prefix_provider_calls": 999})}), "exact owned prefix")
        elif isinstance(item, VerificationStarted):
            duplicate = event.model_copy(update={"sequence": index + 1, "previous_hash": digest(exact_bytes(event))})
            with pytest.raises(ValueError, match="original owned acceptance attempt"):
                replay_adaptive(history.execution, (*history.events[:index + 1], duplicate))
        elif isinstance(item, VerificationReserved):
            add(item.model_copy(update={"request": item.request.model_copy(update={"context": item.request.context.model_copy(update={"role": "planning"})})}), "verification reservation")
        elif isinstance(item, VerificationObserved):
            add(item.model_copy(update={"result": item.result.model_copy(update={"call_id": "foreign"})}), "original call")
        elif isinstance(item, AdaptiveAcceptance):
            add(item.model_copy(update={"completed": item.completed.model_copy(update={"final_provider_calls": 999})}), "candidate/context/counts")
            add(item.model_copy(update={"original_acceptance": item.original_acceptance.model_copy(update={"result": item.original_acceptance.result.model_copy(update={"operator_decision_requested": "another decision"})})}), "full acceptance differs")
    assert len(cases) >= 20
    for index, event, reason in cases:
        with pytest.raises(ValueError, match=reason):
            replay_adaptive(history.execution, (*history.events[:index], event))
    with pytest.raises(ValueError, match="gapped or rebound"):
        replay_adaptive(history.execution, (history.events[0].model_copy(update={"sequence": 4}),))
    extra = history.events[-1].model_copy(update={"sequence": len(history.events), "previous_hash": history.last_hash})
    with pytest.raises(ValueError, match="stopped"):
        replay_adaptive(history.execution, (*history.events, extra))
    assert replay_adaptive(history.execution, history.events) == history


async def test_exact_profiles_and_original_material_are_not_authority(monkeypatch):
    from incident_platform.persistence import adaptive_store
    from incident_platform.persistence.adaptive_acceptance import (
        prepare_entry,
        retained_claims,
        source_request,
    )
    from incident_platform.persistence.adaptive_child import child_profile
    from incident_platform.persistence.adaptive_child_records import (
        SingleRoleExecution,
        SingleRoleProfile,
    )
    from incident_platform.persistence.errors import PersistenceError

    service, _request, history, _storage, _adapter = await terminal_setup(monkeypatch)
    original = history.execution.profile.model_dump(mode="json")
    for name, value in (("max_agent_calls", original["episode"]["bounds"]["max_agent_calls"] + 1),
                        ("max_rounds_per_role", original["episode"]["role_execution"]["max_rounds_per_role"] + 1)):
        changed = {**original, "policy": {**original["policy"], name: value}}
        with pytest.raises(ValueError, match="bounds"):
            AdaptiveAdmissionProfile.model_validate(changed)
    document = history.execution.model_dump(mode="json")
    document["profile_hash"]["value"] = "0" * 64
    with pytest.raises(ValueError, match="profile hash"):
        AdaptiveExecution.model_validate(document)
    before = replay_adaptive(history.execution, ())
    route = history.events[0].observation
    profile = child_profile(before, route, route.source_receipt_ids)
    for changes in ({"roles": ()}, {"timeout_ms": profile.limits.max_timeout_ms + 1},
                    {"tool_timeout_ms": profile.tool_limits.max_timeout_ms + 1}):
        with pytest.raises(ValueError):
            SingleRoleProfile.model_validate({**profile.model_dump(mode="json"), **changes})
    child = service.store._child(profile)
    async with adaptive_store.read_transaction(service.store.sources.engine) as connection:
        owned = await child._store.load(connection, route.child_execution_id, lock=False)
        data = owned.execution.model_dump(mode="json")
        data["profile_hash"]["value"] = "0" * 64
        with pytest.raises(ValueError, match="profile hash"):
            SingleRoleExecution.model_validate(data)
        with pytest.raises(PersistenceError, match="route a5|actual a5"):
            await prepare_entry(service.store, connection, before)
    with pytest.raises(PersistenceError, match="original owned verification"):
        source_request(before)
    with pytest.raises(ValueError, match="original acceptance entry"):
        retained_claims(before)
    for material in ('{}', '{"claims": 1}'):
        bad = replace(history, verification=history.verification.model_copy(update={"entry": history.verification.entry.model_copy(update={"source_material": material})}))
        with pytest.raises(TypeError, match="claim material"):
            retained_claims(bad)
    assert exact_bytes(history.completion.original_acceptance) == exact_bytes((await service.store.inspect("adaptive")).completion.original_acceptance)


async def test_retained_tail_checks_actor_request_result_and_original_full_projection(monkeypatch):
    from incident_platform.persistence import adaptive_store
    from incident_platform.persistence.adaptive_acceptance import check_retained_tail
    from incident_platform.persistence.errors import PersistenceError
    from incident_platform.persistence.role_tool_store import _state, _version

    service, _request, history, _storage, _adapter = await terminal_setup(monkeypatch)
    async with adaptive_store.read_transaction(service.store.sources.engine) as connection:
        state = _state(await _version(connection, history.basis))
    check_retained_tail(replace(history, verification=None), state)
    check_retained_tail(replace(history, verification_result=None), state)
    check_retained_tail(replace(history, verification_result=history.verification_result.model_copy(update={"events": ()}), completion=None), state)
    reserved, observed, completion = history.verification_request, history.verification_result, history.completion
    invalid = []
    invalid.append(replace(history, verification_request=reserved.model_copy(update={"request": reserved.request.model_copy(update={"call_id": "other"})})))
    start, finish = observed.events
    invalid.append(replace(history, verification_result=observed.model_copy(update={"events": (start.model_copy(update={"run_id": "other"}), finish)})))
    invalid.append(replace(history, verification_result=observed.model_copy(update={"events": (start, finish.model_copy(update={"details": finish.details.model_copy(update={"status": "failed"})}))})))
    invalid.append(replace(history, completion=completion.model_copy(update={"completed": completion.completed.model_copy(update={"assessment": None})})))
    original = completion.original_acceptance
    invalid.append(replace(history, completion=completion.model_copy(update={"original_acceptance": original.model_copy(update={"result": original.result.model_copy(update={"verification": None})})})))
    invalid.append(replace(history, completion=completion.model_copy(update={"original_acceptance": original.model_copy(update={"result": original.result.model_copy(update={"output": history.verification.entry.candidate})})})))
    command = completion.completed.acceptance
    invalid.append(replace(history, completion=completion.model_copy(update={"completed": completion.completed.model_copy(update={"acceptance": command.model_copy(update={"observation": command.observation.model_copy(update={"judgments": ()})})})})))
    for changed in invalid:
        with pytest.raises(PersistenceError):
            check_retained_tail(changed, state)
    check_retained_tail(history, state)


async def test_actual_supported_neutral_tail_keeps_original_output_and_full_record(monkeypatch):
    import json
    from dataclasses import replace as replace_reply

    from test_neutral_role_adoption import neutral_reply
    from test_owned_adaptive_admission import verification_setup

    store, _storage, adapter, selected = await verification_setup(monkeypatch)
    await store.route("adaptive")
    async def supported(request):
        reply = neutral_reply(request)
        document = json.loads(reply.completion_text)
        for judgment in document["judgments"]:
            judgment["status"] = "supported"
        adapter._replies.append(replace_reply(reply, completion_text=json.dumps(document)))
        return await type(adapter).generate(adapter, request)
    adapter.generate = supported
    completed = await store.run_pending("adaptive")
    original = completed.completion.original_acceptance
    assert original.result.verification is not None
    assert original.result.restored().verification.all_supported
    assert original.result.output == completed.verification.entry.candidate
    assert await store.inspect("adaptive") == completed
    selected["action"] = "finish"
    final = await store.route("adaptive")
    assert final.events[-1].observation.disposition == "terminal_candidate"
    assert len(adapter.received) == 4


async def test_terminal_owner_reads_exact_transaction_header_and_original_request(monkeypatch):
    from copy import deepcopy
    from types import SimpleNamespace

    from incident_platform.persistence import adaptive_store
    from incident_platform.persistence.adaptive_acceptance import source_request
    from incident_platform.persistence.errors import PersistenceError
    from incident_platform.persistence.records import storage_digest

    service, _request, history, storage, adapter = await terminal_setup(monkeypatch)
    owner = service.owner
    command = source_request(history)
    with pytest.raises(PersistenceError, match="original transaction"):
        owner.verify_on(SimpleNamespace(engine=object(), in_transaction=lambda: True), command)
    with pytest.raises(PersistenceError, match="original transaction"):
        owner.verify_on(SimpleNamespace(engine=service.store.sources.engine.sync_engine, in_transaction=lambda: False), command)
    async with adaptive_store.write_transaction(service.store.sources.engine) as connection:
        await connection.run_sync(owner.verify_on, command)
        with pytest.raises(PersistenceError, match="actual completed producer"):
            await connection.run_sync(owner.verify_on, command.model_copy(update={"reason": "other reason"}))
        before = deepcopy(storage.rows)
        for fault in ("missing", "owner", "header_index", "event_index"):
            storage.rows = deepcopy(before)
            headers = storage.rows["role_episode_executions"]
            parent = next(row for row in headers if row["execution_id"] == "adaptive")
            if fault == "missing":
                headers.remove(parent)
            elif fault == "owner":
                parsed = AdaptiveExecution.model_validate_json(parent["document"])
                raw = exact_bytes(parsed.model_copy(update={"owner_id": "foreign"}))
                parent.update(document=raw, storage_sha256=storage_digest(raw))
            elif fault == "header_index":
                parent["run_id"] = "foreign"
            else:
                next(row for row in storage.rows["role_episode_events"] if row["execution_id"] == "adaptive")["sequence"] = 999
            with pytest.raises(PersistenceError):
                await connection.run_sync(owner.verify_on, command)
            with pytest.raises(PersistenceError):
                await service.store._load(connection, "adaptive", lock=False)
        storage.rows = before
        await connection.run_sync(owner.verify_on, command)
    assert len(adapter.received) == 4 and "terminal_commands" not in storage.rows


async def test_terminal_current_material_and_retained_preparation_are_not_substitutable(monkeypatch):
    from incident_platform.persistence.errors import PersistenceError
    from incident_platform.persistence.records import storage_digest
    from incident_platform.persistence.terminal_records import TerminalCommandPreparation
    from incident_platform.persistence.terminal_sources import LoadedTerminalSources

    service, request, _history, storage, adapter = await terminal_setup(monkeypatch)
    original = LoadedTerminalSources.material
    calls = 0
    def changed(loaded, selected):
        nonlocal calls
        calls += 1
        return b"changed current source material" if calls == 2 else original(loaded, selected)
    monkeypatch.setattr(LoadedTerminalSources, "material", changed)
    with pytest.raises(PersistenceError, match="preparation publication"):
        await service.submit(request)
    assert "terminal_commands" not in storage.rows
    monkeypatch.setattr(LoadedTerminalSources, "material", original)
    assert (await service.submit(request)).disposition == "committed"
    row = storage.rows["terminal_preparations"][0]
    preparation = TerminalCommandPreparation.model_validate_json(row["document"])
    raw = exact_bytes(preparation.model_copy(update={"source_material": "substituted material"}))
    row.update(document=raw, storage_sha256=storage_digest(raw))
    with pytest.raises(PersistenceError, match="original preparation differs"):
        await service.submit(request)
    assert len(adapter.received) == 4 and len(storage.rows["terminal_outbox"]) == 1


async def test_owned_replay_requires_actual_counter_route_and_child_join(monkeypatch):
    from copy import deepcopy

    from incident_platform.persistence import adaptive_store
    from incident_platform.persistence.adaptive_records import AdaptiveEvent
    from incident_platform.persistence.errors import PersistenceError
    from incident_platform.persistence.records import storage_digest

    service, _request, history, storage, _adapter = await terminal_setup(monkeypatch)
    store = service.store
    original_rows = deepcopy(storage.rows)
    first = history.events[0]
    original_receipt = store._state._receipt
    async def missing(connection, receipt_id):
        return None
    monkeypatch.setattr(store._state, "_receipt", missing)
    with pytest.raises(PersistenceError, match="admission counter"):
        await store.inspect("adaptive")
    monkeypatch.setattr(store._state, "_receipt", original_receipt)
    # An actual child can exist while its parent acknowledgement is pending.
    storage.rows["role_episode_events"] = [row for row in storage.rows["role_episode_events"]
        if row["execution_id"] != "adaptive" or row["sequence"] == 0]
    pending = await store.inspect("adaptive")
    assert pending.pending is not None
    parent = next(row for row in storage.rows["role_episode_events"] if row["execution_id"] == "adaptive")
    item = first.observation
    facts = item.facts.model_copy(update={"retrieval_needed": "false"})
    changed = first.model_copy(update={"observation": item.model_copy(update={"facts": facts})})
    raw = exact_bytes(changed)
    parent.update(document=raw, storage_sha256=storage_digest(raw))
    with pytest.raises(PersistenceError, match="original policy"):
        await store.inspect("adaptive")
    storage.rows = deepcopy(original_rows)
    # A changed original planning child reference cannot substitute an equal-looking payload.
    rows = storage.rows["role_episode_events"]
    entry = next(row for row in rows if row["execution_id"] == "adaptive" and
        isinstance(AdaptiveEvent.model_validate_json(row["document"]).observation, VerificationEntry))
    observed = AdaptiveEvent.model_validate_json(entry["document"])
    changed = observed.model_copy(update={"observation": observed.observation.model_copy(update={"planning_child_id": "foreign"})})
    # Stop at that valid prefix so no unrelated successor hash fails first.
    storage.rows["role_episode_events"] = [row for row in rows if row["execution_id"] != "adaptive" or row["sequence"] <= entry["sequence"]]
    raw = exact_bytes(changed)
    entry.update(document=raw, storage_sha256=storage_digest(raw))
    with pytest.raises(PersistenceError, match="planning child scope"):
        await store.inspect("adaptive")
    storage.rows = original_rows
    async with adaptive_store.read_transaction(store.sources.engine) as connection:
        assert await store._load(connection, "adaptive", lock=False) == history


async def test_adaptive_installation_start_idempotency_and_scope_guards(monkeypatch):
    from test_owned_adaptive_admission import installed

    from incident_platform.persistence import adaptive_store
    from incident_platform.persistence.errors import PersistenceError

    store, storage, _value, adapter, _children = await installed(monkeypatch)
    original = await store.inspect("adaptive")
    args = ("adaptive", original.basis.run_id, original.basis.incident_id, "parent-trace")
    assert await store.start(*args) == original
    assert await store.resolve("adaptive") == original
    with pytest.raises(ValueError, match="trace differs"):
        await store.start(*args[:3], "foreign-trace")
    with pytest.raises(ValueError, match="duplicate source"):
        await store.start(*args, source_receipt_ids=("same", "same"))
    with pytest.raises(PersistenceError, match="original execution scope"):
        await store.start(*args, source_receipt_ids=("different",))
    with pytest.raises(PersistenceError, match="actual owned adaptive"):
        await store.inspect("not-installed")
    provider = adapter.provider
    adapter._provider = "foreign"
    with pytest.raises(PersistenceError, match="resources differ"):
        store.check()
    adapter._provider = provider
    async with adaptive_store.write_transaction(store.sources.engine) as connection:
        with pytest.raises(PersistenceError, match="original active State"):
            await store.active(connection, original.basis.model_copy(update={"state_version": 999}))
    await store.route("adaptive")
    with pytest.raises(PersistenceError, match="zero-episode"):
        await store.start("new-owner-execution", *args[1:])
    assert not adapter.received and storage.state.routing_metadata.retrieval_count == 1
