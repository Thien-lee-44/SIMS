"""Actual shared scripted B1/B2/B3 matrix; real PostgreSQL required, never a model."""

from itertools import count

import pytest
from incident_platform.evidence.loader import parse_evidence
from incident_platform.experiments.benchmark_execution import OwnedBenchmarkProducer
from incident_platform.experiments.benchmark_runner import (
    BenchmarkEnvironment,
    RoleInstallation,
)
from incident_platform.experiments.common_runner import CommonAttemptEnvironment
from incident_platform.experiments.owned_tool_sources import SelectedObservationOwner
from incident_platform.experiments.raw_tool_application import (
    RawSopResource,
    RawToolApplication,
)
from incident_platform.experiments.state_tool_application import (
    StateToolApplication,
    StateToolSources,
)
from incident_platform.output.common_acceptance import CommonAcceptanceBinding
from incident_platform.output.common_validator import CommonSources
from incident_platform.persistence.associations import SopResolverIdentity, sop_sources
from incident_platform.persistence.observations import SourceObservationStore
from incident_platform.persistence.store import PostgresStore
from incident_platform.sop.evaluation import (
    hash_sop_evaluation,
    load_sop_evaluation_json,
)
from incident_platform.sop.evaluation_sources import EvaluationInput, EvidenceSourceRef
from incident_platform.sop.raw_sources import RawSourceSelection, RawSourceService
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.terminal import TerminalState
from neutral_matrix_fixtures import MatrixReplies, matrix
from sop_engine_fixtures import setup
from sqlalchemy import text
from test_b1_pilot_runner import environment
from test_common_output3 import raw_setup


async def installed(store):
    plan, _scenario = matrix()
    _, _state, original_selection = setup([])
    raw_fixture, *_ = raw_setup()
    raw_source = raw_fixture.sources
    raw_sop = raw_source.sop_json(raw_fixture.selection.sop)
    assert raw_sop is not None
    await store.retain_source("neutral-matrix-sop", raw_sop)
    resolver = SopResolverIdentity(original_selection.resolver_id, original_selection.resolver_rules_version)
    owned = PostgresStore(store.engine, sop_resolver=resolver)
    observations = SourceObservationStore(store.engine, sop_resolver=resolver, dt_verification=None)
    adapter = MatrixReplies()
    base = environment(adapter)
    sequence = count()
    common = plan.configs[0].common_factors

    class NeverCalled:
        async def assess(self, claims):
            raise AssertionError("only one actual common neutral verifier may assess")

    binding = CommonAcceptanceBinding(common.acceptance, common.acceptance.assessor, NeverCalled(), CommonSources())

    async def selected(current, *, connection=None):
        basis = bind_incident_state(current)
        value = original_selection.model_dump(mode="json")
        value["state"] = basis.model_dump(mode="json")
        # Evidence is read from the independent ingestion owner, never fixture State.
        refs = []
        for ref in current.evidence_refs:
            accepted = await owned.evidence(ref.run_id, ref.evidence_id) if connection is None else None
            if connection is not None:
                from incident_platform.persistence.associations import (
                    state_source_reader,
                )
                reader = await state_source_reader(connection, current, (), resolver)
                raw = reader.evidence_json(EvidenceSourceRef(schema_id="evidence_record", schema_version="2.0.0", run_id=ref.run_id, evidence_id=ref.evidence_id))
                assert raw is not None
                record = parse_evidence(__import__("json").loads(raw))
            else:
                assert accepted is not None
                record = accepted.record
            refs.append(EvidenceSourceRef(schema_id="evidence_record", schema_version=record.schema_version,
                run_id=current.run_id, evidence_id=record.evidence_id).model_dump(mode="json"))
        value["evidence_sources"] = refs
        preliminary = EvaluationInput.model_validate(value)
        reader = await owned.sop_source_reader(preliminary) if connection is None else await sop_sources(connection, current, preliminary, resolver)
        history = reader.history_for(basis)
        for item in value["item_bindings"]:
            if any(m.missing_information_id == item["missing_information_id"] for m in current.mandatory_missing_information):
                from incident_platform.sop.evaluation_sources import RequirementRef
                reference = RequirementRef.model_validate(item["requirement_ref"])
                prior = [load_sop_evaluation_json(raw) for raw in history.for_requirement(reference)]
                matching = [evaluation for evaluation in prior if any(link.missing_information_id == item["missing_information_id"]
                    and link.requirement_ref == reference for link in evaluation.missing_item_links)]
                assert matching
                evaluation = max(matching, key=lambda item: item.input.state.state_version)
                item.update(kind="existing", prior_evaluation={"schema_id": "sop_evaluation", "schema_version": "1.0.0",
                    "evaluation_id": evaluation.evaluation_id, "artifact_hash": hash_sop_evaluation(evaluation).model_dump(mode="json")})
        return StateToolSources(reader, {"sop-main": EvaluationInput.model_validate(value)}, None, {}, lambda _: None)

    def raw(context, evidence, scope):
        return RawToolApplication(scope=scope,
            sop_service=RawSourceService(evidence=evidence, sources=raw_source, contexts=None), context_service=None,
            sop_resources=(RawSopResource("sop-main", RawSourceSelection(scope=scope, sop=raw_fixture.selection.sop,
                step_ids=raw_fixture.selection.step_ids, contexts=())),), dt_resources=(), acceptance=binding,
            new_id=lambda: f"matrix-source-{next(sequence)}")

    async def state(context, session, trace):
        async def source(current, contexts):
            assert not contexts
            return await selected(current)
        return StateToolApplication(session=session, sources=source, acceptance=binding, new_id=base.new_id,
            clock=lambda: base.clock().isoformat(), trace=trace, observations=observations,
            observation_owner=SelectedObservationOwner(observations))

    async def roles(context):
        async def source(connection, current, contexts):
            assert not contexts
            return await selected(current, connection=connection)
        return RoleInstallation(observations, source, "scripted-neutral-role-owner")

    common_env = CommonAttemptEnvironment(base.catalog, lambda: adapter, raw, state, owned,
        base.replay_origin, base.new_id, base.clock, base.monotonic)
    return plan, BenchmarkEnvironment(common_env, roles, observations), adapter


async def test_actual_matched_matrix_archives_original_prefix_tail_and_terminal_state(store, tmp_path):
    plan, environment, adapter = await installed(store)
    producer = OwnedBenchmarkProducer(plan, environment, authority_directory=tmp_path / "authority",
        bundle_directory=tmp_path / "bundles", owner_id="scripted-common-owner")
    result = await producer.execute()
    attempts = result.verified.attempts
    assert [attempt.record.configuration for attempt in attempts] == ["B1", "B2", "B3"]
    assert all(attempt.record.execution_status == "completed" for attempt in attempts)
    assert [attempt.record.usage.llm_calls.value for attempt in attempts] == [3, 3, 6]
    assert [attempt.execution.acceptance.context.counts.agent_call_count for attempt in attempts] == [2, 2, 5]
    assert [attempt.record.usage.retrieval_calls.value for attempt in attempts] == [1, 1, 1]
    assert not attempts[0].terminal_actions and attempts[0].recovery.initial_snapshot_id is None
    for attempt in attempts[1:]:
        action, = attempt.terminal_actions
        assert isinstance(action.outcome.state, TerminalState)
        assert action.outcome.state.active_basis == attempt.execution.acceptance.context.basis.state
        assert action.outcome.state.state_version == action.acceptance_basis.state_version + 1
        assert action.duration_ms.value is not None
    assert len(adapter.received) == 12
    assert sum(request.context.role == "verification" for request in adapter.received) == 3
    restarted = OwnedBenchmarkProducer(plan, environment, authority_directory=tmp_path / "authority",
        bundle_directory=tmp_path / "bundles", owner_id="scripted-common-owner")
    assert (await restarted.execute()).manifest_sha256 == result.manifest_sha256
    assert len(adapter.received) == 12
    async with store.engine.connect() as connection:
        assert (await connection.execute(text("SELECT count(*) FROM terminal_outbox"))).scalar_one() == 2


@pytest.mark.parametrize("configuration", ["B1", "B2", "B3"])
async def test_unknown_initial_provider_publication_never_redispatches(store, tmp_path, configuration):
    plan, environment, adapter = await installed(store)
    plan = plan.model_copy(update={"configs": tuple(config for config in plan.configs if config.configuration == configuration)})
    producer = OwnedBenchmarkProducer(plan, environment, authority_directory=tmp_path / "authority",
        bundle_directory=tmp_path / "bundles", owner_id="scripted-common-owner")
    actual = producer._publish

    async def lost(snapshot):
        await actual(snapshot)
        if snapshot is not None and snapshot.execution is not None and snapshot.execution.call_prefix and snapshot.execution.call_prefix[-1].result is None:
            from incident_platform.persistence import CommitOutcomeUnknown
            raise CommitOutcomeUnknown()
    producer._publish = lost
    from incident_platform.persistence import CommitOutcomeUnknown
    with pytest.raises(CommitOutcomeUnknown):
        await producer.execute()
    from incident_platform.experiments.paired_execution import UncertainExecutionError
    restarted = OwnedBenchmarkProducer(plan, environment, authority_directory=tmp_path / "authority",
        bundle_directory=tmp_path / "bundles", owner_id="scripted-common-owner")
    with pytest.raises(UncertainExecutionError):
        await restarted.execute()
    assert not adapter.received


async def test_source_callback_committed_head_advance_blocks_dispatch(store):
    from incident_platform.experiments.benchmark_roles import BenchmarkRoleProducer
    from incident_platform.persistence.errors import PersistenceError
    from incident_platform.persistence.terminal_commands import _current
    from persistence_fixtures import counter_delta
    from test_neutral_role_adoption import profile_with_fixture
    from test_owned_role_tools_postgresql import installed as installed_roles

    advanced = False

    async def publish(history):
        pass

    def construct(*args, **kwargs):
        factory = kwargs["source_factory"]

        async def source(connection, current, contexts):
            nonlocal advanced
            selected = await factory(connection, current, contexts)
            if not advanced and (await connection.execute(text("SHOW transaction_read_only"))).scalar_one() == "on":
                # commit_delta opens a second real connection while the original
                # callback still holds its read-only repeatable-read snapshot.
                basis = bind_incident_state(current)
                await store.commit_delta(basis, counter_delta(current.state_version,
                    delta_id="external-publication-head", run_id=current.run_id,
                    incident_id=current.incident_id), receipt_id="external-publication-head")
                advanced = True
                visible = await _current(connection, current.run_id, current.incident_id, lock=False)
                assert bind_incident_state(visible) == basis
            return selected

        kwargs["source_factory"] = source
        return BenchmarkRoleProducer(*args, publish_history=publish, **kwargs)

    producer, _owner, adapter, _value, _state, _restart = await installed_roles(
        store, producer_type=construct, profile_factory=profile_with_fixture)
    with pytest.raises(PersistenceError, match="no longer current"):
        await producer.run("execution")
    assert advanced and not adapter.received
    retained = await producer.inspect_structure("execution")
    assert retained.reservation is not None and retained.result is None
    with pytest.raises(PersistenceError):
        await producer.run("execution")
    assert not adapter.received
