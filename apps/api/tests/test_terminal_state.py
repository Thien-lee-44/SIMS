"""Pure lifecycle proposals and replay; no authenticated commands or DB claims."""

import json
from dataclasses import replace

import pytest
from full_output_fixtures import CurrentEvaluations, fixture
from pydantic import ValidationError
from state_fixtures import fire_history, initial_state
from test_common_output3 import Assessor, policy
from test_full_output_acceptance import SyntheticAssessor

from incident_platform.contracts.envelope import EnvelopeError
from incident_platform.output.common_acceptance import CommonAcceptanceBinding
from incident_platform.output.common_context import CommonOutputContext
from incident_platform.output.common_validator import CommonSources
from incident_platform.output.policy import AcceptancePolicyBundle
from incident_platform.output.terminal import (
    TerminalAssessment,
    TerminalOutput2Binding,
    canonical_terminal_assessment,
    prepare_output2_terminal,
    prepare_output3_terminal,
)
from incident_platform.state.binding import bind_incident_state, parse_state_binding
from incident_platform.state.loader import load_incident_state_json, parse_incident_state
from incident_platform.state.terminal import (
    OperatorAudit,
    TerminalDelta,
    bind_terminal_state,
    canonical_terminal_record,
    load_terminal_delta,
    load_terminal_state,
    terminal_hash,
)
from incident_platform.state.terminal_transition import apply_terminal_delta, replay_lifecycle


def full_binding(value, assessor=None):
    bundle = AcceptancePolicyBundle(
        schema_id="acceptance_policy_bundle",
        schema_version="1.0.0",
        validator_version="full-output-validator-r1",
        output_schema_version="2.0.0",
        policy=value.context.policy,
        assessor=policy().assessor,
        assessor_timeout_ms=1000,
        handoff_decision_requested=value.context.handoff_decision_requested,
    )
    return TerminalOutput2Binding(
        bundle,
        bundle.assessor,
        assessor or SyntheticAssessor(),
        value.sources,
        evaluations=CurrentEvaluations(value),
    )


def terminal_delta(state, decision):
    return TerminalDelta(
        schema_id="state_delta",
        schema_version="2.0.0",
        delta_id="finalize-1",
        run_id=state.run_id,
        incident_id=state.incident_id,
        from_state_version=state.state_version,
        to_state_version=state.state_version + 1,
        before=bind_incident_state(state),
        actor={"kind": "service", "actor_id": "synthetic-terminal-controller", "role": None},
        cause="Synthetic terminal proposal only.",
        created_at="2026-10-25T07:00:00.000Z",
        transition_rules_version="terminal-state-transition-r1",
        change={"operation": "finalize_incident", "decision": decision},
    )


async def prepared(version=2, status="supported", mutation=None):
    value = fixture()
    if mutation is not None:
        mutation(value)
    state = parse_incident_state(value.state)
    if version == 2:
        assessor = SyntheticAssessor() if status == "supported" else Assessor(status)
        result = await prepare_output2_terminal(
            value.output,
            state,
            value.context,
            binding=full_binding(value, assessor),
            assessment_id="assessment-1",
            decision_id="decision-1",
            reason="Synthetic terminal proposal only.",
        )
    else:
        value.output.update(schema_version="3.0.0", raw_source_findings=[])
        bundle = policy()
        context = CommonOutputContext(
            schema_id="output_acceptance_context",
            schema_version="1.0.0",
            **value.context.model_dump(exclude={"policy", "handoff_decision_requested"}),
            bundle=bundle,
        )
        binding = CommonAcceptanceBinding(
            bundle,
            bundle.assessor,
            Assessor(status),
            CommonSources(
                state_sources=value.sources, state_evaluation_owner=CurrentEvaluations(value)
            ),
        )
        result = await prepare_output3_terminal(
            value.output,
            state,
            context,
            binding=binding,
            assessment_id="assessment-1",
            decision_id="decision-1",
            reason="Synthetic terminal proposal only.",
        )
    return value, state, result


@pytest.mark.asyncio
@pytest.mark.parametrize("version", [2, 3])
@pytest.mark.parametrize("status", ["supported", "unsupported", "uncertain"])
async def test_real_shared_acceptance_prepares_exact_historical_terminal(version, status):
    _, state, result = await prepared(version, status)
    assert result.decision is not None and result.assessment is not None
    expected = "accepted_recommendation" if status == "supported" else "human_handoff"
    assert result.decision.outcome == expected
    assert result.assessment.observation.context.basis.state == bind_incident_state(state)
    if status != "supported":
        assert result.assessment.observation.output is None and result.decision.unverified_claim_ids
    delta = terminal_delta(state, result.decision)
    terminal = apply_terminal_delta(state, delta)
    assert terminal.state_version == state.state_version + 1
    assert terminal.active_basis == result.decision.basis == bind_incident_state(state)
    assert load_terminal_state(canonical_terminal_record(terminal)) == terminal
    assert load_terminal_delta(canonical_terminal_record(delta)) == delta
    assert (
        TerminalAssessment.model_validate_json(canonical_terminal_assessment(result.assessment))
        == result.assessment
    )
    with pytest.raises((EnvelopeError, ValidationError)):
        load_incident_state_json(canonical_terminal_record(terminal))
    with pytest.raises((EnvelopeError, ValidationError)):
        parse_state_binding(bind_terminal_state(terminal))


@pytest.mark.asyncio
@pytest.mark.parametrize("version", [2, 3])
@pytest.mark.parametrize("decision", ["request_information", "invalid"])
async def test_nonterminal_and_invalid_candidates_never_finalize(version, decision):
    def mutation(value):
        if decision == "invalid":
            value.output["proposed_actions"][0]["sop_refs"] = []
        else:
            from test_full_output_validation import valid_case

            replacement = valid_case("retained_missing")
            value.output, value.context, value.state, value.sources = (
                replacement.output,
                replacement.context,
                replacement.state,
                replacement.sources,
            )

    _, _, result = await prepared(version, mutation=mutation)
    assert result.result.outcome == (
        "rejected" if decision == "invalid" else "information_required"
    )
    assert result.assessment is result.decision is None


@pytest.mark.asyncio
@pytest.mark.parametrize("decision", ["accept", "reject", "revise"])
async def test_operator_audit_never_overwrites_original_acceptance(decision):
    _, state, result = await prepared()
    original = apply_terminal_delta(state, terminal_delta(state, result.decision))
    audit = OperatorAudit(
        schema_id="terminal_operator_audit",
        schema_version="1.0.0",
        audit_id="audit-1",
        before=bind_terminal_state(original),
        terminal_decision_id=original.terminal.decision_id,
        actor_id="synthetic-operator",
        authorization_id="synthetic-installed-authorization",
        authorization_source="synthetic-authorization-owner",
        authorization_policy_version="r1",
        decision=decision,
        reason="Synthetic historical audit only.",
        created_at="2026-10-25T07:01:00.000Z",
        proposed_revision=None
        if decision != "revise"
        else {
            "schema_id": "structured_output",
            "schema_version": "2.0.0",
            "artifact_hash": terminal_hash(original),
        },
    )
    delta = TerminalDelta(
        schema_id="state_delta",
        schema_version="2.0.0",
        delta_id="operator-1",
        run_id=state.run_id,
        incident_id=state.incident_id,
        from_state_version=original.state_version,
        to_state_version=original.state_version + 1,
        before=bind_terminal_state(original),
        actor={"kind": "operator", "actor_id": audit.actor_id, "role": None},
        cause=audit.reason,
        created_at=audit.created_at,
        transition_rules_version="terminal-state-transition-r1",
        change={"operation": "record_operator_decision", "audit": audit},
    )
    after = apply_terminal_delta(original, delta)
    assert after.terminal == original.terminal and after.active_basis == original.active_basis
    assert after.operator_audits[0].artifact_hash == terminal_hash(audit)
    assert after.state_version == original.state_version + 1
    with pytest.raises(ValueError):
        apply_terminal_delta(after, delta)
    wrong_audit = audit.model_copy(update={"terminal_decision_id": "different-original-decision"})
    wrong_delta = delta.model_copy(
        update={"change": delta.change.model_copy(update={"audit": wrong_audit})}
    )
    with pytest.raises(ValueError, match="different original terminal decision"):
        apply_terminal_delta(original, wrong_delta)
    for bad in (
        audit.model_copy(update={"proposed_revision": None})
        if decision == "revise"
        else audit.model_copy(update={"decision": "revise"}),
        audit.model_copy(update={"authorization_source": ""}),
    ):
        with pytest.raises(ValidationError):
            OperatorAudit.model_validate(bad)


@pytest.mark.asyncio
async def test_mixed_replay_preserves_complete_legacy_prefix():
    from incident_platform.state import replay_state_deltas
    from incident_platform.state.terminal import AssessmentReference, TerminalDecision

    root, prefix = initial_state(), fire_history()
    active = replay_state_deltas(root, prefix).state
    # Pure replay uses an explicitly synthetic historical decision reference; it
    # does not pretend this inspected claim is a fresh acceptance/commit receipt.
    reference = AssessmentReference(
        schema_id="terminal_assessment",
        schema_version="1.0.0",
        assessment_id="historical-synthetic-assessment",
        artifact_hash={
            "value": "a" * 64,
            "hash_algorithm": "sha-256",
            "canonicalization_id": "plan04-jcs-rfc8785-v1",
        },
    )
    decision = TerminalDecision(
        decision_id="historical-decision",
        basis=bind_incident_state(active),
        outcome="human_handoff",
        reason="Historical reconstruction only.",
        assessment=reference,
        unresolved_conflict_ids=tuple(
            c.conflict_id for c in active.conflicts if c.status == "unresolved"
        ),
        mandatory_missing_information_ids=tuple(
            m.missing_information_id for m in active.mandatory_missing_information
        ),
        unverified_claim_ids=(),
    )
    delta = terminal_delta(active, decision)
    expected = apply_terminal_delta(active, delta)
    assert replay_lifecycle(root, [*prefix, delta]) == expected
    assert replay_lifecycle(root, prefix) == active
    assert replay_lifecycle(active, [delta]) == expected  # Explicit caller-owned retained root.
    for bad in (
        [*prefix, delta, delta],
        [*prefix[:-1], delta],
        [*reversed(prefix), delta],
        [
            *prefix,
            delta,
            prefix[-1].model_copy(
                update={
                    "delta_id": "after-terminal",
                    "from_state_version": expected.state_version,
                    "to_state_version": expected.state_version + 1,
                }
            ),
        ],
    ):
        with pytest.raises(ValueError):
            replay_lifecycle(root, bad)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mutation",
    [
        "scope",
        "basis",
        "version",
        "audit_count",
        "decision_basis",
        "unsupported",
        "missing",
        "extra",
    ],
)
async def test_terminal_records_reject_rebinding_or_unchecked_mutation(mutation):
    _, active, result = await prepared()
    delta = terminal_delta(active, result.decision)
    terminal = apply_terminal_delta(active, delta)
    document = terminal.model_dump(mode="json")
    if mutation == "scope":
        document["run_id"] = "other-run"
    elif mutation == "basis":
        document["active_basis"]["schema_version"] = "2.0.0"
    elif mutation == "version":
        document["schema_version"] = "2.1.0"
    elif mutation == "audit_count":
        document["state_version"] += 1
    elif mutation == "decision_basis":
        document["terminal"]["basis"]["state_version"] += 1
    elif mutation == "unsupported":
        document["terminal"]["unverified_claim_ids"] = ["unsupported-claim"]
    elif mutation == "missing":
        del document["terminal"]["assessment"]
    else:
        document["active"] = True
    with pytest.raises((EnvelopeError, ValidationError)):
        load_terminal_state(json.dumps(document))
    with pytest.raises(ValueError):
        apply_terminal_delta(terminal, delta)


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["scope", "actor", "revision", "basis", "rules", "adjacent"])
async def test_terminal_delta_rejects_forged_or_stale_envelope(operation):
    _, active, result = await prepared()
    delta = terminal_delta(active, result.decision)
    doc = delta.model_dump(mode="json")
    if operation == "scope":
        doc["incident_id"] = "other"
    elif operation == "actor":
        doc["actor"]["kind"] = "agent"
    elif operation == "revision":
        doc["change"]["decision"]["outcome"] = "failed"
    elif operation == "basis":
        doc["change"]["decision"]["basis"]["state_hash"]["value"] = "b" * 64
    elif operation == "rules":
        doc["transition_rules_version"] = "terminal-state-transition-r2"
    else:
        doc["to_state_version"] += 1
    with pytest.raises((EnvelopeError, ValidationError)):
        TerminalDelta.model_validate(doc)


@pytest.mark.asyncio
async def test_original_and_terminal_hashes_remain_distinct_and_exact():
    from incident_platform.state import canonical_incident_state_bytes, hash_incident_state

    _, active, result = await prepared(status="uncertain")
    original = canonical_incident_state_bytes(active)
    terminal = apply_terminal_delta(active, terminal_delta(active, result.decision))
    assert bind_terminal_state(terminal).state_hash.value != hash_incident_state(active).value
    reversed_ids = terminal.model_copy(
        update={
            "terminal": terminal.terminal.model_copy(
                update={
                    "unverified_claim_ids": tuple(reversed(terminal.terminal.unverified_claim_ids))
                }
            )
        }
    )
    assert terminal_hash(reversed_ids) == terminal_hash(terminal)
    assert canonical_incident_state_bytes(active) == original
    assert terminal.active_basis.state_hash.value == hash_incident_state(active).value


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode", ["failure", "cancel", "timeout", "source_drift", "caller_mutation", "empty_judgments"]
)
async def test_output2_supervision_never_promotes_failure(mode):
    import asyncio

    value = fixture()
    active = parse_incident_state(value.state)

    class ChangedAssessor(Assessor):
        async def assess(self, claims):
            if mode == "failure":
                raise RuntimeError("PRIVATE injected dependency error")
            if mode == "cancel":
                raise asyncio.CancelledError()
            if mode == "timeout":
                await asyncio.Event().wait()
            if mode == "source_drift":
                value.sources.sops.clear()
            if mode == "caller_mutation":
                value.output["run_id"] = "another-run"
                object.__setattr__(value.context.policy, "max_agent_calls", 999)
            if mode == "empty_judgments":
                return []
            return await super().assess(claims)

    installed = full_binding(value, ChangedAssessor())
    if mode == "timeout":
        installed = replace(
            installed, bundle=installed.bundle.model_copy(update={"assessor_timeout_ms": 10})
        )

    async def invoke():
        return await prepare_output2_terminal(
            value.output,
            active,
            value.context,
            binding=installed,
            assessment_id="assessment-1",
            decision_id="decision-1",
            reason="Synthetic supervision.",
        )

    if mode == "cancel":
        with pytest.raises(asyncio.CancelledError):
            await invoke()
    else:
        result = await invoke()
        if mode == "caller_mutation":
            assert result.decision.outcome == "accepted_recommendation"
            assert result.decision.basis == bind_incident_state(active)
        elif mode == "empty_judgments":
            assert result.decision.outcome == "human_handoff"
            assert set(result.decision.unverified_claim_ids) == {
                "assessment-summary",
                "claim-assessment",
                "claim-action",
            }
        else:
            assert (
                result.result.outcome == "failed" and result.decision is result.assessment is None
            )


@pytest.mark.asyncio
async def test_cancelled_supervisor_never_publishes_late_assessor_result():
    import asyncio

    value = fixture()
    entered, cancelled, release, finished = (asyncio.Event() for _ in range(4))

    class LateAssessor(Assessor):
        async def assess(self, claims):
            entered.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                cancelled.set()
                await release.wait()
            try:
                return await super().assess(claims)
            finally:
                finished.set()

    task = asyncio.create_task(
        prepare_output2_terminal(
            value.output,
            parse_incident_state(value.state),
            value.context,
            binding=full_binding(value, LateAssessor()),
            assessment_id="cancelled-assessment",
            decision_id="cancelled-decision",
            reason="Synthetic cancellation.",
        )
    )
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await cancelled.wait()
    release.set()
    await finished.wait()
    assert task.cancelled()


@pytest.mark.asyncio
@pytest.mark.parametrize("version", [2, 3])
async def test_source_callback_selector_mutation_cannot_rebind_terminal_basis(version):
    value = fixture()
    original_context = value.context.model_dump(mode="json")
    owner = CurrentEvaluations(value)
    original_load = owner.load

    def changing(reference):
        raw = original_load(reference)
        object.__setattr__(reference.artifact_hash, "value", "f" * 64)
        return raw

    owner.load = changing
    active = parse_incident_state(value.state)
    if version == 2:
        result = await prepare_output2_terminal(
            value.output,
            active,
            value.context,
            binding=replace(full_binding(value), evaluations=owner),
            assessment_id="callback-assessment",
            decision_id="callback-decision",
            reason="Synthetic callback isolation.",
        )
    else:
        value.output.update(schema_version="3.0.0", raw_source_findings=[])
        bundle = policy()
        context = CommonOutputContext(
            schema_id="output_acceptance_context",
            schema_version="1.0.0",
            **value.context.model_dump(exclude={"policy", "handoff_decision_requested"}),
            bundle=bundle,
        )
        binding = CommonAcceptanceBinding(
            bundle,
            bundle.assessor,
            Assessor(),
            CommonSources(state_sources=value.sources, state_evaluation_owner=owner),
        )
        result = await prepare_output3_terminal(
            value.output,
            active,
            context,
            binding=binding,
            assessment_id="callback-assessment",
            decision_id="callback-decision",
            reason="Synthetic callback isolation.",
        )
    assert value.context.model_dump(mode="json") == original_context
    if result.decision is not None:
        assert (
            result.assessment.observation.context.sop_evaluations == value.context.sop_evaluations
        )
        assert result.decision.basis == bind_incident_state(active)
    else:
        assert result.result.outcome in {"failed", "rejected"}


@pytest.mark.asyncio
async def test_output3_owner_replacement_during_assessment_cannot_publish_terminal():
    value = fixture()
    value.output.update(schema_version="3.0.0", raw_source_findings=[])
    bundle = policy()
    sources = CommonSources(
        state_sources=value.sources, state_evaluation_owner=CurrentEvaluations(value)
    )

    class MutatingAssessor(Assessor):
        async def assess(self, claims):
            object.__setattr__(sources, "state_evaluation_owner", CurrentEvaluations(value))
            return await super().assess(claims)

    context = CommonOutputContext(
        schema_id="output_acceptance_context",
        schema_version="1.0.0",
        **value.context.model_dump(exclude={"policy", "handoff_decision_requested"}),
        bundle=bundle,
    )
    result = await prepare_output3_terminal(
        value.output,
        parse_incident_state(value.state),
        context,
        binding=CommonAcceptanceBinding(bundle, bundle.assessor, MutatingAssessor(), sources),
        assessment_id="drift-assessment",
        decision_id="drift-decision",
        reason="Synthetic owner drift.",
    )
    assert result.result.outcome == "failed" and result.assessment is result.decision is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case", ["state_binding", "context_policy", "assessor_identity", "role_assessor"]
)
async def test_live_preparation_rejects_wrong_installation_before_effects(case):
    value = fixture()
    binding = full_binding(value)
    state, context = parse_incident_state(value.state), value.context
    if case == "state_binding":
        state = state.model_copy(update={"state_version": state.state_version + 1})
    elif case == "context_policy":
        context = context.model_copy(
            update={"policy": context.policy.model_copy(update={"max_agent_calls": 99})}
        )
    elif case == "assessor_identity":
        binding = replace(
            binding,
            assessor_identity=binding.assessor_identity.model_copy(
                update={"implementation_version": "wrong"}
            ),
        )
    else:
        binding = replace(
            binding,
            bundle=binding.bundle.model_copy(
                update={
                    "assessor": binding.bundle.assessor.model_copy(
                        update={"kind": "verification_role"}
                    )
                }
            ),
        )
    with pytest.raises(ValueError):
        await prepare_output2_terminal(
            value.output,
            state,
            context,
            binding=binding,
            assessment_id="preflight",
            decision_id="preflight",
            reason="Synthetic preflight.",
        )
    assert binding.assessor.calls == []


@pytest.mark.asyncio
async def test_original_bytes_candidate_and_exact_assessment_reader():
    from incident_platform.contracts.strict_json import InvalidJsonError
    from incident_platform.output.terminal import load_terminal_assessment

    value = fixture()
    result = await prepare_output2_terminal(
        json.dumps(value.output),
        parse_incident_state(value.state),
        value.context,
        binding=full_binding(value),
        assessment_id="bytes-assessment",
        decision_id="bytes-decision",
        reason="Synthetic bytes.",
    )
    assert result.decision.outcome == "accepted_recommendation"
    raw = canonical_terminal_assessment(result.assessment)
    assert load_terminal_assessment(raw) == result.assessment
    with pytest.raises(EnvelopeError):
        load_terminal_assessment(
            raw.replace(b'"schema_version":"1.0.0"', b'"schema_version":"1.1.0"')
        )
    with pytest.raises(InvalidJsonError):
        load_terminal_assessment(
            b'{"schema_id":"terminal_assessment","schema_id":"terminal_assessment"}'
        )
    with pytest.raises(TypeError):
        load_terminal_assessment("[]")


@pytest.mark.asyncio
async def test_pure_transition_rejects_mismatched_basis_and_pending_state_items():
    from incident_platform.state.terminal_transition import TerminalTransitionError

    _, state, result = await prepared()
    delta = terminal_delta(state, result.decision)
    with pytest.raises(TerminalTransitionError, match="original active State") as caught:
        apply_terminal_delta(
            state.model_copy(update={"state_version": state.state_version + 1}), delta
        )
    assert caught.value.to_dict()["violations"][0]["code"] == "TERMINAL_BASIS_MISMATCH"
    decision = result.decision.model_copy(
        update={"mandatory_missing_information_ids": ("invented-missing",)}
    )
    with pytest.raises(TerminalTransitionError, match="unresolved State items"):
        apply_terminal_delta(state, terminal_delta(state, decision))
    with pytest.raises(TypeError):
        canonical_terminal_record(result.decision)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mutation", ["candidate_basis", "accepted_output", "no_judgments", "handoff_output", "bundle"]
)
async def test_inspection_rejects_structurally_inconsistent_terminal_assessment(mutation):
    _, _, prepared_result = await prepared()
    doc = prepared_result.assessment.model_dump(mode="json")
    if mutation == "candidate_basis":
        doc["observation"]["context"]["basis"]["state"]["state_version"] += 1
    elif mutation == "accepted_output":
        doc["observation"]["output"]["terminal"]["reason"] = "Changed original content."
    elif mutation == "no_judgments":
        doc["observation"]["judgments"] = []
    elif mutation == "handoff_output":
        doc["outcome"] = "human_handoff"
    else:
        doc["observation"]["policy"]["policy"]["max_agent_calls"] += 1
    with pytest.raises(ValidationError):
        TerminalAssessment.model_validate(doc)


@pytest.mark.asyncio
async def test_raw_basis_cannot_enter_terminal_state_adapter():
    from test_common_output3 import raw_setup

    value = fixture()
    _, candidate, context, binding, assessor = raw_setup()
    with pytest.raises(ValueError, match="active State"):
        await prepare_output3_terminal(
            candidate,
            parse_incident_state(value.state),
            context,
            binding=binding,
            assessment_id="raw",
            decision_id="raw",
            reason="B1 must remain raw.",
        )
    assert assessor.calls == 0


@pytest.mark.parametrize("reader", [load_terminal_state, load_terminal_delta])
def test_terminal_exact_readers_reject_non_objects(reader):
    with pytest.raises(TypeError):
        reader("[]")


@pytest.mark.asyncio
async def test_terminal_hash_does_not_hide_runtime_subclass_fields():
    from incident_platform.state.terminal import TerminalState

    _, active, result = await prepared()
    terminal = apply_terminal_delta(active, terminal_delta(active, result.decision))

    class Extended(TerminalState):
        unauthorized_flag: bool = True

    with pytest.raises(ValidationError):
        canonical_terminal_record(Extended.model_validate(terminal.model_dump()))
