"""Real raw owners and shared State semantics; synthetic, never model-quality evidence."""

import asyncio
from dataclasses import replace
from typing import Any  # Adversarial dynamic test documents and injected assessor responses.

import pytest
from full_output_fixtures import CurrentEvaluations, fixture
from pydantic import ValidationError
from raw_source_fixtures import Environment
from sop_engine_fixtures import evidence

from incident_platform.contracts.envelope import EnvelopeError
from incident_platform.output.common_acceptance import (
    CommonAcceptanceBinding,
    CommonAcceptanceResult,
    assess_common_output,
)
from incident_platform.output.common_context import (
    CommonAcceptancePolicy,
    CommonOutputContext,
    common_policy_version,
    load_common_policy,
    parse_common_output,
)
from incident_platform.output.common_model import RawUnresolvedFinding
from incident_platform.output.common_validator import CommonSources
from incident_platform.output.full_io import parse_full_output
from incident_platform.output.loader import StructuredOutputValidationError
from incident_platform.output.policy import parse_acceptance_policy


class Assessor:
    def __init__(self, status: str = "supported") -> None:
        self.status, self.calls = status, 0

    async def assess(self, claims: tuple[Any, ...]) -> object:
        self.calls += 1
        return [
            {
                "claim_id": c.claim_id,
                "status": self.status,
                "reason": "Synthetic independent judgment.",
                **{
                    field: getattr(c.original, field)
                    for field in ("evidence_refs", "sop_refs", "digital_twin_refs")
                },
            }
            for c in claims
        ]


class Recorder:
    def __init__(self) -> None:
        self.results: list[CommonAcceptanceResult] = []

    def record(self, result: CommonAcceptanceResult) -> None:
        self.results.append(result)


def policy() -> CommonAcceptancePolicy:
    value = fixture()
    return CommonAcceptancePolicy(
        schema_id="acceptance_policy_bundle",
        schema_version="2.0.0",
        validator_version="common-output-validator-r2",
        output_schema_version="3.0.0",
        policy=value.context.policy,
        assessor={
            "kind": "in_process",
            "implementation_id": "synthetic-review",
            "implementation_version": "r1",
            "settings": {},
        },
        assessor_timeout_ms=1000,
        handoff_decision_requested="Review synthetic findings.",
    )


def raw_setup(environment: Environment | None = None) -> tuple[Any, ...]:
    env = environment or Environment()
    ref = env.evaluation()
    value = fixture()
    doc = value.output
    refs = [
        {
            "schema_id": r.schema_id,
            "schema_version": r.schema_version,
            "run_id": env.scope.selection.run_id,
            "evidence_id": r.evidence_id,
        }
        for r in env.scope.evidence
    ]
    doc.update(
        schema_version="3.0.0",
        run_id=env.scope.selection.run_id,
        incident_id=env.scope.selection.incident_id,
        basis={"kind": "raw_evidence", "scope": env.scope.model_dump()},
        raw_source_findings=[],
    )
    doc["assessment"]["claims"][0]["evidence_refs"] = refs
    action = doc["proposed_actions"][0]
    action["evidence_refs"] = refs
    action["sop_refs"][0]["evaluation"] = ref.model_dump()
    bundle = policy()
    ctx = CommonOutputContext(
        schema_id="output_acceptance_context",
        schema_version="1.0.0",
        run_id=doc["run_id"],
        incident_id=doc["incident_id"],
        basis=doc["basis"],
        evidence_sources=refs,
        sop_evaluations=(ref,),
        dt_contexts=(),
        counts=value.context.counts,
        bundle=bundle,
    )
    sources = CommonSources(
        raw_evidence=env.evidence, raw_sop=env.service, raw_context=env.contexts
    )
    assessor = Assessor()
    binding = CommonAcceptanceBinding(bundle, bundle.assessor, assessor, sources)
    return env, doc, ctx, binding, assessor


async def test_raw_real_sources_and_state_use_same_support_gate() -> None:
    _env, doc, ctx, binding, assessor = raw_setup()
    recorder = Recorder()
    result = await assess_common_output(doc, ctx, binding=binding, recorder=recorder)
    assert result.is_accepted and result.output.basis.kind == "raw_evidence"
    assert assessor.calls == 1 and recorder.results == [result]
    assert result.verification.judgments[-1].claim_id == "assessment-summary"
    value = fixture()
    value.output.update(schema_version="3.0.0", raw_source_findings=[])
    state_ctx = CommonOutputContext(
        schema_id="output_acceptance_context",
        schema_version="1.0.0",
        **value.context.model_dump(exclude={"policy", "handoff_decision_requested"}),
        bundle=ctx.bundle,
    )
    state_binding = replace(
        binding,
        sources=CommonSources(
            state_sources=value.sources, state_evaluation_owner=CurrentEvaluations(value)
        ),
    )
    state_result = await assess_common_output(
        value.output,
        state_ctx,
        binding=state_binding,
        recorder=Recorder(),
        retained_state=value.state,
    )
    assert state_result.is_accepted and state_result.output.basis.kind == "state"
    assert assessor.calls == 2


@pytest.mark.parametrize("status", ["uncertain", "unsupported"])
async def test_raw_basis_never_promotes_semantic_uncertainty(status: str) -> None:
    _, doc, ctx, binding, assessor = raw_setup()
    assessor.status = status
    result = await assess_common_output(doc, ctx, binding=binding, recorder=Recorder())
    assert result.outcome == "human_handoff" and result.output is None


@pytest.mark.parametrize(
    "mutation", ["deny", "bytes", "missing_evaluation", "wrong_scope", "hidden_state"]
)
async def test_raw_authority_failures_never_invoke_assessor(mutation: str) -> None:
    env, doc, ctx, binding, assessor = raw_setup()
    state = None
    if mutation == "deny":
        env.evidence.denied = True
    elif mutation == "bytes":
        env.evidence.records = (env.evidence.records[0] + b" ",)
    elif mutation == "missing_evaluation":
        env.sources.evaluations.clear()
    elif mutation == "wrong_scope":
        doc["basis"]["scope"]["selection"]["selection_id"] = "other"
    else:
        state = fixture().state
    result = await assess_common_output(
        doc, ctx, binding=binding, recorder=Recorder(), retained_state=state
    )
    assert not result.is_accepted and result.output is None and assessor.calls == 0


async def test_raw_unknown_findings_are_exact_and_never_state_items() -> None:
    env, doc, ctx, binding, _assessor = raw_setup(Environment(records=[evidence({})]))
    evaluation = env.service.verify_retained(ctx.sop_evaluations[0])
    findings = [
        RawUnresolvedFinding(
            evaluation=ctx.sop_evaluations[0], step_id=s.step_id, finding=f
        ).model_dump()
        for s in evaluation.steps
        for f in s.requirements
        if f.requirement_id in s.mandatory_unknown
    ]
    doc.update(
        recommended_decision="request_information",
        proposed_actions=[],
        raw_source_findings=findings,
    )
    doc["terminal"] = {
        "status": "information_required",
        "reason": "Synthetic missing source.",
        "operator_decision_requested": None,
    }
    result = await assess_common_output(doc, ctx, binding=binding, recorder=Recorder())
    assert result.outcome == "information_required" and result.output is not None
    doc["raw_source_findings"] = []
    result = await assess_common_output(doc, ctx, binding=binding, recorder=Recorder())
    assert result.outcome == "rejected"


@pytest.mark.parametrize("direction", ["raw_to_state", "state_to_raw"])
def test_cross_basis_citations_and_exact_legacy_readers_reject(direction: str) -> None:
    _, doc, _, _, _ = raw_setup()
    state = fixture().output
    if direction == "state_to_raw":
        doc["proposed_actions"][0]["sop_refs"] = state["proposed_actions"][0]["sop_refs"]
    else:
        state.update(schema_version="3.0.0", raw_source_findings=[])
        state["proposed_actions"][0]["sop_refs"] = doc["proposed_actions"][0]["sop_refs"]
        doc = state
    with pytest.raises(StructuredOutputValidationError):
        parse_common_output(doc)
    with pytest.raises(EnvelopeError):
        parse_full_output(doc)
    with pytest.raises(EnvelopeError):
        parse_acceptance_policy(policy())
    assert load_common_policy(policy().model_dump_json()) == policy()
    assert common_policy_version(policy()) == common_policy_version(
        load_common_policy(policy().model_dump_json())
    )


@pytest.mark.parametrize("replacement", [False, True])
async def test_awaited_source_drift_fails_closed(replacement: bool) -> None:
    env, doc, ctx, binding, _ = raw_setup()

    class Drift(Assessor):
        async def assess(self, claims: tuple[Any, ...]) -> object:
            result = await super().assess(claims)
            if replacement:
                env.service.sources = Environment().sources
            else:
                env.evidence.denied = True
            return result

    result = await assess_common_output(
        doc, ctx, binding=replace(binding, assessor=Drift()), recorder=Recorder()
    )
    assert result.output is None and not result.is_accepted


async def test_cancellation_swallowing_assessor_cannot_accept() -> None:
    _, doc, ctx, binding, _ = raw_setup()
    entered = asyncio.Event()
    finished = asyncio.Event()

    class Swallow(Assessor):
        async def assess(self, claims: tuple[Any, ...]) -> object:
            entered.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                finished.set()
                return await super().assess(claims)

    recorder = Recorder()
    task = asyncio.create_task(
        assess_common_output(
            doc, ctx, binding=replace(binding, assessor=Swallow()), recorder=recorder
        )
    )
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.wait_for(finished.wait(), 0.5)
    assert recorder.results[-1].outcome == "cancelled"


@pytest.mark.parametrize("case", ["valid", "denied", "outside", "stale", "scope"])
async def test_raw_dt_citations_use_actual_permission_and_snapshot(case: str) -> None:
    env = Environment()
    context_ref = env.context(max_age_ms=1 if case == "stale" else 20000)
    env, doc, ctx, binding, assessor = raw_setup(env)
    ctx = CommonOutputContext.model_validate({**ctx.model_dump(), "dt_contexts": [context_ref]})
    citation = {"context": context_ref.model_dump(), "entity_ids": ["asset-1"], "relation_ids": []}
    doc["proposed_actions"][0]["digital_twin_refs"] = [citation]
    if case == "denied":
        env.policy.historical = None
    elif case == "outside":
        citation["entity_ids"] = ["not-visible"]
    elif case == "scope":
        ctx = CommonOutputContext.model_validate({**ctx.model_dump(), "dt_contexts": []})
    result = await assess_common_output(doc, ctx, binding=binding, recorder=Recorder())
    assert result.is_accepted == (case == "valid")
    assert assessor.calls == int(case == "valid")


async def test_raw_runtime_never_calls_state_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    _, doc, ctx, binding, _ = raw_setup()
    import incident_platform.output.common_validator as validator

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("raw acceptance must never construct or validate a State")

    monkeypatch.setattr(validator, "validate_full_output", forbidden)
    result = await assess_common_output(doc, ctx, binding=binding, recorder=Recorder())
    assert result.is_accepted


@pytest.mark.parametrize("case", ["duplicate", "missing", "unsourced", "foreign"])
async def test_independent_judgments_are_complete_and_source_scoped(case: str) -> None:
    _, doc, ctx, binding, _ = raw_setup()

    class Invalid(Assessor):
        async def assess(self, claims: tuple[Any, ...]) -> object:
            raw = await super().assess(claims)
            if case == "duplicate":
                raw.append(raw[0])
            elif case == "missing":
                raw.pop()
            elif case == "unsourced":
                raw[0].update(evidence_refs=[], sop_refs=[], digital_twin_refs=[])
            else:
                raw[0]["evidence_refs"] = [
                    {
                        "schema_id": "evidence_record",
                        "schema_version": "1.0.0",
                        "run_id": "other",
                        "evidence_id": "other",
                    }
                ]
            return raw

    result = await assess_common_output(
        doc, ctx, binding=replace(binding, assessor=Invalid()), recorder=Recorder()
    )
    assert result.outcome == "human_handoff" and result.output is None


async def test_exact_policy_identity_and_effective_values_are_checked() -> None:
    _, doc, ctx, binding, _ = raw_setup()
    identity = binding.assessor_identity.model_copy(update={"settings": {"flag": True}})
    with pytest.raises(ValueError, match="assessor"):
        await assess_common_output(
            doc, ctx, binding=replace(binding, assessor_identity=identity), recorder=Recorder()
        )
    changed = ctx.bundle.model_copy(update={"assessor_timeout_ms": 1001})
    changed_ctx = ctx.model_copy(update={"bundle": changed})
    with pytest.raises(ValueError, match="context"):
        await assess_common_output(doc, changed_ctx, binding=binding, recorder=Recorder())


async def test_supervised_timeout_preserves_failure_and_late_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, doc, ctx, binding, _ = raw_setup()
    entered = asyncio.Event()
    finished = asyncio.Event()
    timeout = asyncio.timeout

    class Swallow(Assessor):
        async def assess(self, claims: tuple[Any, ...]) -> object:
            entered.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                finished.set()
                return await super().assess(claims)

    def controlled(seconds: float) -> Any:
        assert seconds == 1.0
        timer = timeout(seconds)

        async def expire() -> None:
            await entered.wait()
            timer.reschedule(asyncio.get_running_loop().time())

        asyncio.create_task(expire())
        return timer

    monkeypatch.setattr(asyncio, "timeout", controlled)
    result = await asyncio.wait_for(
        assess_common_output(
            doc, ctx, binding=replace(binding, assessor=Swallow()), recorder=Recorder()
        ),
        0.5,
    )
    assert result.outcome == "failed" and result.output is None
    await asyncio.wait_for(finished.wait(), 0.5)


@pytest.mark.parametrize(
    "case",
    [
        "large",
        "json",
        "old",
        "count",
        "evidence_scope",
        "claim_evidence",
        "sop_step",
        "sop_version",
        "sop_unselected",
        "not_applicable",
        "dt_unselected",
    ],
)
async def test_admission_and_source_selection_reject_before_assessment(case: str) -> None:
    environment = (
        Environment(records=[evidence({"samples": [{"flag": False}]})])
        if case == "not_applicable"
        else Environment()
    )
    env, doc, ctx, binding, assessor = raw_setup(environment)
    candidate: object = doc
    if case == "large":
        candidate = "x" * (ctx.bundle.policy.max_raw_output_chars + 1)
    elif case == "json":
        candidate = '{"x":1,"x":2}'
    elif case == "old":
        doc["schema_version"] = "2.0.0"
    elif case == "count":
        ctx = ctx.model_copy(
            update={"counts": ctx.counts.model_copy(update={"agent_call_count": 100})}
        )
    elif case == "evidence_scope":
        ctx = ctx.model_copy(update={"evidence_sources": ()})
    elif case == "claim_evidence":
        doc["assessment"]["claims"][0]["evidence_refs"][0]["evidence_id"] = "not-delivered"
    elif case == "sop_step":
        doc["proposed_actions"][0]["sop_refs"][0]["step_ref"]["step_id"] = "absent"
    elif case == "sop_version":
        doc["proposed_actions"][0]["sop_refs"][0]["step_ref"]["sop_data_version"] = "other"
    elif case == "sop_unselected":
        ctx = ctx.model_copy(update={"sop_evaluations": ()})
    elif case == "dt_unselected":
        ref = env.context()
        doc["proposed_actions"][0]["digital_twin_refs"] = [
            {"context": ref.model_dump(), "entity_ids": ["asset-1"], "relation_ids": []}
        ]
    result = await assess_common_output(candidate, ctx, binding=binding, recorder=Recorder())
    assert result.outcome == "rejected" and assessor.calls == 0


@pytest.mark.parametrize("owner", ["raw_evidence", "raw_sop", "raw_context"])
async def test_missing_raw_owner_never_becomes_hash_authority(owner: str) -> None:
    env = Environment()
    context = env.context()
    _, doc, ctx, binding, assessor = raw_setup(env)
    ctx = ctx.model_copy(update={"dt_contexts": (context,)})
    binding = replace(binding, sources=replace(binding.sources, **{owner: None}))
    result = await assess_common_output(doc, ctx, binding=binding, recorder=Recorder())
    assert result.outcome == "failed" and assessor.calls == 0


@pytest.mark.parametrize("case", ["identity", "sop_family", "dt_family", "duplicate"])
def test_context_families_and_identity_are_strict(case: str) -> None:
    env, _, ctx, _, _ = raw_setup()
    document = ctx.model_dump()
    if case == "identity":
        document["run_id"] = "another"
    elif case == "sop_family":
        document["sop_evaluations"] = fixture().context.sop_evaluations
    elif case == "dt_family":
        other = fixture().context.model_dump()
        other.pop("policy")
        other.pop("handoff_decision_requested")
        document.update(other, dt_contexts=(env.context(),))
    else:
        ref = ctx.sop_evaluations[0]
        document["sop_evaluations"] = (ref, ref.model_copy(update={"artifact_sha256": "0" * 64}))
    with pytest.raises(ValidationError):
        CommonOutputContext.model_validate(document)


def test_policy2_rejects_unsafe_numbers_and_preserves_exact_json() -> None:
    from incident_platform.output.common_context import parse_common_policy

    with pytest.raises(TypeError):
        parse_common_policy([])
    document = policy().model_dump()
    document["assessor"]["settings"] = {"bad": float("nan")}
    with pytest.raises(ValueError):
        parse_common_policy(document)
    _, doc, _, _, _ = raw_setup()
    parsed = parse_common_output(doc)
    assert parse_common_output(parsed.model_dump_json()) == parsed


@pytest.mark.parametrize(
    "case", ["raw_state_items", "state_raw_items", "duplicate_raw_items", "dt_family"]
)
def test_output_cannot_fabricate_alternate_basis_items(case: str) -> None:
    env, doc, ctx, _, _ = raw_setup(Environment(records=[evidence({})]))
    evaluation = env.service.verify_retained(ctx.sop_evaluations[0])
    finding = RawUnresolvedFinding(
        evaluation=ctx.sop_evaluations[0],
        step_id="step-a",
        finding=evaluation.steps[0].requirements[0],
    ).model_dump()
    doc.update(recommended_decision="human_handoff", proposed_actions=[])
    doc["terminal"] = {
        "status": "human_handoff",
        "reason": "Synthetic unknown.",
        "operator_decision_requested": "Review.",
    }
    if case == "raw_state_items":
        doc["mandatory_missing_information"] = [
            {
                "missing_information_id": "fabricated-state-id",
                "question": "Question?",
                "required_by": "synthetic",
                "evidence_refs": [],
            }
        ]
    elif case == "state_raw_items":
        doc.update(
            basis=fixture().output["basis"],
            run_id=fixture().context.run_id,
            incident_id=fixture().context.incident_id,
            raw_source_findings=[finding],
        )
    elif case == "duplicate_raw_items":
        doc["raw_source_findings"] = [finding, finding]
    else:
        raw_context = env.context()
        doc.update(
            basis=fixture().output["basis"],
            run_id=fixture().context.run_id,
            incident_id=fixture().context.incident_id,
        )
        doc["assessment"]["claims"][0]["digital_twin_refs"] = [
            {"context": raw_context.model_dump(), "entity_ids": [], "relation_ids": []}
        ]
    with pytest.raises(StructuredOutputValidationError):
        parse_common_output(doc)


async def test_raw_finding_omission_fails_even_for_handoff() -> None:
    _, doc, ctx, binding, assessor = raw_setup(Environment(records=[evidence({})]))
    doc.update(recommended_decision="human_handoff", proposed_actions=[])
    doc["terminal"] = {
        "status": "human_handoff",
        "reason": "Unknown.",
        "operator_decision_requested": "Review.",
    }
    result = await assess_common_output(doc, ctx, binding=binding, recorder=Recorder())
    assert result.violations[0].code == "RAW_UNRESOLVED_SCOPE_MISMATCH" and assessor.calls == 0


async def test_bad_judgment_shape_and_recorder_failure_are_not_success() -> None:
    _, doc, ctx, binding, _ = raw_setup()

    class Bad(Assessor):
        async def assess(self, claims: tuple[Any, ...]) -> object:
            return [{"claim_id": "bad"}]

    result = await assess_common_output(
        doc, ctx, binding=replace(binding, assessor=Bad()), recorder=Recorder()
    )
    assert result.outcome == "human_handoff" and result.output is None

    class BrokenRecorder(Recorder):
        def record(self, result: CommonAcceptanceResult) -> None:
            raise RuntimeError("retention unavailable")

    with pytest.raises(RuntimeError, match="retention unavailable"):
        await assess_common_output(doc, ctx, binding=binding, recorder=BrokenRecorder())


@pytest.mark.parametrize(
    "case",
    [
        "supported",
        "uncertain",
        "unsupported",
        "owner_missing",
        "state_source_missing",
        "stale_state",
        "material_drift",
    ],
)
async def test_state3_keeps_independent_current_owner_and_common_semantics(case: str) -> None:
    import json

    value = fixture()
    value.output.update(schema_version="3.0.0", raw_source_findings=[])
    bundle = policy()
    ctx = CommonOutputContext(
        schema_id="output_acceptance_context",
        schema_version="1.0.0",
        **value.context.model_dump(exclude={"policy", "handoff_decision_requested"}),
        bundle=bundle,
    )
    owner = CurrentEvaluations(value)
    if case == "owner_missing":
        owner.documents.clear()
    sources = CommonSources(
        state_sources=None if case == "state_source_missing" else value.sources,
        state_evaluation_owner=owner,
    )

    class Selected(Assessor):
        async def assess(self, claims: tuple[Any, ...]) -> object:
            raw = await super().assess(claims)
            if case == "material_drift":
                for key, body in value.sources.records.items():
                    changed = json.loads(body)
                    changed["payload"]["extra_observation"] = "changed during assessment"
                    value.sources.records[key] = json.dumps(changed).encode()
            return raw

    assessor = Selected(case if case in ("uncertain", "unsupported") else "supported")
    binding = CommonAcceptanceBinding(bundle, bundle.assessor, assessor, sources)
    if case == "stale_state":
        value.state["state_version"] += 1
    result = await assess_common_output(
        value.output, ctx, binding=binding, recorder=Recorder(), retained_state=value.state
    )
    assert result.is_accepted == (case == "supported")
    if case in ("uncertain", "unsupported"):
        assert result.outcome == "human_handoff" and result.output is None
    if case == "owner_missing":
        assert assessor.calls == 0  # no fallback to populated canonical history
    if case == "material_drift":
        assert result.violations[0].code == "ASSESSMENT_SOURCE_DRIFT"


@pytest.mark.parametrize("mutation", ["nested_hash", "whole_hash", "identity"])
async def test_sop_callback_cannot_rewrite_verified_material_expectation(mutation: str) -> None:
    """Original applicability is true; callback swaps in a same-version false SOP."""
    import json
    from dataclasses import asdict

    from incident_platform.contracts.artifact_references import ArtifactHash
    from incident_platform.sop.canonical import hash_sop_definition
    from incident_platform.sop.loader import load_sop_definition_json

    env, doc, ctx, binding, assessor = raw_setup()
    original = env.sources.sop
    alternate = json.loads(original)
    alternate["steps"][0]["applicability"] = {"op": "literal", "value": False}
    altered = json.dumps(alternate).encode()
    digest = ArtifactHash(**asdict(hash_sop_definition(load_sop_definition_json(altered))))
    reads = 0

    def alternating(reference: Any) -> bytes:
        nonlocal reads
        reads += 1
        if reads % 2:
            return original
        if mutation == "nested_hash":
            reference.artifact_hash.__dict__["value"] = digest.value
        elif mutation == "whole_hash":
            reference.__dict__["artifact_hash"] = digest
        else:
            reference.__dict__["sop_id"] = "mutated-selector"
        return altered

    env.sources.sop_json = alternating
    recorder = Recorder()
    result = await assess_common_output(doc, ctx, binding=binding, recorder=recorder)
    assert result.outcome == "rejected" and result.output is None
    assert result.violations[0].code == "SOP_SOURCE_MISMATCH"
    assert reads == 2 and assessor.calls == 0 and recorder.results == [result]


@pytest.mark.parametrize("version", ["2.0.0", "3.0.0"])
async def test_state_sop_material_callback_cannot_mutate_expected_hash(version: str) -> None:
    import json
    from dataclasses import asdict

    from incident_platform.sop.canonical import hash_sop_definition
    from incident_platform.sop.loader import load_sop_definition_json

    value = fixture()
    value.output.update(schema_version="3.0.0", raw_source_findings=[])
    bundle = policy()
    ctx = CommonOutputContext(
        schema_id="output_acceptance_context",
        schema_version="1.0.0",
        **value.context.model_dump(exclude={"policy", "handoff_decision_requested"}),
        bundle=bundle,
    )
    original = next(iter(value.sources.sops.values()))
    altered = json.loads(original)
    altered["steps"][0]["applicability"] = {"op": "literal", "value": False}
    alternate = json.dumps(altered).encode()
    digest = asdict(hash_sop_definition(load_sop_definition_json(alternate)))
    reads = 0

    def alternating(reference: Any) -> bytes:
        nonlocal reads
        reads += 1
        if reads % 2:
            return original
        reference.artifact_hash.__dict__["value"] = digest["value"]
        return alternate

    value.sources.sop_json = alternating
    if version == "2.0.0":
        value.output["schema_version"] = "2.0.0"
        value.output.pop("raw_source_findings")
        checked = value.validate()
        assert not checked.is_valid and not checked.claims
        assert any(v.code == "SOP_SOURCE_MISMATCH" for v in checked.violations)
        assert reads == 2
        return
    assessor = Assessor()
    binding = CommonAcceptanceBinding(
        bundle,
        bundle.assessor,
        assessor,
        CommonSources(
            state_sources=value.sources, state_evaluation_owner=CurrentEvaluations(value)
        ),
    )
    result = await assess_common_output(
        value.output, ctx, binding=binding, recorder=Recorder(), retained_state=value.state
    )
    assert result.outcome == "rejected" and result.output is None
    assert any(v.code == "SOP_SOURCE_MISMATCH" for v in result.violations)
    assert reads == 2 and assessor.calls == 0
