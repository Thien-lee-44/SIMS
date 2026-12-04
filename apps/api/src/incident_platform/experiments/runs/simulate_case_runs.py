"""Run scripted cases and check their saved results."""

import argparse
import asyncio
import json
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from pydantic import ValidationError

from incident_platform.contracts.artifact_references import EvaluationRef
from incident_platform.contracts.claim_verdicts import CLAIM_UNCERTAIN
from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.contracts.incident_reply import HUMAN_HANDOFF
from incident_platform.experiments.commands.paired_runs import _demo_plan, _inspection
from incident_platform.experiments.inputs.paired_plan import (
    PairedRunPlan,
    build_execution_configs,
)
from incident_platform.experiments.runs.evidence_attempt import OutputCheck, system_environment
from incident_platform.experiments.runs.paired_execution import (
    PAIRED_RESULT_DIRECTORY,
    run_paired_batch,
)
from incident_platform.experiments.runs.run_from_evidence import B1Prompt
from incident_platform.experiments.storage.acceptance_archive import (
    AcceptanceFileCheckpointStore,
    verify_acceptance_export,
)
from incident_platform.experiments.storage.batch_export import ExportIntegrityError
from incident_platform.experiments.storage.paired_archive import CheckedRawAndStateExport
from incident_platform.experiments.storage.run_records import FactorReference
from incident_platform.inference import (
    AdapterResponse,
    FakeInferenceAdapter,
    FakeReply,
    InferencePort,
    InferenceRequest,
)
from incident_platform.inference.port import CallRecorder
from incident_platform.output.full_acceptance import (
    FullAcceptanceBinding,
    FullAcceptanceDependencyError,
)
from incident_platform.output.full_validator import FullOutputContext, VerificationClaim
from incident_platform.output.model import OutputKind
from incident_platform.output.policy import (
    AcceptancePolicyBundle,
    AssessorIdentity,
    OutputValidationPolicy,
    acceptance_policy_hash,
)
from incident_platform.scenario.case_sets import REPORTS_WITH_COPIES, SMOKE_IN_ROOM
from incident_platform.scenario.catalog import ValidatedCatalog, load_seed_catalog
from incident_platform.scenario.loader import load_scenario_json
from incident_platform.scenario.model import BASE_REPORTS, SAMPLE_CASE_GROUP
from incident_platform.scenario.variants import EVIDENCE_VARIANTS
from incident_platform.sop.evaluation_sources import EvidenceSourceRef, SopSourceRef
from incident_platform.sop.source_interfaces import SavedEvaluationHistory

PROFILE_ID = "scripted-handoff-model"
SCRIPTED_REPLIES = "handoff_on_uncertain_claims"
_NOTICE = "This run uses a scripted test model."


def selected_acceptance_policy() -> AcceptancePolicyBundle:
    """Use the checker settings for the scripted test model."""
    return AcceptancePolicyBundle(
        schema_id="state_output_policy",
        policy=OutputValidationPolicy.model_validate({
            "policy_id": PROFILE_ID, "policy_version": SCRIPTED_REPLIES,
            "max_retrievals": 0, "max_replans": 0, "max_agent_calls": 1,
            "max_raw_output_chars": 20000,
        }),
        assessor=AssessorIdentity.model_validate({
            "kind": "in_process", "implementation_id": "simulated-uncertainty-verifier",
            "implementation_version": SCRIPTED_REPLIES,
            "settings": {
                "claim_policy": "always_uncertain", "source_scope": "run_reports_only",
                "network_access": False, "spend_limit_usd": "0", "semantic_quality_assessed": False,
            },
        }),
        assessor_timeout_ms=5000,
        handoff_decision_requested="Obtain independent incident assessment; simulation cannot decide.",
    )


class SimulatedUncertaintyAssessor:
    """No inference or semantic claim check: every claim is explicitly uncertain."""

    def __init__(self) -> None:
        self.assessments = 0

    async def assess(self, claims: tuple[VerificationClaim, ...]) -> object:
        self.assessments += 1
        return [{
            "claim_id": claim.claim_id, "status": CLAIM_UNCERTAIN,
            "reason": "Simulated verifier does not assess semantic correctness.",
            "evidence_refs": [ref.model_dump(mode="json") for ref in claim.original.evidence_refs],
            "sop_refs": [], "digital_twin_refs": [],
        } for claim in claims]


class _NoExternalSources:
    resolver_id = "simulated-no-external-sources"
    source_rules = "scripted_case_sources"

    def sop_json(self, reference: SopSourceRef) -> bytes | None:
        return None

    def evidence_json(self, reference: EvidenceSourceRef) -> bytes | None:
        # The run service supplies the reports that were accepted.
        return None

    def history_for(self, state: object) -> SavedEvaluationHistory:
        raise ValueError("simulated profile has no SOP history authority")


class _NoCurrentEvaluations:
    def load(self, reference: EvaluationRef) -> bytes | None:
        return None


def selected_binding(assessor: SimulatedUncertaintyAssessor) -> FullAcceptanceBinding:
    policy = selected_acceptance_policy()
    return FullAcceptanceBinding(
        policy, policy.assessor, assessor, _NoExternalSources(),
        evaluation_reader=_NoCurrentEvaluations(),
    )


class SimulatedHandoffAdapter:
    """Return the fixed reply used to test the runner."""

    provider = "fake"

    def __init__(self) -> None:
        self.dispatches = 0

    async def generate(self, request: InferenceRequest) -> AdapterResponse:
        context = FullOutputContext.model_validate(
            json.loads(request.messages[1].content)["output_context"],
        )
        self.dispatches += 1
        document = {
            "schema_id": "state_output",
            "run_id": request.context.run_id, "incident_id": request.context.incident_id,
            "basis": context.basis.model_dump(mode="json"),
            "assessment": {
                "summary": "Simulation cannot assess the incident.",
                "claims": [{
                    "claim_id": "simulation-unassessed",
                    "statement": "Simulation cannot assess the incident.",
                    "evidence_refs": [r.model_dump(mode="json") for r in context.evidence_sources],
                    "sop_refs": [], "digital_twin_refs": [],
                }],
            },
            "recommended_decision": HUMAN_HANDOFF, "proposed_actions": [],
            "unresolved_conflicts": [], "mandatory_missing_information": [],
            "outcome": {
                "status": HUMAN_HANDOFF, "reason": "Independent incident assessment is required.",
                "operator_decision_requested": context.handoff_decision_requested,
            },
        }
        # Reuse existing fake response metadata; unreported measurements stay unavailable.
        return await FakeInferenceAdapter([FakeReply(completion_text=json.dumps(document))]).generate(request)


class _RequireCommonOutputCheck:
    def validate(
        self, completion_text: str, *, run_id: str, incident_id: str,
        delivered_evidence_ids: frozenset[str],
    ) -> OutputCheck:
        raise RuntimeError("The selected profile requires the shared output review.")


def selected_plan(args: argparse.Namespace, catalog: ValidatedCatalog) -> PairedRunPlan:
    seed = catalog.find(args.scenario_id, args.scenario_input_id)
    if seed is None or seed.base.split != SAMPLE_CASE_GROUP:
        raise ExportIntegrityError("Choose an available case from the sample set.")
    doc = _demo_plan(args, catalog=catalog).model_dump(mode="python", exclude_unset=True)
    case_plan = doc["case_plan"]
    case_plan["suite_id"] = PROFILE_ID
    case_plan["seed_policy"] = "scripted-without-seed"
    prompt = {"prompt_id": PROFILE_ID, "instruction_set": "scripted_case_reply"}
    case_plan["prompt"] = prompt
    common = case_plan["common_factors"]
    common["model"] = {
        "provider": "fake", "model_id": PROFILE_ID, "revision": SCRIPTED_REPLIES,
        "revision_status": "pinned",
    }
    common["inference"]["settings"]["settings_id"] = "scripted-handoff-settings"
    common["inference"]["retry"]["policy_version"] = "scripted-without-retry"
    common["output"] = OutputKind.STATE
    common["validator"] = FactorReference.resolved(
        "full-output-acceptance", acceptance_policy_hash(selected_acceptance_policy()),
    ).model_dump()
    for name in ("tool_registry", "sop", "digital_twin"):
        common[name] = FactorReference.not_applicable("simulation has no external tool/source authority").model_dump()
    common["evaluation"] = FactorReference.unresolved("this run uses a scripted test model").model_dump()
    for specific in doc["inputs"]:
        specific["prompt"] = prompt
        if "initial_state_declarations" in specific:
            specific["initial_state_declarations"]["routing_metadata"]["rule_set"] = "fixed_test_replies"
    doc["prompts"] = [{"prompt": prompt, "system_text": _NOTICE + " Emit only the installed handoff template."}]
    max_trace_actions = len(seed.base.events) + 3
    # Variants can add deliveries; the demo already sets that limit from the deliveries.
    max_trace_actions = max(max_trace_actions, doc["trace_limits"]["max_actions"] + 2)
    doc["trace_limits"].update(
        max_actions=max_trace_actions, max_events=2 * max_trace_actions,
        max_total_bytes=2 * max_trace_actions * 40000,
    )
    return PairedRunPlan.model_validate(doc)


def _require_selection(
    verified: CheckedRawAndStateExport, plan: PairedRunPlan, catalog: ValidatedCatalog,
) -> None:
    installed = build_execution_configs(plan, catalog)
    if tuple(c.model_dump(mode="json", exclude_unset=True) for c in verified.configs) != tuple(
        c.model_dump(mode="json", exclude_unset=True) for c, _ in installed
    ):
        raise ExportIntegrityError("saved run settings differ from the selected cases")
    for config, source in installed:
        saved_scenario = load_scenario_json(verified.content[f"sources/{config.config_id}.json"])
        if saved_scenario.model_dump(mode="json", exclude_unset=True) != source.model_dump(mode="json", exclude_unset=True):
            raise ExportIntegrityError("saved source differs from the selected complete evidence")


async def _command(args: argparse.Namespace) -> dict[str, object]:
    catalog = load_seed_catalog(args.scenarios)
    plan = selected_plan(args, catalog)
    assessor, adapter = SimulatedUncertaintyAssessor(), SimulatedHandoffAdapter()
    acceptance = selected_binding(assessor)
    common = plan.case_plan.common_factors
    if args.command == "inspect":
        verified = await verify_acceptance_export(
            args.directory, acceptance=acceptance, expected_plan=plan,
        )
        _require_selection(verified, plan, catalog)
        result = _inspection(verified)
        manifest = args.directory / "manifest.json"
    else:
        def port_factory(recorder: CallRecorder) -> InferencePort:
            return InferencePort(
                adapter, limits=common.inference.limits, recorder=recorder,
                clock=lambda: datetime.now(UTC), monotonic=time.monotonic,
            )
        runtime = system_environment(
            catalog=catalog, prompt=B1Prompt.model_validate(plan.prompts[0]),
            port_factory=port_factory, validator=_RequireCommonOutputCheck(),
            replay_origin=datetime.fromisoformat(common.replay.replay_origin),
            new_id=lambda: "id-" + uuid.uuid4().hex,
        )
        checkpoints = AcceptanceFileCheckpointStore(args.checkpoint_store, acceptance=acceptance)
        previous = await checkpoints.latest(plan)
        if previous is not None:
            _require_selection(previous.verified, plan, catalog)
        head = await run_paired_batch(
            plan, runtime, checkpoint_store=checkpoints, bundle_directory=args.bundles,
            acceptance=acceptance,
        )
        result = _inspection(head.verified)
        manifest = head.directory.parent / PAIRED_RESULT_DIRECTORY / "manifest.json"
        result["checkpoint_manifest"] = str(head.directory / "manifest.json")
    result.update(
        profile_id=PROFILE_ID, profile_version=SCRIPTED_REPLIES, mode="scripted_model",
        notice=_NOTICE, spend_limit_usd="0", network_inference=False,
        manifest=str(manifest), scenario_root=str(args.scenarios.absolute()),
        acceptance_policy=acceptance.bundle.model_dump(mode="json"),
        model=common.model.model_dump(mode="json"),
        inference=common.inference.model_dump(mode="json", exclude_unset=True),
        provider_dispatches_this_invocation=adapter.dispatches,
        assessment_checks_this_invocation=assessor.assessments,
    )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "inspect"):
        command = commands.add_parser(name)
        command.add_argument("--scenarios", type=Path, required=True)
        command.add_argument("--scenario-id", default=SMOKE_IN_ROOM)
        command.add_argument("--scenario-input-id", default=REPORTS_WITH_COPIES)
        command.add_argument("--variant", choices=EVIDENCE_VARIANTS, default=BASE_REPORTS)
        command.add_argument("--repetitions", type=int, choices=range(1, 11), default=1)
        command.add_argument("--batch-id", default="scripted-handoff-run")
        command.add_argument("--origin", default="2026-10-24T00:00:00.000000Z")
        if name == "run":
            command.add_argument("--bundles", type=Path, required=True)
            command.add_argument("--checkpoint-store", type=Path, required=True)
        else:
            command.add_argument("directory", type=Path)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(asyncio.run(_command(args)), sort_keys=True))
    except (ArtifactRejectedError, ExportIntegrityError, FullAcceptanceDependencyError, OSError, ValidationError) as error:
        print(json.dumps({"execution": "blocked", "mode": "scripted_model", "error_type": type(error).__name__}))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
