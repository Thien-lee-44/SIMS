"""Runnable zero-spend DEV smoke with explicit uncertainty, never model-quality evidence."""

import argparse
import asyncio
import json
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from pydantic import ValidationError

from incident_platform.contracts.artifact_references import EvaluationRef
from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.experiments.acceptance_archive import (
    AcceptanceFileCheckpointStore,
    verify_acceptance_export,
)
from incident_platform.experiments.b1 import B1Prompt
from incident_platform.experiments.export import ExportIntegrityError
from incident_platform.experiments.full_acceptance import (
    FullAcceptanceBinding,
    FullAcceptanceDependencyError,
)
from incident_platform.experiments.paired_archive import VerifiedV3Export
from incident_platform.experiments.paired_cli import _demo_plan, _inspection
from incident_platform.experiments.paired_execution import execute_frozen_batch
from incident_platform.experiments.paired_plan import FrozenExecutionPlan, derive_execution_configs
from incident_platform.experiments.records import FactorReference
from incident_platform.experiments.runner import OutputCheck, system_environment
from incident_platform.inference import (
    AdapterResponse,
    FakeInferenceAdapter,
    FakeReply,
    InferencePort,
    InferenceRequest,
)
from incident_platform.inference.port import CallRecorder
from incident_platform.output.full_validator import (
    FullOutputContext,
    OutputValidationPolicy,
    VerificationClaim,
)
from incident_platform.output.policy import (
    AcceptancePolicyBundle,
    AssessorIdentity,
    acceptance_policy_version,
)
from incident_platform.scenario.catalog import ValidatedCatalog, load_seed_catalog
from incident_platform.scenario.loader import load_scenario_json
from incident_platform.scenario.variants import EVIDENCE_VARIANTS
from incident_platform.sop.evaluation_sources import EvidenceSourceRef, SopSourceRef
from incident_platform.sop.source_context import RetainedEvaluationHistory

PROFILE_ID = "simulated-dev-uncertainty"
PROFILE_VERSION = "r1"
_NOTICE = "Engineering simulation only: no semantic quality, domain approval or live inference claim."


def selected_acceptance_policy() -> AcceptancePolicyBundle:
    """The installed r1 selection, not request-selected verifier configuration."""
    return AcceptancePolicyBundle(
        schema_id="acceptance_policy_bundle", schema_version="1.0.0",
        validator_version="full-output-validator-r1", output_schema_version="2.0.0",
        policy=OutputValidationPolicy.model_validate({
            "policy_id": PROFILE_ID, "policy_version": PROFILE_VERSION,
            "max_retrievals": 0, "max_replans": 0, "max_agent_calls": 1,
            "max_raw_output_chars": 20000,
        }),
        assessor=AssessorIdentity.model_validate({
            "kind": "in_process", "implementation_id": "simulated-uncertainty-verifier",
            "implementation_version": PROFILE_VERSION,
            "settings": {
                "claim_policy": "always_uncertain", "source_scope": "run-canonical-evidence-only",
                "network_access": False, "spend_limit_usd": "0", "semantic_quality_assessed": False,
            },
        }),
        assessor_timeout_ms=5000,
        handoff_decision_requested="Obtain independent incident assessment; simulation cannot decide.",
    )


class SimulatedUncertaintyAssessor:
    """No inference or semantic judgment: every claim is explicitly uncertain."""

    def __init__(self) -> None:
        self.assessments = 0

    async def assess(self, claims: tuple[VerificationClaim, ...]) -> object:
        self.assessments += 1
        return [{
            "claim_id": claim.claim_id, "status": "uncertain",
            "reason": "Simulated verifier does not assess semantic correctness.",
            "evidence_refs": [ref.model_dump(mode="json") for ref in claim.original.evidence_refs],
            "sop_refs": [], "digital_twin_refs": [],
        } for claim in claims]


class _NoExternalSources:
    resolver_id = "simulated-no-external-sources"
    resolver_rules_version = PROFILE_VERSION

    def sop_json(self, reference: SopSourceRef) -> bytes | None:
        return None

    def evidence_json(self, reference: EvidenceSourceRef) -> bytes | None:
        # Actual canonical evidence is installed by the common attempt/replay owner.
        return None

    def history_for(self, state: object) -> RetainedEvaluationHistory:
        raise ValueError("simulated profile has no SOP history authority")


class _NoCurrentEvaluations:
    def load(self, reference: EvaluationRef) -> bytes | None:
        return None


def selected_binding(assessor: SimulatedUncertaintyAssessor) -> FullAcceptanceBinding:
    policy = selected_acceptance_policy()
    return FullAcceptanceBinding(
        policy, policy.assessor, assessor, _NoExternalSources(),
        evaluation_owner=_NoCurrentEvaluations(),
    )


class SimulatedHandoffAdapter:
    """Deterministic plumbing response; no model, network, tools or paid calls."""

    provider = "fake"

    def __init__(self) -> None:
        self.dispatches = 0

    async def generate(self, request: InferenceRequest) -> AdapterResponse:
        context = FullOutputContext.model_validate(
            json.loads(request.messages[1].content)["output_context"],
        )
        self.dispatches += 1
        document = {
            "schema_id": "structured_output", "schema_version": "2.0.0",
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
            "recommended_decision": "human_handoff", "proposed_actions": [],
            "unresolved_conflicts": [], "mandatory_missing_information": [],
            "terminal": {
                "status": "human_handoff", "reason": "Independent incident assessment is required.",
                "operator_decision_requested": context.handoff_decision_requested,
            },
        }
        # Reuse existing fake response metadata; unreported measurements stay unavailable.
        return await FakeInferenceAdapter([FakeReply(completion_text=json.dumps(document))]).generate(request)


class _NoLegacyValidation:
    def validate(
        self, completion_text: str, *, run_id: str, incident_id: str,
        delivered_evidence_ids: frozenset[str],
    ) -> OutputCheck:
        raise RuntimeError("selected profile requires common output2 acceptance")


def selected_plan(args: argparse.Namespace, catalog: ValidatedCatalog) -> FrozenExecutionPlan:
    seed = catalog.find(args.scenario_id, args.scenario_version)
    if seed is None or seed.base.split != "development":
        raise ExportIntegrityError("simulated profile requires an explicit available DEV source")
    # Reuse the already bounded B1/B2 fixture planner; replace every profile-specific
    # effective factor below. The unchanged legacy demo remains a separate entrypoint.
    doc = _demo_plan(args, catalog=catalog).model_dump(mode="python", exclude_unset=True)
    pilot = doc["pilot_plan"]
    pilot["suite_id"] = PROFILE_ID
    pilot["seed_policy"] = "simulated-dev-no-seed-r1"
    prompt = {"prompt_id": PROFILE_ID, "prompt_version": PROFILE_VERSION}
    pilot["prompt"] = prompt
    common = pilot["common_factors"]
    common["model"] = {
        "provider": "fake", "model_id": PROFILE_ID, "revision": PROFILE_VERSION,
        "revision_status": "pinned",
    }
    common["inference"]["settings"]["settings_version"] = "simulated-dev-settings-r1"
    common["inference"]["retry"]["policy_version"] = "simulated-dev-no-retry-r1"
    common["output"] = FactorReference.resolved("structured_output", "2.0.0").model_dump()
    common["validator"] = FactorReference.resolved(
        "full-output-acceptance", acceptance_policy_version(selected_acceptance_policy()),
    ).model_dump()
    for name in ("tool_registry", "sop", "digital_twin"):
        common[name] = FactorReference.not_applicable("simulation has no external tool/source authority").model_dump()
    common["evaluation"] = FactorReference.unresolved("engineering simulation does not measure quality").model_dump()
    for specific in doc["inputs"]:
        specific["prompt"] = prompt
        if "initial_state_declarations" in specific:
            specific["initial_state_declarations"]["routing_metadata"]["rules_version"] = "simulated-dev-no-routing-r1"
    doc["prompts"] = [{"prompt": prompt, "system_text": _NOTICE + " Emit only the installed handoff template."}]
    capture_actions = len(seed.base.events) + 3
    # Variants can add deliveries; the existing demo already derives that bound.
    capture_actions = max(capture_actions, doc["trace_limits"]["max_actions"] + 2)
    doc["trace_limits"].update(
        max_actions=capture_actions, max_events=2 * capture_actions,
        max_total_bytes=2 * capture_actions * 40000,
    )
    return FrozenExecutionPlan.model_validate(doc)


def _require_selection(
    verified: VerifiedV3Export, plan: FrozenExecutionPlan, catalog: ValidatedCatalog,
) -> None:
    installed = derive_execution_configs(plan, catalog)
    if tuple(c.model_dump(mode="json", exclude_unset=True) for c in verified.configs) != tuple(
        c.model_dump(mode="json", exclude_unset=True) for c, _ in installed
    ):
        raise ExportIntegrityError("retained configurations differ from selected DEV sources/profile")
    for config, source in installed:
        retained = load_scenario_json(verified.content[f"sources/{config.config_id}.json"])
        if retained.model_dump(mode="json", exclude_unset=True) != source.model_dump(mode="json", exclude_unset=True):
            raise ExportIntegrityError("retained source differs from the selected complete DEV source")


async def _command(args: argparse.Namespace) -> dict[str, object]:
    catalog = load_seed_catalog(args.scenarios)
    plan = selected_plan(args, catalog)
    assessor, adapter = SimulatedUncertaintyAssessor(), SimulatedHandoffAdapter()
    acceptance = selected_binding(assessor)
    common = plan.pilot_plan.common_factors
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
            port_factory=port_factory, validator=_NoLegacyValidation(),
            replay_origin=datetime.fromisoformat(common.replay.replay_origin),
            new_id=lambda: "id-" + uuid.uuid4().hex,
        )
        checkpoints = AcceptanceFileCheckpointStore(args.checkpoint_store, acceptance=acceptance)
        previous = await checkpoints.latest(plan)
        if previous is not None:
            _require_selection(previous.verified, plan, catalog)
        head = await execute_frozen_batch(
            plan, runtime, checkpoint_store=checkpoints, bundle_directory=args.bundles,
            acceptance=acceptance,
        )
        result = _inspection(head.verified)
        manifest = head.directory / "manifest.json"
    result.update(
        profile_id=PROFILE_ID, profile_version=PROFILE_VERSION, mode="simulated_dev_only",
        notice=_NOTICE, spend_limit_usd="0", network_inference=False,
        manifest=str(manifest), scenario_root=str(args.scenarios.absolute()),
        acceptance_policy=acceptance.bundle.model_dump(mode="json"),
        model=common.model.model_dump(mode="json"),
        inference=common.inference.model_dump(mode="json", exclude_unset=True),
        provider_dispatches_this_invocation=adapter.dispatches,
        assessment_checks_this_invocation=assessor.assessments,
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "inspect"):
        command = commands.add_parser(name)
        command.add_argument("--scenarios", type=Path, required=True)
        command.add_argument("--scenario-id", default="fire-smoke-room-01")
        command.add_argument("--scenario-version", default="r2")
        command.add_argument("--variant", choices=EVIDENCE_VARIANTS, default="clean")
        command.add_argument("--repetitions", type=int, choices=range(1, 11), default=1)
        command.add_argument("--batch-id", default="simulated-dev-1")
        command.add_argument("--origin", default="2026-10-24T00:00:00.000000Z")
        if name == "run":
            command.add_argument("--bundles", type=Path, required=True)
            command.add_argument("--checkpoint-store", type=Path, required=True)
        else:
            command.add_argument("directory", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(asyncio.run(_command(args)), sort_keys=True))
    except (ArtifactRejectedError, ExportIntegrityError, FullAcceptanceDependencyError, OSError, ValidationError) as error:
        print(json.dumps({"execution": "blocked", "mode": "simulated_dev_only", "error_type": type(error).__name__}))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
