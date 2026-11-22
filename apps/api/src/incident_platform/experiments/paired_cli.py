"""Inspection and explicitly synthetic fake execution; never a live-provider entry point."""

import argparse
import asyncio
import json
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from pydantic import ValidationError

from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.experiments.b1 import B1Prompt
from incident_platform.experiments.export import ExportIntegrityError
from incident_platform.experiments.paired_archive import VerifiedV3Export, verify_v3_export
from incident_platform.experiments.paired_checkpoint import FileCheckpointStore
from incident_platform.experiments.paired_execution import execute_frozen_batch
from incident_platform.experiments.paired_plan import FrozenExecutionPlan
from incident_platform.experiments.runner import OutputCheck, system_environment
from incident_platform.inference import FakeInferenceAdapter, FakeReply, InferencePort
from incident_platform.inference.port import CallRecorder
from incident_platform.scenario.catalog import ValidatedCatalog, load_seed_catalog
from incident_platform.scenario.run import select_scenario_run
from incident_platform.scenario.variants import EVIDENCE_VARIANTS

_FAKE_RESPONSE = '{"fixture_only":true}'


class _FakeOutputCheck:
    def validate(
        self,
        completion_text: str,
        *,
        run_id: str,
        incident_id: str,
        delivered_evidence_ids: frozenset[str],
    ) -> OutputCheck:
        return OutputCheck(
            is_valid=completion_text == _FAKE_RESPONSE,
            violation_codes=() if completion_text == _FAKE_RESPONSE else ("FAKE_FIXTURE_MISMATCH",),
            terminal_outcome="human_handoff" if completion_text == _FAKE_RESPONSE else None,
        )


def _demo_plan(
    args: argparse.Namespace, *, catalog: ValidatedCatalog | None = None,
) -> FrozenExecutionPlan:
    source = select_scenario_run(
        catalog if catalog is not None else load_seed_catalog(args.scenarios),
        args.scenario_id, args.scenario_version, args.variant
    )
    # Fresh synthetic capture only: at most one registration per delivery, plus
    # the single inference. This changes no model budget or existing frozen plan.
    capture_actions = len(source.events) + 1
    prompt = {"prompt_id": "fake-artifact-demo", "prompt_version": "r1"}
    not_used = {
        "status": "not_applicable",
        "identity": None,
        "version": None,
        "reason": "synthetic demo has no shared tool access",
    }
    unresolved = {
        "status": "unresolved",
        "identity": None,
        "version": None,
        "reason": "not computed or approved as operational acceptance",
    }
    return FrozenExecutionPlan.model_validate(
        {
            "pilot_plan": {
                "suite_id": "fake-artifact-demo",
                "batch_id": args.batch_id,
                "instances": [
                    {
                        "scenario_id": args.scenario_id,
                        "scenario_version": args.scenario_version,
                        "evidence_variant": args.variant,
                    }
                ],
                "repetitions": args.repetitions,
                "seeds": [None] * args.repetitions,
                "seed_policy": "fake-demo-no-seed-r1",
                "declared_seed_support": "unsupported",
                "prompt": prompt,
                "common_factors": {
                    "model": {
                        "provider": "fake",
                        "model_id": "fake-artifact-demo",
                        "revision": None,
                        "revision_status": "unavailable",
                    },
                    "inference": {
                        "settings": {
                            "settings_version": "fake-demo-r1",
                            "temperature": 0.0,
                            "top_p": None,
                            "max_output_tokens": 1024,
                            "seed": None,
                        },
                        "timeout_ms": 5000,
                        "retry": {
                            "policy_version": "fake-demo-no-retry-r1",
                            "max_attempts": 1,
                            "retry_on": [],
                        },
                        "limits": {
                            "max_input_chars": 200000,
                            "max_output_chars": 20000,
                            "max_tools": 1,
                            "max_tool_requests": 1,
                            "max_timeout_ms": 5000,
                        },
                    },
                    "tool_registry": not_used,
                    "sop": not_used,
                    "digital_twin": not_used,
                    "output": unresolved,
                    "validator": unresolved,
                    "evaluation": unresolved,
                    "replay": {"origin_policy": "fixed-utc-r1", "replay_origin": args.origin},
                },
            },
            "inputs": [
                {
                    "reasoning_input": "normalized_evidence_sequence",
                    "agent": "b1-single-agent",
                    "orchestration": "single_agent",
                    "prompt": prompt,
                },
                {
                    "reasoning_input": "canonical_incident_state",
                    "agent": "b2-single-agent",
                    "projection_version": "b2-current-state-evidence-r1",
                    "orchestration": "single_agent",
                    "prompt": prompt,
                    "initial_state_declarations": {
                        "hypotheses": [],
                        "conflicts": [],
                        "mandatory_missing_information": [],
                        "sop_applicability": [],
                        "digital_twin_context_refs": [],
                        "current_plan": [],
                        "recommendation_verification": None,
                        "risk_severity": {"assessment": "unknown"},
                        "routing_metadata": {
                            "rules_version": "fake-demo-no-routing-r1",
                            "retrieval_count": 0,
                            "replan_count": 0,
                        },
                    },
                },
            ],
            "prompts": [
                {
                    "prompt": prompt,
                    "system_text": "SYNTHETIC FAKE DEMO ONLY. Return the scripted fixture response. No operational decision is requested.",
                }
            ],
            "trace_limits": {
                "max_actions": capture_actions,
                "max_events": 2 * capture_actions,
                "max_total_bytes": 2 * capture_actions * 40000,
                "max_event_bytes": 40000,
                "max_diagnostics_per_action": 4,
                "max_source_links_per_action": 4,
                "max_parent_depth": 4,
            },
        }
    )


async def _demo(args: argparse.Namespace) -> None:
    frozen = _demo_plan(args)
    adapter = FakeInferenceAdapter(
        FakeReply(completion_text=_FAKE_RESPONSE) for _ in frozen.expected_ids()
    )
    common = frozen.pilot_plan.common_factors

    def port_factory(recorder: CallRecorder) -> InferencePort:
        return InferencePort(
            adapter,
            recorder=recorder,
            limits=common.inference.limits,
            clock=lambda: datetime.now(UTC),
            monotonic=time.monotonic,
        )

    runtime = system_environment(
        catalog=load_seed_catalog(args.scenarios),
        prompt=B1Prompt.model_validate(frozen.prompts[0]),
        port_factory=port_factory,
        validator=_FakeOutputCheck(),
        replay_origin=datetime.fromisoformat(common.replay.replay_origin),
        new_id=lambda: "id-" + uuid.uuid4().hex,
    )
    head = await execute_frozen_batch(
        frozen,
        runtime,
        checkpoint_store=FileCheckpointStore(args.checkpoint_store),
        bundle_directory=args.bundles,
    )
    print(
        json.dumps(
            {
                "mode": "synthetic_fake_only",
                "manifest": str(head.directory / "manifest.json"),
                "committed_attempts": len(head.verified.attempts),
                "provider_dispatches_this_invocation": len(adapter.received),
                "quality_metrics": "not_computed",
            }
        )
    )


def _inspection(checked: VerifiedV3Export) -> dict[str, object]:
    """A transient view of retained facts, not a score or comparison result."""
    return {
        "inspection_only": True,
        "resume_authority": False,
        "quality_metrics": "not_computed",
        "notice": (
            "Retained integrity only; recorded completion is not semantic approval, "
            "proof of provider execution, or scientific comparability."
        ),
        "planned_run_count": checked.manifest.planned_run_count,
        "cells": [
            {
                "config_id": config.config_id,
                "configuration": config.configuration,
                "scenario": config.scenario.model_dump(mode="json"),
                "repetition_index": config.repetition_index,
                "config_hash": config.config_hash.model_dump(mode="json"),
                "shared_factors_fingerprint": config.shared_factors_fingerprint.model_dump(
                    mode="json"
                ),
                "run_ids": sorted(
                    attempt.record.run_id for attempt in checked.attempts
                    if attempt.record.config_id == config.config_id
                ),
            }
            for config in sorted(checked.configs, key=lambda item: item.config_id)
        ],
        "attempts": [
            attempt.record.model_dump(mode="json", include={
                "run_id", "config_id", "configuration", "retry_of_run_id", "trace_id",
                "execution_status", "terminal_outcome", "failure_class", "duration_ms",
                "usage", "artifact_refs",
            })
            for attempt in sorted(checked.attempts, key=lambda item: item.record.run_id)
        ],
        "missing_or_unexecuted": [
            item.model_dump(mode="json")
            for item in sorted(checked.manifest.missing_or_unexecuted, key=lambda item: item.config_id)
        ],
        "in_flight": (
            checked.manifest.in_flight.model_dump(mode="json")
            if checked.manifest.in_flight is not None else None
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("verify", help="inspect a bundle; this grants no resume authority")
    verify.add_argument("directory", type=Path)
    inspect = commands.add_parser(
        "inspect", help="display retained attempts and matrix; no scoring or resume authority"
    )
    inspect.add_argument("directory", type=Path)
    fake = commands.add_parser("demo-fake", help="scripted fake B1/B2 execution/checkpoint resume")
    fake.add_argument("--scenarios", type=Path, required=True)
    fake.add_argument("--bundles", type=Path, required=True)
    fake.add_argument("--checkpoint-store", type=Path, required=True)
    fake.add_argument("--batch-id", default="fake-demo-1")
    fake.add_argument("--scenario-id", default="fire-smoke-room-01")
    fake.add_argument("--scenario-version", default="r2")
    fake.add_argument("--variant", choices=EVIDENCE_VARIANTS, default="clean")
    fake.add_argument("--repetitions", type=int, choices=range(1, 11), default=1)
    fake.add_argument("--origin", default="2026-10-24T00:00:00.000000Z")
    args = parser.parse_args()
    try:
        if args.command == "inspect":
            print(json.dumps(_inspection(verify_v3_export(args.directory)), sort_keys=True))
        elif args.command == "verify":
            checked = verify_v3_export(args.directory)
            print(
                json.dumps(
                    {
                        "inspection_only": True,
                        "resume_authority": False,
                        "planned_cells": checked.manifest.planned_run_count,
                        "committed_attempts": len(checked.attempts),
                        "unexecuted_cells": len(checked.manifest.missing_or_unexecuted),
                        "in_flight": checked.manifest.in_flight is not None,
                        "quality_metrics": "not_computed",
                    }
                )
            )
        else:
            asyncio.run(_demo(args))
    except (ArtifactRejectedError, ExportIntegrityError, OSError, ValidationError) as error:
        print(json.dumps({"execution": "blocked", "error_type": type(error).__name__}))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
