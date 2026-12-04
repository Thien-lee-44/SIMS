"""Run a scripted B1/B2 comparison or inspect its saved results."""

import argparse
import asyncio
import json
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from pydantic import ValidationError

from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.contracts.incident_reply import HUMAN_HANDOFF
from incident_platform.experiments.inputs.paired_plan import PairedRunPlan
from incident_platform.experiments.inputs.reasoning_input import RUN_INPUT_INCIDENT_STATE
from incident_platform.experiments.runs.evidence_attempt import OutputCheck, system_environment
from incident_platform.experiments.runs.paired_execution import (
    PAIRED_RESULT_DIRECTORY,
    run_paired_batch,
)
from incident_platform.experiments.runs.run_from_evidence import B1Prompt
from incident_platform.experiments.storage.batch_export import ExportIntegrityError
from incident_platform.experiments.storage.paired_archive import (
    CheckedRawAndStateExport,
    check_saved_paired_runs,
)
from incident_platform.experiments.storage.paired_checkpoints import FileCheckpointStore
from incident_platform.experiments.storage.run_records import (
    FACTOR_NOT_USED,
    SEED_UNKNOWN,
    SEED_UNSUPPORTED,
)
from incident_platform.inference import FakeInferenceAdapter, FakeReply, InferencePort
from incident_platform.inference.port import CallRecorder
from incident_platform.output.model import OutputKind
from incident_platform.scenario.case_sets import REPORTS_WITH_COPIES, SMOKE_IN_ROOM
from incident_platform.scenario.catalog import ValidatedCatalog, load_seed_catalog
from incident_platform.scenario.model import BASE_REPORTS
from incident_platform.scenario.run import select_scenario_run
from incident_platform.scenario.variants import EVIDENCE_VARIANTS

_FAKE_RESPONSE = '{"test_reply":true}'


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
            violation_codes=() if completion_text == _FAKE_RESPONSE else ("UNEXPECTED_TEST_REPLY",),
            final_outcome=HUMAN_HANDOFF if completion_text == _FAKE_RESPONSE else None,
        )


def _demo_plan(
    args: argparse.Namespace, *, catalog: ValidatedCatalog | None = None,
) -> PairedRunPlan:
    source = select_scenario_run(
        catalog if catalog is not None else load_seed_catalog(args.scenarios),
        args.scenario_id, args.scenario_input_id, args.variant
    )
    # Count one action per delivery and one call to the scripted model.
    max_trace_actions = len(source.events) + 1
    prompt = {"prompt_id": "scripted-pair-check", "instruction_set": "check-the-case"}
    not_used = {
        "status": FACTOR_NOT_USED,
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
    return PairedRunPlan.model_validate(
        {
            "case_plan": {
                "suite_id": "report_and_state_check",
                "batch_id": args.batch_id,
                "instances": [
                    {
                        "scenario_id": args.scenario_id,
                        "scenario_input_id": args.scenario_input_id,
                        "evidence_variant": args.variant,
                    }
                ],
                "repetitions": args.repetitions,
                "seeds": [None] * args.repetitions,
                "seed_policy": "no-seed-requested",
                "declared_seed_support": SEED_UNSUPPORTED,
                "prompt": prompt,
                "common_factors": {
                    "model": {
                        "provider": "fake",
                        "model_id": "fixed_test_reply",
                        "revision": None,
                        "revision_status": "unavailable",
                    },
                    "inference": {
                        "settings": {
                            "settings_id": "scripted-replies",
                            "temperature": 0.0,
                            "top_p": None,
                            "max_output_tokens": 1024,
                            "seed": None,
                        },
                        "timeout_ms": 5000,
                        "retry": {
                            "policy_version": "no-retry",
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
                    "output": OutputKind.STATE,
                    "validator": unresolved,
                    "evaluation": unresolved,
                    "replay": {"origin_policy": "fixed-utc-start", "replay_origin": args.origin},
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
                    "reasoning_input": RUN_INPUT_INCIDENT_STATE,
                    "agent": "b2-single-agent",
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
                        "risk_severity": {"assessment": SEED_UNKNOWN},
                        "routing_metadata": {
                            "rule_set": "single_agent",
                            "retrieval_count": 0,
                            "replan_count": 0,
                        },
                    },
                },
            ],
            "prompts": [
                {
                    "prompt": prompt,
                    "system_text": "Return the reply saved for this test case.",
                }
            ],
            "trace_limits": {
                "max_actions": max_trace_actions,
                "max_events": 2 * max_trace_actions,
                "max_total_bytes": 2 * max_trace_actions * 40000,
                "max_event_bytes": 40000,
                "max_issues_per_action": 4,
                "max_source_links_per_action": 4,
                "max_parent_depth": 4,
            },
        }
    )


async def _demo(args: argparse.Namespace) -> None:
    plan = _demo_plan(args)
    adapter = FakeInferenceAdapter(
        FakeReply(completion_text=_FAKE_RESPONSE) for _ in plan.expected_ids()
    )
    common = plan.case_plan.common_factors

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
        prompt=B1Prompt.model_validate(plan.prompts[0]),
        port_factory=port_factory,
        validator=_FakeOutputCheck(),
        replay_origin=datetime.fromisoformat(common.replay.replay_origin),
        new_id=lambda: "id-" + uuid.uuid4().hex,
    )
    head = await run_paired_batch(
        plan,
        runtime,
        checkpoint_store=FileCheckpointStore(args.checkpoint_store),
        bundle_directory=args.bundles,
    )
    print(
        json.dumps(
            {
                "mode": "synthetic_fake_only",
                "manifest": str(head.directory.parent / PAIRED_RESULT_DIRECTORY / "manifest.json"),
                "checkpoint_manifest": str(head.directory / "manifest.json"),
                "committed_attempts": len(head.verified.attempts),
                "provider_dispatches_this_invocation": len(adapter.received),
                "quality_metrics": "not_computed",
            }
        )
    )


def _inspection(checked: CheckedRawAndStateExport) -> dict[str, object]:
    """A transient view of saved facts, not a score or comparison result."""
    return {
        "inspection_only": True,
        "resume_authority": False,
        "quality_metrics": "not_computed",
        "notice": (
            "This checks the saved records. Recorded completion is not semantic approval, "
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
                "comparison_inputs_hash": config.comparison_inputs_hash.model_dump(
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
                "execution_status", "final_outcome", "failure_class", "duration_ms",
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("verify", help="inspect a bundle; this grants no resume authority")
    verify.add_argument("directory", type=Path)
    inspect = commands.add_parser(
        "inspect", help="show saved attempts and planned cases"
    )
    inspect.add_argument("directory", type=Path)
    fake = commands.add_parser("demo-fake", help="scripted fake B1/B2 execution/checkpoint resume")
    fake.add_argument("--scenarios", type=Path, required=True)
    fake.add_argument("--bundles", type=Path, required=True)
    fake.add_argument("--checkpoint-store", type=Path, required=True)
    fake.add_argument("--batch-id", default="paired_test_run")
    fake.add_argument("--scenario-id", default=SMOKE_IN_ROOM)
    fake.add_argument("--scenario-input-id", default=REPORTS_WITH_COPIES)
    fake.add_argument("--variant", choices=EVIDENCE_VARIANTS, default=BASE_REPORTS)
    fake.add_argument("--repetitions", type=int, choices=range(1, 11), default=1)
    fake.add_argument("--origin", default="2026-10-24T00:00:00.000000Z")
    args = parser.parse_args(argv)
    try:
        if args.command == "inspect":
            print(json.dumps(_inspection(check_saved_paired_runs(args.directory)), sort_keys=True))
        elif args.command == "verify":
            checked = check_saved_paired_runs(args.directory)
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
