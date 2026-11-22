"""Explicit two-call local-model engineering smoke, not a quality experiment."""

import argparse
import asyncio
import hashlib
import json
import platform
import uuid
from datetime import UTC, datetime
from pathlib import Path

from incident_platform.experiments.b1 import B1Prompt
from incident_platform.experiments.pilot_archive import (
    verify_batch_export_v2,
    write_batch_export_v2,
)
from incident_platform.experiments.pilot_batch import PilotBatchPlanV2, plan_configs_v2
from incident_platform.experiments.pilot_runner import InMemoryAttemptLogV2, run_b1_batch_v2
from incident_platform.experiments.runner import OutputCheck, system_environment
from incident_platform.inference import _local_worker
from incident_platform.inference.local_transformers import (
    MAX_INPUT_CHARS,
    MAX_INPUT_TOKENS,
    MAX_OUTPUT_TOKENS,
    MAX_TIMEOUT_MS,
    MODEL,
    PROFILE_VERSION,
    LocalTransformersAdapter,
)
from incident_platform.inference.model import InferenceLimits, PromptReference
from incident_platform.inference.port import CallRecorder, InferencePort
from incident_platform.output import (
    STRUCTURED_OUTPUT_VALIDATOR_VERSION,
    OutputContext,
    validate_structured_output,
)
from incident_platform.scenario.catalog import load_seed_catalog, select_catalog_release

PROMPT = B1Prompt(
    prompt=PromptReference(prompt_id="local-smoke-output1", prompt_version="r1"),
    system_text=(
        "Return only one JSON object, no Markdown. Assess the supplied evidence; do not invent "
        "facts or authorize physical actions. Copy run_id and incident_id from the user input. "
        "Use this exact shape, replacing TEXT and EVIDENCE_ID with your assessment and a supplied "
        'evidence_id: {"schema_id":"structured_output","schema_version":"1.0.0",'
        '"run_id":"COPY","incident_id":"COPY","state_version":null,'
        '"assessment":{"summary":"TEXT","claims":[{"claim_id":"c1","statement":"TEXT",'
        '"evidence_refs":[{"evidence_id":"EVIDENCE_ID"}]}]},'
        '"recommended_decision":"human_handoff","proposed_actions":[],"unresolved_conflicts":[],'
        '"mandatory_missing_information":[],"terminal":{"status":"human_handoff",'
        '"reason":"TEXT","operator_decision_requested":"Review the incident evidence."}}'
    ),
)
LIMITS = InferenceLimits(
    max_input_chars=MAX_INPUT_CHARS,
    max_tools=1,
    max_output_chars=32768,
    max_tool_requests=1,
    max_timeout_ms=MAX_TIMEOUT_MS,
)


class _PilotValidator:
    def validate(
        self,
        completion_text: str,
        *,
        run_id: str,
        incident_id: str,
        delivered_evidence_ids: frozenset[str],
    ) -> OutputCheck:
        result = validate_structured_output(
            completion_text,
            OutputContext(
                run_id=run_id,
                incident_id=incident_id,
                state_version=None,
                delivered_evidence_ids=delivered_evidence_ids,
                max_raw_output_chars=32768,
            ),
        )
        return OutputCheck(
            result.is_valid,
            tuple(v.code for v in result.violations),
            result.output.terminal.status if result.output is not None else None,
        )


def smoke_plan(batch_id: str) -> PilotBatchPlanV2:
    absent = {
        "status": "not_applicable",
        "identity": None,
        "version": None,
        "reason": "text-only engineering smoke; no tools or source authority",
    }
    return PilotBatchPlanV2.model_validate(
        {
            "suite_id": "local-model-activation",
            "batch_id": batch_id,
            "instances": [
                {"scenario_id": sid, "scenario_version": "r2", "evidence_variant": "clean"}
                for sid in ("fire-smoke-room-01", "equipment-ahu-fan-fault-01")
            ],
            "repetitions": 1,
            "seeds": [None],
            "seed_policy": "local-greedy-no-seed-r1",
            "declared_seed_support": "unsupported",
            "prompt": PROMPT.prompt.model_dump(),
            "common_factors": {
                "model": MODEL.model_dump(),
                "inference": {
                    "settings": {
                        "settings_version": PROFILE_VERSION,
                        "temperature": 0.0,
                        "top_p": None,
                        "max_output_tokens": MAX_OUTPUT_TOKENS,
                        "seed": None,
                    },
                    "timeout_ms": MAX_TIMEOUT_MS,
                    "limits": LIMITS.model_dump(),
                    "retry": {
                        "policy_version": "local-no-retry-r1",
                        "max_attempts": 1,
                        "retry_on": [],
                    },
                },
                "tool_registry": absent,
                "sop": absent,
                "digital_twin": absent,
                "output": {
                    "status": "resolved",
                    "identity": "structured_output",
                    "version": "1.0.0",
                    "reason": None,
                },
                "validator": {
                    "status": "resolved",
                    "identity": STRUCTURED_OUTPUT_VALIDATOR_VERSION,
                    "version": "r1",
                    "reason": None,
                },
                "evaluation": {
                    "status": "unresolved",
                    "identity": None,
                    "version": None,
                    "reason": "engineering smoke does not establish model quality",
                },
                "replay": {
                    "origin_policy": "fixed-utc-r1",
                    "replay_origin": "2026-10-25T00:00:00.000000Z",
                },
            },
        }
    )


async def execute_smoke(*, scenarios: Path, python: Path, snapshot: Path, output: Path) -> None:
    adapter = LocalTransformersAdapter(python=python, snapshot=snapshot)
    catalog = select_catalog_release(
        load_seed_catalog(scenarios),
        (
            ("fire-smoke-room-01", "r2"),
            ("equipment-ahu-fan-fault-01", "r2"),
        ),
    )
    plan = smoke_plan("local-" + uuid.uuid4().hex[:12])
    plan_configs_v2(plan, catalog)
    output.mkdir(parents=True, exist_ok=False)
    # Freeze the actual prompt, settings and transport/runtime provenance before any model call.
    (output / "plan.json").write_text(plan.model_dump_json(indent=2, exclude_unset=True) + "\n")
    provenance = {
        "scope": "real-local-model-engineering-only",
        "profile_version": PROFILE_VERSION,
        "model": MODEL.model_dump(),
        "model_file_sha256": _local_worker.MODEL_FILES,
        "required_runtime_packages": _local_worker.RUNTIME,
        "runtime_verification": "each completed worker verifies exact runtime before model loading",
        "implementation_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                Path(__file__),
                Path(_local_worker.__file__),
                Path(_local_worker.__file__).with_name("local_transformers.py"),
            )
        },
        "worker_python": "3.12.14",
        "host_platform": platform.platform(),
        "device": "cpu",
        "dtype": "float32",
        "threads": 2,
        "interop_threads": 1,
        "max_input_tokens": MAX_INPUT_TOKENS,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "max_calls": 2,
        "retries": 0,
        "deadline_ms": MAX_TIMEOUT_MS,
        "do_sample": False,
        "num_beams": 1,
        "use_cache": True,
        "trust_remote_code": False,
        "local_files_only": True,
        "use_safetensors": True,
        "prompt": PROMPT.model_dump(),
        "paid_provider_requests": 0,
        "compute_cost": None,
        "compute_cost_reason": "not measured; local compute is not free",
        "python_executable": str(python.absolute()),
        "snapshot": str(snapshot.resolve()),
        "notice": "Output1 structural validation only; no semantic/tool/EVAL/comparability claim.",
    }
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")

    def port_factory(recorder: CallRecorder) -> InferencePort:
        return InferencePort(adapter, limits=LIMITS, recorder=recorder)

    environment = system_environment(
        catalog=catalog,
        prompt=PROMPT,
        port_factory=port_factory,
        validator=_PilotValidator(),
        replay_origin=datetime(2026, 10, 25, tzinfo=UTC),
        new_id=lambda: "local-" + uuid.uuid4().hex,
    )
    log = InMemoryAttemptLogV2()
    try:
        await run_b1_batch_v2(plan, environment, log)
    finally:
        write_batch_export_v2(
            output / "bundle",
            plan=plan,
            catalog=catalog,
            export_id="local-smoke-export",
            created_at=datetime.now(UTC).isoformat(),
            attempts=log.attempts,
        )
        verify_batch_export_v2(output / "bundle")
    print("Retained real local smoke: two planned attempts; inspect failures, not model quality.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute-local", action="store_true", required=True)
    parser.add_argument("--scenarios", type=Path, required=True)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(
        execute_smoke(
            scenarios=args.scenarios, python=args.python, snapshot=args.snapshot, output=args.output
        )
    )


if __name__ == "__main__":
    main()
