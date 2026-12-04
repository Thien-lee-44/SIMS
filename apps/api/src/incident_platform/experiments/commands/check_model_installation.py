"""Check the installed model with two scripted inputs."""

import argparse
import asyncio
import json
import platform
import uuid
from datetime import UTC, datetime
from pathlib import Path

from incident_platform.common.content_hash import hash_bytes
from incident_platform.experiments.runs.evidence_attempt import OutputCheck, system_environment
from incident_platform.experiments.runs.prepare_evidence_batch import (
    EvidenceRunPlan,
    build_evidence_run_settings,
)
from incident_platform.experiments.runs.run_evidence_cases import (
    EvidenceAttemptLog,
    run_checked_evidence_batch,
)
from incident_platform.experiments.runs.run_from_evidence import B1Prompt
from incident_platform.experiments.storage.evidence_archive import (
    check_evidence_run_archive,
    save_evidence_results,
)
from incident_platform.experiments.storage.run_records import FACTOR_NOT_USED, SEED_UNSUPPORTED
from incident_platform.inference import _transformers_worker
from incident_platform.inference.model import InferenceLimits, PromptReference
from incident_platform.inference.port import CallRecorder, InferencePort
from incident_platform.inference.transformers_adapter import (
    MAX_INPUT_CHARS,
    MAX_INPUT_TOKENS,
    MAX_OUTPUT_TOKENS,
    MAX_TIMEOUT_MS,
    MODEL,
    TransformersAdapter,
    text_settings_id,
)
from incident_platform.output import (
    OutputContext,
    validate_structured_output,
)
from incident_platform.output.model import OutputKind
from incident_platform.output.validator import BASIC_OUTPUT_CHECK_ID, REPORT_REPLY_FIELDS
from incident_platform.scenario.case_sets import STANDARD_SOURCE_CASES
from incident_platform.scenario.catalog import load_seed_catalog, select_scenario_inputs
from incident_platform.scenario.model import BASE_REPORTS

PROMPT = B1Prompt(
    prompt=PromptReference(prompt_id="installed-model-text-reply", instruction_set="report_for_staff_review"),
    system_text=(
        "Return only one JSON object, no Markdown. Assess the supplied evidence; do not invent "
        "facts or authorize physical actions. Copy run_id and incident_id from the user input. "
        "Use this exact shape, replacing TEXT and EVIDENCE_ID with your assessment and a supplied "
        'evidence_id: {"schema_id":"report_output",'
        '"run_id":"COPY","incident_id":"COPY","state_version":null,'
        '"assessment":{"summary":"TEXT","claims":[{"claim_id":"c1","statement":"TEXT",'
        '"evidence_refs":[{"evidence_id":"EVIDENCE_ID"}]}]},'
        '"recommended_decision":"human_handoff","proposed_actions":[],"unresolved_conflicts":[],'
        '"mandatory_missing_information":[],"outcome":{"status":"human_handoff",'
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


class _ModelOutputCheck:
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
            result.output.outcome.status if result.output is not None else None,
        )


def make_model_check_plan(batch_id: str) -> EvidenceRunPlan:
    absent = {
        "status": FACTOR_NOT_USED,
        "identity": None,
        "version": None,
        "reason": "check text input and output with the installed model",
    }
    return EvidenceRunPlan.model_validate(
        {
            "suite_id": "model_installation_check",
            "batch_id": batch_id,
            "instances": [
                {"scenario_id": sid, "scenario_input_id": report_set, "evidence_variant": BASE_REPORTS}
                for sid, report_set in STANDARD_SOURCE_CASES
            ],
            "repetitions": 1,
            "seeds": [None],
            "seed_policy": "greedy-without-seed",
            "declared_seed_support": SEED_UNSUPPORTED,
            "prompt": PROMPT.prompt.model_dump(),
            "common_factors": {
                "model": MODEL.model_dump(),
                "inference": {
                    "settings": {
                        "settings_id": text_settings_id(),
                        "temperature": 0.0,
                        "top_p": None,
                        "max_output_tokens": MAX_OUTPUT_TOKENS,
                        "seed": None,
                    },
                    "timeout_ms": MAX_TIMEOUT_MS,
                    "limits": LIMITS.model_dump(),
                    "retry": {
                        "policy_version": "no-retry",
                        "max_attempts": 1,
                        "retry_on": [],
                    },
                },
                "tool_registry": absent,
                "sop": absent,
                "digital_twin": absent,
                "output": OutputKind.REPORT,
                "validator": {
                    "status": "resolved",
                    "identity": BASIC_OUTPUT_CHECK_ID,
                    "version": REPORT_REPLY_FIELDS,
                    "reason": None,
                },
                "evaluation": {
                    "status": "unresolved",
                    "identity": None,
                    "version": None,
                    "reason": "this check records whether the installed model can reply",
                },
                "replay": {
                    "origin_policy": "fixed-utc-start",
                    "replay_origin": "2026-10-25T00:00:00.000000Z",
                },
            },
        }
    )


async def run_model_check(*, scenarios: Path, python: Path, model_files: Path, output: Path) -> None:
    adapter = TransformersAdapter(python=python, model_files=model_files)
    catalog = select_scenario_inputs(
        load_seed_catalog(scenarios),
        STANDARD_SOURCE_CASES,
    )
    plan = make_model_check_plan("model_check_" + uuid.uuid4().hex[:12])
    build_evidence_run_settings(plan, catalog)
    output.mkdir(parents=True, exist_ok=False)
    # Save the prompt, settings and worker details before calling the model.
    (output / "plan.json").write_text(plan.model_dump_json(indent=2, exclude_unset=True) + "\n")
    installation_details = {
        "scope": "installed_model_check",
        "worker_kind": _transformers_worker.WORKER_KIND,
        "settings_id": plan.common_factors.inference.settings.settings_id,
        "model": MODEL.model_dump(),
        "model_file_sha256": _transformers_worker.MODEL_FILES,
        "required_runtime_packages": _transformers_worker.RUNTIME,
        "runtime_verification": "each completed worker verifies exact runtime before model loading",
        "implementation_sha256": {
            p.name: hash_bytes(p.read_bytes())
            for p in (
                Path(__file__),
                Path(_transformers_worker.__file__),
                Path(_transformers_worker.__file__).with_name("transformers_adapter.py"),
            )
        },
        "worker_python": _transformers_worker.PYTHON_VERSION,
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
        "compute_cost_reason": "compute cost was not measured",
        "python_executable": str(python.absolute()),
        "model_files": str(model_files.resolve()),
        "notice": "The check tests the structure of text replies.",
    }
    (output / "model_installation.json").write_text(json.dumps(installation_details, indent=2) + "\n")

    def port_factory(recorder: CallRecorder) -> InferencePort:
        return InferencePort(adapter, limits=LIMITS, recorder=recorder)

    environment = system_environment(
        catalog=catalog,
        prompt=PROMPT,
        port_factory=port_factory,
        validator=_ModelOutputCheck(),
        replay_origin=datetime(2026, 10, 25, tzinfo=UTC),
        new_id=lambda: "model_check_" + uuid.uuid4().hex,
    )
    log = EvidenceAttemptLog()
    try:
        await run_checked_evidence_batch(plan, environment, log)
    finally:
        save_evidence_results(
            output / "bundle",
            plan=plan,
            catalog=catalog,
            export_id="model_installation_result",
            created_at=datetime.now(UTC).isoformat(),
            attempts=log.attempts,
        )
        check_evidence_run_archive(output / "bundle")
    print("Saved two model checks. Open the result files to see which calls finished.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-installed-model", action="store_true", required=True)
    parser.add_argument("--scenarios", type=Path, required=True)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--model-files", metavar="DIRECTORY", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    asyncio.run(
        run_model_check(
            scenarios=args.scenarios, python=args.python, model_files=args.model_files, output=args.output
        )
    )


if __name__ == "__main__":
    main()
