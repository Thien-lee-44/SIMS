"""Run the B1 evidence check on Modal for the selected cases."""

import argparse
import asyncio
import json
import os
import platform
import uuid
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from pydantic import SecretStr

from incident_platform.common.content_hash import hash_bytes
from incident_platform.experiments.commands.check_model_installation import _ModelOutputCheck
from incident_platform.experiments.runs.evidence_attempt import system_environment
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
from incident_platform.inference import modal_chat
from incident_platform.inference.modal_chat import ModalChatAdapter, ModalChatLimits
from incident_platform.inference.model import (
    GenerationSettings,
    InferenceLimits,
    ModelIdentity,
    PromptReference,
)
from incident_platform.inference.port import CallRecorder, InferencePort
from incident_platform.output.model import OutputKind
from incident_platform.output.validator import BASIC_OUTPUT_CHECK_ID, REPORT_REPLY_FIELDS
from incident_platform.scenario.case_sets import (
    EXTENDED_CASE_SET,
    case_set_sources,
    select_case_set,
)
from incident_platform.scenario.catalog import load_seed_catalog
from incident_platform.scenario.variants import EVIDENCE_VARIANTS
from incident_platform.tools.executor import ToolRegistry

PROFILE_ID = "modal-b1-evidence-check"
EXPECTED_CALLS = 48
MAX_OUTPUT_TOKENS = 1024
TIMEOUT_MS = 120_000
REQUESTED_MODEL_ID = "cx/gpt-6-luna"
ALLOWED_RESOLVED_MODEL_IDS = ("gpt-6-luna",)
REQUIRED_ENVIRONMENT = ("MODAL_ENDPOINT_URL", "MODAL_BEARER_TOKEN", "MODAL_MODEL_ID")

PROMPT = B1Prompt(
    prompt=PromptReference(prompt_id="modal-b1-evidence-reply", instruction_set="assess_evidence_and_list_open_issues"),
    system_text=(
        "Return only one JSON object, no Markdown. Assess the supplied evidence; do not invent "
        "facts or authorize physical actions. Copy run_id and incident_id from the user input. "
        "Use this exact shape, replacing TEXT and EVIDENCE_ID with your assessment and a "
        "supplied evidence_id: "
        '{"schema_id":"report_output",'
        '"run_id":"COPY","incident_id":"COPY","state_version":null,'
        '"assessment":{"summary":"TEXT","claims":[{"claim_id":"c1",'
        '"statement":"TEXT","evidence_refs":[{"evidence_id":"EVIDENCE_ID"}]}]},'
        '"recommended_decision":"human_handoff","proposed_actions":[],'
        '"unresolved_conflicts":[{"conflict_id":"conflict-1",'
        '"propositions":["TEXT","TEXT"],'
        '"evidence_refs":[{"evidence_id":"EVIDENCE_ID"}]}],'
        '"mandatory_missing_information":[{"missing_information_id":"missing-1",'
        '"question":"TEXT","required_by":"TEXT",'
        '"evidence_refs":[{"evidence_id":"EVIDENCE_ID"}]}],'
        '"outcome":{"status":"human_handoff","reason":"TEXT",'
        '"operator_decision_requested":"Review the incident evidence."}} '
        "Use [] when there is no unresolved conflict or mandatory missing information. Never "
        "put a string directly inside unresolved_conflicts or mandatory_missing_information; "
        "every nonempty item must be an object with exactly the fields shown above."
    ),
)
INFERENCE_LIMITS = InferenceLimits(
    max_input_chars=100_000,
    max_tools=1,
    max_output_chars=32_768,
    max_tool_requests=1,
    max_timeout_ms=TIMEOUT_MS,
)
TRANSPORT_LIMITS = ModalChatLimits(
    max_request_bytes=262_144,
    max_response_bytes=262_144,
    max_output_tokens=MAX_OUTPUT_TOKENS,
    max_timeout_ms=TIMEOUT_MS,
)


def environment_profile() -> tuple[str, SecretStr, str]:
    """Read the three explicit values without logging or keeping the credential."""
    values = {name: os.environ.get(name) for name in REQUIRED_ENVIRONMENT}
    missing = [name for name, value in values.items() if value is None or not value.strip()]
    if missing:
        raise ValueError("missing required environment variables: " + ", ".join(missing))
    endpoint = values["MODAL_ENDPOINT_URL"]
    token = values["MODAL_BEARER_TOKEN"]
    model_id = values["MODAL_MODEL_ID"]
    assert endpoint is not None and token is not None and model_id is not None
    if token.startswith("Bearer "):
        raise ValueError("MODAL_BEARER_TOKEN must contain the token only")
    if model_id != REQUESTED_MODEL_ID:
        raise ValueError(
            f"MODAL_MODEL_ID must match the saved settings for this run ({REQUESTED_MODEL_ID!r})"
        )
    return endpoint, SecretStr(token), model_id


def build_adapter(
    *, endpoint_url: str, api_key: SecretStr, model_id: str
) -> tuple[ModalChatAdapter, GenerationSettings, ModelIdentity]:
    model = ModelIdentity(
        provider="modal",
        model_id=model_id,
        revision=None,
        revision_status="provider_managed",
    )
    requested_settings = GenerationSettings(
        settings_id="requested_settings",
        temperature=0.0,
        top_p=None,
        max_output_tokens=MAX_OUTPUT_TOKENS,
        seed=None,
    )
    adapter = ModalChatAdapter(
        endpoint_url=endpoint_url,
        allowed_endpoint_urls=(endpoint_url,),
        api_key=api_key,
        model=model,
        output_token_field="max_tokens",
        allowed_resolved_model_ids=ALLOWED_RESOLVED_MODEL_IDS,
        registry=ToolRegistry([]),
        catalog=(),
        limits=TRANSPORT_LIMITS,
        enable_thinking=None,
        reasoning_effort=None,
        endpoint_kind="api_base",
        transport_security="loopback_http",
    )
    settings = GenerationSettings(
        **(
            requested_settings.model_dump()
            | {"settings_id": adapter.settings_id(requested_settings)}
        )
    )
    return adapter, settings, model


def modal_call_plan(
    batch_id: str, *, model: ModelIdentity, settings: GenerationSettings
) -> EvidenceRunPlan:
    absent = {
        "status": FACTOR_NOT_USED,
        "identity": None,
        "version": None,
        "reason": "check B1 text replies from Modal",
    }
    return EvidenceRunPlan.model_validate(
        {
            "suite_id": "modal-b1-evidence-run",
            "batch_id": batch_id,
            "instances": [
                {
                    "scenario_id": scenario_id,
                    "scenario_input_id": scenario_input_id,
                    "evidence_variant": variant,
                }
                for scenario_id, scenario_input_id in case_set_sources(EXTENDED_CASE_SET)
                for variant in EVIDENCE_VARIANTS
            ],
            "repetitions": 1,
            "seeds": [None],
            "seed_policy": "no-seed-requested",
            "declared_seed_support": SEED_UNSUPPORTED,
            "prompt": PROMPT.prompt.model_dump(),
            "common_factors": {
                "model": model.model_dump(),
                "inference": {
                    "settings": settings.model_dump(),
                    "timeout_ms": TIMEOUT_MS,
                    "limits": INFERENCE_LIMITS.model_dump(),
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
                    "reason": "this check records whether Modal can reply",
                },
                "replay": {
                    "origin_policy": "fixed-utc-start",
                    "replay_origin": "2026-11-07T00:00:00.000000Z",
                },
            },
        }
    )


async def run_modal_calls(*, scenarios: Path, output: Path) -> dict[str, object]:
    endpoint, api_key, model_id = environment_profile()
    adapter, settings, model = build_adapter(
        endpoint_url=endpoint, api_key=api_key, model_id=model_id
    )
    catalog = select_case_set(load_seed_catalog(scenarios), name=EXTENDED_CASE_SET)
    batch_id = "modal-b1-" + uuid.uuid4().hex[:12]
    plan = modal_call_plan(batch_id, model=model, settings=settings)
    configs = build_evidence_run_settings(plan, catalog)
    if len(configs) != EXPECTED_CALLS:
        raise ValueError(f"preflight expected {EXPECTED_CALLS} calls, got {len(configs)}")

    output.mkdir(parents=True, exist_ok=False)
    (output / "plan.json").write_text(
        plan.model_dump_json(indent=2, exclude_unset=True) + "\n", encoding="utf-8"
    )
    transport_identity = adapter.transport_identity(settings)
    run_setup = {
        "scope": "modal_b1_evidence_check",
        "profile_id": PROFILE_ID,
        "release_id": EXTENDED_CASE_SET,
        "model": model.model_dump(mode="json"),
        "allowed_resolved_model_ids": list(ALLOWED_RESOLVED_MODEL_IDS),
        "transport_identity": transport_identity,
        "host_platform": platform.platform(),
        "python_version": platform.python_version(),
        "max_calls": EXPECTED_CALLS,
        "retries": 0,
        "deadline_ms": TIMEOUT_MS,
        "prompt": PROMPT.model_dump(mode="json"),
        "credential_source": "MODAL_BEARER_TOKEN process environment; value not saved",
        "implementation_sha256": {
            Path(__file__).name: hash_bytes(Path(__file__).read_bytes()),
            "modal_chat.py": hash_bytes(Path(modal_chat.__file__).read_bytes()),
        },
        "notice": (
            "This command checks the reply fields. "
            "Use separately reviewed results to judge decisions or compare baselines."
        ),
    }
    (output / "run_setup.json").write_text(
        json.dumps(run_setup, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    def port_factory(recorder: CallRecorder) -> InferencePort:
        return InferencePort(adapter, limits=INFERENCE_LIMITS, recorder=recorder)

    environment = system_environment(
        catalog=catalog,
        prompt=PROMPT,
        port_factory=port_factory,
        validator=_ModelOutputCheck(),
        replay_origin=datetime(2026, 11, 7, tzinfo=UTC),
        new_id=lambda: "modal-" + uuid.uuid4().hex,
    )
    log = EvidenceAttemptLog()
    try:
        await run_checked_evidence_batch(plan, environment, log)
    finally:
        save_evidence_results(
            output / "bundle",
            plan=plan,
            catalog=catalog,
            export_id=batch_id + "-export",
            created_at=datetime.now(UTC).isoformat(),
            attempts=log.attempts,
        )
        check_evidence_run_archive(output / "bundle")

    status_counts = Counter(attempt.record.execution_status for attempt in log.attempts)
    failure_counts = Counter(
        attempt.record.failure_class
        for attempt in log.attempts
        if attempt.record.failure_class is not None
    )
    summary: dict[str, object] = {
        "profile_id": PROFILE_ID,
        "batch_id": batch_id,
        "planned_calls": EXPECTED_CALLS,
        "recorded_attempts": len(log.attempts),
        "status_counts": dict(sorted(status_counts.items())),
        "failure_counts": dict(sorted(failure_counts.items())),
        "bundle_verified": True,
        "quality_claim": False,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--call-modal-api", action="store_true", required=True)
    parser.add_argument("--scenarios", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    summary = asyncio.run(run_modal_calls(scenarios=args.scenarios, output=args.output))
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
