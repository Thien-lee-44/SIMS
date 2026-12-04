"""Prepare, run and export a comparison batch."""

import argparse
import asyncio
import json
from collections.abc import Awaitable, Callable
from pathlib import Path

from pydantic import ValidationError
from sqlalchemy.exc import SQLAlchemyError

from incident_platform.common.environment import EnvironmentSettingsError, MissingEnvironmentError
from incident_platform.contracts.baselines import BASELINES
from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.experiments.commands.batch import _allocation
from incident_platform.experiments.commands.campaign_progress import show_progress_message
from incident_platform.experiments.commands.campaign_reports import (
    campaign_status,
    export_campaign_results,
    inspect_saved_campaign,
)
from incident_platform.experiments.commands.campaign_run import run_campaign
from incident_platform.experiments.commands.campaign_setup import (
    CampaignSetupError,
    b4_test_case_ids,
    count_check_cases,
    prepare,
    read_case_selection,
    uses_b4_test_settings,
)
from incident_platform.experiments.inputs.comparison_profile import (
    profile_schema,
)
from incident_platform.experiments.inputs.digital_twin_conditions import (
    DIGITAL_TWIN_CONDITIONS,
)
from incident_platform.experiments.inputs.input_hashes import (
    RUN_INPUT_IDENTITY_MISMATCH,
    ExperimentIdentityError,
    input_mismatch_note,
)
from incident_platform.experiments.inputs.role_hashes import ROLE_SETTINGS_MISMATCH
from incident_platform.experiments.inputs.transport_settings import (
    INSTALLED_MODEL_WORKER,
)
from incident_platform.experiments.runs.batches import (
    durable_rejection_detail,
)
from incident_platform.experiments.runs.call_limits import (
    MODEL_WORKER_RUN_SECONDS,
)
from incident_platform.experiments.runs.plan_errors import (
    planning_parse_rejection,
    planning_rejection,
)
from incident_platform.experiments.runs.selected_cases import MAX_CASE_WORKERS
from incident_platform.experiments.runs.set_up_case import (
    installed_case_tool_registry,
)
from incident_platform.experiments.storage.paired_checkpoints import CheckpointConflictError
from incident_platform.inference import _transformers_tool_worker
from incident_platform.inference.comparison_worker import comparison_worker_identity
from incident_platform.inference.model_reply_progress import (
    watch_responses_progress,
)
from incident_platform.inference.transformers_tool_adapter import (
    MAX_INPUT_CHARS,
    MAX_RESPONSE_BYTES,
    MAX_TIMEOUT_MS,
    MODEL,
)
from incident_platform.inference.transformers_tool_settings import tool_settings_id
from incident_platform.persistence.log_store import open_run_logs
from incident_platform.tools.source_contracts import CASE_SOURCE_TOOL_DECLARATIONS


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("command", choices=("schema", "worker-settings", "prepare", "run", "status", "export"))
    result.add_argument("--work", type=Path)
    result.add_argument("--profile", type=Path)
    result.add_argument("--gemini-model", help="Gemini model ID for the exploratory profile; no profile JSON required.")
    result.add_argument("--openai-model", help="Exact OpenAI GPT model ID; use provider defaults without a profile JSON.")
    result.add_argument("--gemini-resolved-model", help="Expected exact Gemini response modelVersion if it differs from the requested ID.")
    result.add_argument("--max-attempts-per-condition", type=int, help="Set the most new attempts to run in each Digital Twin condition.")
    result.add_argument("--repo", type=Path)
    result.add_argument("--database-env")
    result.add_argument("--key-env")
    result.add_argument("--worker-python", type=Path, help="Python executable for the installed model.")
    result.add_argument("--model-files", type=Path, help="Directory with the checked model files.")
    result.add_argument("--confirm-model-run", action="store_true", help="Start the installed model under the reviewed call limit.")
    result.add_argument("--condition", choices=("both", *DIGITAL_TWIN_CONDITIONS), default="both")
    result.add_argument("--save-replies", action="store_true",
                        help="Save completed model replies in WORK/saved_replies/cases.ndjson with run.")
    result.add_argument("--guidance-settings", type=Path, metavar="FILE",
                        help="Add approved guidance after a saved B4 handoff.")
    result.add_argument("--b4-test-data", dest="b4_test_plan", type=Path, metavar="FILE",
                        help="Use these test cases to check B4 routing.")
    result.add_argument("--b4-deferred-sop", action="store_true",
                        help="Read the selected reported locations before checking the SOP in B4.")
    result.add_argument("--b4-role-basis-echo", action="store_true",
                        help="Ask B4 source replies to include the current state ID.")
    result.add_argument("--b4-summarize-cited-facts", action="store_true",
                        help="Ask B4 to summarize cited facts and keep decisions in the decision fields.")
    result.add_argument("--b4-reported-location-coverage", action="store_true",
                        help="Ask B4 to look up the locations named in smoke reports.")
    result.add_argument("--b4-planner-evidence-handles", action="store_true",
                        help="Show B4 planners short labels for the exact evidence they can cite.")
    result.add_argument("--b4-atomic-claims", action="store_true",
                        help="Ask B4 to put one fact in each claim.")
    result.add_argument("--b4-claim-units", action="store_true",
                        help="Ask B4 to cite one Digital Twin link or SOP finding for each claim.")
    result.add_argument("--b4-case-check", action="store_true",
                        help="Compare the three cases selected for checking B4.")
    result.add_argument("--baseline", action="append", choices=BASELINES,
                        help="Select a baseline to run. Use this flag more than once to select several.")
    result.add_argument("--case-id", action="append", metavar="CASE_ID",
                        help="Select a case with run. Repeat to add cases.")
    result.add_argument("--cell", action="append", metavar="BASELINE:ARM:CASE_ID:REPETITION",
                        help="Select a workflow, Digital Twin setting and case. Use with run.")
    result.add_argument("--standard-cases", dest="standard_cases", action="store_true",
                        help="Use the standard set of ten cases in both conditions with run.")
    result.add_argument("--workers", type=int, choices=range(1, MAX_CASE_WORKERS + 1), default=1,
                        help="Run up to this many independent cases at once with run.")
    result.add_argument("--progress", action="store_true",
                        help="Show setup and case progress on standard error.")
    result.add_argument("--b4-on", type=Path)
    result.add_argument("--b4-off", type=Path)
    result.add_argument("--output", type=Path)
    return result


def _runtime_rejection(error: ValidationError | ArtifactRejectedError) -> dict[str, object]:
    """Keep runtime operator errors distinct from startup and redact inputs/context."""
    if isinstance(error, ValidationError):
        details = error.errors(include_url=False, include_context=False, include_input=False)
        first = details[0] if details else None
        reason = {
            "missing": "schema_missing_field",
            "extra_forbidden": "schema_extra_field",
            "literal_error": "schema_discriminator",
            "union_tag_invalid": "schema_discriminator",
            "union_tag_not_found": "schema_discriminator",
            "string_type": "schema_wrong_type",
            "int_type": "schema_wrong_type",
            "float_type": "schema_wrong_type",
            "bool_type": "schema_wrong_type",
            "list_type": "schema_wrong_type",
            "tuple_type": "schema_wrong_type",
            "dict_type": "schema_wrong_type",
            "model_type": "schema_wrong_type",
        }.get(first["type"] if first is not None else "", "schema_constraint")
        return {
            "status": "blocked",
            "code": "RUNTIME_VALIDATION_ERROR",
            "error_type": "ValidationError",
            "runtime_rejection": planning_rejection(
                reason, first["loc"] if first is not None else (),
            ),
            "fix": "A runtime value failed validation. Check the reported field and reason in the saved work.",
        }
    note = "Check that the file used by the runner matches the saved case and settings."
    if isinstance(error, ExperimentIdentityError):
        mismatch = next((
            item for item in error.violations
            if item.code in (RUN_INPUT_IDENTITY_MISMATCH, ROLE_SETTINGS_MISMATCH) and item.loc
        ), None)
        if mismatch is not None:
            note = input_mismatch_note(mismatch.loc[-1])
    return {
        "status": "blocked",
        "code": "RUNTIME_ARTIFACT_REJECTED",
        "error_type": "ArtifactRejectedError",
        "runtime_rejection": planning_parse_rejection(error),
        "fix": note,
    }


async def _run_with_logs[Result](operation: Callable[[], Awaitable[Result]]) -> Result:
    async with open_run_logs():
        return await operation()


def main(argv: list[str] | None = None) -> int:
    arguments = parser().parse_args(argv)
    arguments.error_stage = "arguments"
    failure: dict[str, object]
    try:
        arguments.case_selection = read_case_selection(arguments)
        b4_selected = uses_b4_test_settings(arguments)
        if b4_selected and (
            arguments.command != "run" or not arguments.case_selection.b4_only
            or not b4_test_case_ids(arguments.case_selection) or arguments.b4_case_check
            or arguments.b4_on is not None or arguments.b4_off is not None
        ):
            raise CampaignSetupError(
                "B4_TEST_SETTINGS_REQUIRE_SELECTED_CASES",
                "Choose B4 cases using --baseline B4 and --case-id, or use --cell. "
                "Supply test settings separately from an approved comparison.",
            )
        if arguments.workers != 1 and arguments.max_attempts_per_condition is not None:
            raise CampaignSetupError("ATTEMPT_LIMIT_NEEDS_ONE_WORKER", "Use one worker with an attempt limit.")
        if arguments.guidance_settings is not None and not b4_selected:
            raise CampaignSetupError("GUIDANCE_REQUIRES_B4_TEST_SETTINGS",
                             "Add guidance settings to a check of selected B4 cases.")
        if arguments.b4_claim_units and not arguments.b4_atomic_claims:
            raise CampaignSetupError("B4_CLAIM_UNITS_REQUIRE_ATOMIC_CLAIMS",
                             "Use --b4-claim-units with --b4-atomic-claims.")
        if arguments.b4_case_check and (arguments.standard_cases or arguments.command not in {"prepare", "run"}):
            raise CampaignSetupError("B4_CASE_CHECK_SCOPE", "Use --b4-case-check with prepare or run and without --standard-cases.")
        if arguments.command != "run" and (arguments.save_replies or arguments.standard_cases
                or arguments.workers != 1 or arguments.b4_on is not None or arguments.b4_off is not None
                or arguments.worker_python is not None or arguments.model_files is not None or arguments.confirm_model_run):
            raise CampaignSetupError("RUN_OPTIONS_REQUIRE_RUN", "Use case selection, replies, workers and approvals with run.")
        if arguments.output is not None and arguments.command != "export":
            raise CampaignSetupError("REPORT_OUTPUT_REQUIRES_EXPORT", "Use --output with export.")
        if arguments.command == "schema":
            print(json.dumps(profile_schema(), sort_keys=True))
            return 0
        if arguments.command == "worker-settings":
            declarations = tuple(sorted(CASE_SOURCE_TOOL_DECLARATIONS, key=lambda tool: tool.name))
            identity = comparison_worker_identity(installed_case_tool_registry(), declarations)
            print(json.dumps({
                "model": MODEL.model_dump(mode="json"),
                "transport": {
                    "kind": INSTALLED_MODEL_WORKER,
                    "limits": {
                        "max_request_bytes": MAX_INPUT_CHARS,
                        "max_response_bytes": MAX_RESPONSE_BYTES,
                    },
                },
                "settings_id": tool_settings_id(identity),
                "settings": {
                    "temperature": 0.0, "top_p": None, "seed": None,
                    "max_output_tokens": _transformers_tool_worker.MAX_OUTPUT_TOKENS,
                },
                "max_timeout_ms": MAX_TIMEOUT_MS,
                "max_run_seconds": MODEL_WORKER_RUN_SECONDS,
            }, sort_keys=True))
            return 0
        if arguments.work is None:
            raise CampaignSetupError(
                "WORK_REQUIRED", "Add --work DIRECTORY to save results outside the repository."
            )
        if arguments.max_attempts_per_condition is not None and (
            arguments.command != "run" or arguments.max_attempts_per_condition < 1
        ):
            raise CampaignSetupError("ATTEMPT_LIMIT_INVALID", "Use a positive --max-attempts-per-condition with run.")
        if arguments.command == "export" and arguments.condition != "both":
            raise CampaignSetupError(
                "EXPORT_REQUIRES_BOTH_CONDITIONS",
                "Leave out --condition to export both conditions.",
            )
        if arguments.command in {"status", "export"} and not (arguments.work / "setup").exists():
            if arguments.command == "status":
                print(json.dumps({"status": "not-prepared", "runtime_verified": False}))
                return 0
            raise CampaignSetupError(
                "SETUP_REQUIRED",
                "Prepare this work directory before exporting; no files were created.",
            )
        arguments.error_stage = "setup"
        setup = prepare(arguments)
        if arguments.command == "prepare":
            result: object = {
                "status": "prepared-not-runtime-verified",
                "planned_cells": sum(len(plan.configs) for plan in setup.plans),
                "allocations": [_allocation(plan) | count_check_cases(plan) for plan in setup.plans],
                "provider_accessed": False,
            }
        elif arguments.command == "run":
            if arguments.progress:
                with watch_responses_progress(lambda event: show_progress_message(
                    "OpenAI transport " + json.dumps(event, sort_keys=True)
                )):
                    final = asyncio.run(_run_with_logs(lambda: run_campaign(setup, arguments)))
            else:
                final = asyncio.run(_run_with_logs(lambda: run_campaign(setup, arguments)))
            print(json.dumps(final, sort_keys=True), flush=True)
            return 1 if final["status"] == "stopped-unresolved" else 0
        elif arguments.command == "export" and (setup.work / "results").exists():
            arguments.error_stage = "report_export"
            output = arguments.output or setup.work / "scores.json"
            if output.resolve().is_relative_to(setup.root) or output.exists() or output.is_symlink():
                raise CampaignSetupError("REPORT_EXISTS", "Choose a new --output file outside the checkout.")
            report = asyncio.run(export_campaign_results(setup, arguments))
            with output.open("x", encoding="utf-8") as handle:
                json.dump(report, handle, sort_keys=True, allow_nan=False)
                handle.write("\n")
            result = {"status": "exported", "output": str(output)}
        elif arguments.command == "export":
            from incident_platform.evaluation.case_review_cli import main as export_main

            rows = asyncio.run(inspect_saved_campaign(setup, arguments))
            arguments.error_stage = "report_export"
            output = arguments.output or setup.work / "scores.json"
            if output.exists():
                raise CampaignSetupError(
                    "REPORT_EXISTS",
                    "Choose a new --output path; original reports are not overwritten.",
                )
            command = [
                "export",
                "--repo",
                str(setup.root),
                "--model-key",
                setup.template.suite_id,
                "--native-plans",
                str(setup.directory / "plans"),
                "--runtime-config",
                str(setup.directory / "runtime.json"),
                "--authority-directory",
                str(setup.work / "private"),
                "--bundle-directory",
                str(setup.work / "bundles"),
                "--output",
                str(output),
            ]
            for repetition in setup.template.repetitions:
                command.extend(("--repetition", str(repetition.repetition_index)))
            for row in rows:
                if "directory" in row:
                    command.extend(
                        (f"--observed-{row['condition']}-archive", str(row["directory"]))
                    )
            export_main(command)
            result = {"status": "exported", "output": str(output), "conditions": rows}
        elif (setup.work / "results").exists():
            arguments.error_stage = "report_export"
            result = campaign_status(setup, arguments)
        else:
            result = asyncio.run(inspect_saved_campaign(setup, arguments))
        print(json.dumps(result, sort_keys=True))
        return 0
    except KeyboardInterrupt:
        print(json.dumps({
            "status": "interrupted",
            "next": "Open the saved results and select unfinished cases in a new work directory.",
        }))
        return 130
    except CampaignSetupError as error:
        failure = {"status": "blocked", "code": error.code, "fix": error.fix}
    except MissingEnvironmentError:
        failure = {
            "status": "blocked",
            "code": "ENVIRONMENT_MISSING",
            "fix": "Fill the variable names saved in setup/runtime.json once in the checkout's ignored .env, or set them in process environment. Explicit empty process values override .env. Never pass secret values as arguments.",
        }
    except EnvironmentSettingsError:
        failure = {
            "status": "blocked",
            "code": "RUN_ENVIRONMENT_INVALID",
            "fix": "Use a regular UTF-8 .env file in the checkout (maximum 64 KiB), without duplicate selected names or malformed dotenv syntax. Do not use symlinks/.env.example or a Modal credential name for Responses.",
        }
    except (ValidationError, ArtifactRejectedError) as error:
        if arguments.error_stage == "campaign_execution":
            failure = _runtime_rejection(error)
        elif arguments.error_stage == "b4_admission":
            failure = {
                "status": "blocked", "code": "B4_APPROVAL_INVALID",
                "fix": "Check the approval file for the selected condition and its saved B4 settings.",
            }
        else:
            failure = {
                "status": "blocked",
                "code": "PROFILE_OR_SETUP_INVALID",
                "fix": "Check the profile schema and original setup files. Keep explicit null values and leave missing fields out. Use a new work directory for changed factors.",
            }
    except CheckpointConflictError:
        failure = {
            "status": "blocked",
            "code": "CHECKPOINT_CONFLICT",
            "fix": "Check the saved results and use a new work directory for another run.",
        }
    except SQLAlchemyError:
        failure = {
            "status": "blocked",
            "code": "DATABASE_UNAVAILABLE",
            "fix": "Check the database environment variable, reachable PostgreSQL and the existing repository schema. No migration is run automatically.",
        }
    except (OSError, ValueError, TypeError, RuntimeError) as error:
        failure = {
            "error_type": type(error).__name__,
            "status": "blocked",
            "code": "RUN_INPUT_OR_SERVICE_REJECTED",
            "fix": {
                "profile_selection": "Check that the selected --profile exists and is readable.",
                "build_run_plan": "Check that the original scenario and source files are present.",
                "saved_plan_revalidation": "Check the saved setup, scenarios and source files. Use a new work directory to build another plan.",
                "runtime_installation": "Check that the saved runtime, database configuration and authority paths belong to this campaign.",
                "checkpoint_inspection": "Check the saved checkpoint and locks against the database that ran the case.",
                "b4_admission": (
                    "Check the B4 approval file for the selected condition and the saved B4 settings. "
                    "Make sure you can read the required source files."
                ),
                "report_export": "Check the output path and the files saved for this run.",
            }.get(
                arguments.error_stage,
                "Inspect the saved results before starting a new run.",
            ),
        }
        if arguments.error_stage == "campaign_execution":
            detail = durable_rejection_detail(error)
            if detail is not None:
                failure["durable_rejection"] = detail
    failure["stage"] = arguments.error_stage
    condition = getattr(arguments, "selected_condition", None)
    if condition is not None and arguments.error_stage != "report_export":
        failure["condition"] = condition
    transport = getattr(arguments, "failed_transport", None)
    if transport is not None:
        failure["transport"] = transport
    print(json.dumps(failure))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
