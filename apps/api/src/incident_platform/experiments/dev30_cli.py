"""Small operator front end; all execution and scoring remain in the native runner."""

import argparse
from contextlib import nullcontext
import asyncio
import json
import re
import sys
from collections.abc import Awaitable, Callable
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from time import monotonic

from pydantic import SecretStr, ValidationError
from sqlalchemy.exc import SQLAlchemyError

from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.evaluation.dev30_gold import (
    RETAINED_GOLD3_REVIEWS,
    Dev30GoldSelection,
    RetainedGold3ReviewSource,
    load_dev30_gold,
)
from incident_platform.evaluation.dev30_scoring import score_dev30_observed_attempt
from incident_platform.evaluation.metrics import ScoringInputError
from incident_platform.persistence.observed_route_diagnostics import RouteDiagnostic, failure_location
from incident_platform.tracing.model import FinishedEvent, RoutingResult, VerificationResult
from incident_platform.tracing.source_context_diagnostics import observe_source_context
from incident_platform.experiments.b4_sandbox_routing import (
    B4SandboxFixture,
    apply_b4_sandbox_profile,
    load_b4_sandbox_fixture,
)
from incident_platform.experiments.dev30_catalog import DEV10_CASE_IDS
from incident_platform.experiments.dev30_environment import (
    LocalEnvironmentError,
    MissingEnvironmentError,
    RuntimeEnvironment,
    default_provider_key,
)
from incident_platform.experiments.dev30_response_review import open_response_review, write_response_review
from incident_platform.experiments.dev30_verdict_review import verification_summary
from incident_platform.experiments.dev30_final_only import (
    FINAL_ONLY_BASELINES,
    CellProgress,
    FinalOnlyPendingError,
    B4FinalCell,
    b4_final_cell_key,
    exact_b4_final_cells,
    final_only_conditions,
    run_final_only,
    FinalCell,
    exact_final_cells,
    final_cell_key,
    selected_final_cells,
    source_tool_failure,
)
from incident_platform.experiments.dev30_profile import (
    gemini_exploratory_template,
    load_profile,
    openai_defaults_template,
    profile_schema,
)
from incident_platform.experiments.observed_campaign_checkpoint import observed_checkpoint_directory
from incident_platform.experiments.observed_campaign_cli import _allocation
from incident_platform.experiments.observed_campaign_runner import (
    ObservedCampaignPendingError,
    ObservedCampaignProgress,
    OwnedObservedCampaignProducer,
    durable_acceptance_detail,
    durable_rejection_detail,
)
from incident_platform.experiments.observed_native_archive import (
    InspectedObservedArchive,
    ObservedNativeAttempt,
)
from incident_platform.experiments.observed_native_plan import (
    ObservedCampaignTemplate,
    apply_dev30_b4_pilot_scope,
    build_b4_diagnostic_plans,
    build_observed_plans,
    dev30_campaign_scope,
    load_observed_template,
    read_observed_plans,
)
from incident_platform.experiments.observed_native_records import (
    ObservedNativeConfig,
    ObservedNativePlan,
    exact,
)
from incident_platform.experiments.observed_planning_diagnostics import (
    planning_parse_rejection,
    planning_rejection,
    retained_planning_rejection,
)
from incident_platform.experiments.observed_runtime_installation import (
    ObservedBatchAllocation,
    ObservedRuntimeConfig,
    install_observed_campaign,
)
from incident_platform.experiments.observed_runtime_types import ObservedCampaignInstallation
from incident_platform.experiments.observed_transport import (
    OPENAI_BOUNDED_TOOLS_POLICIES,
    OPENAI_DEFAULTS_POLICY,
    OPENAI_MODEL_DEFAULTS_POLICY,
    OPENAI_REQUIRED_CLAIMS_POLICY,
    OPENAI_SOURCE_EXPOSURE_POLICY,
    ObservedGeminiTransport,
    ObservedModalTransport,
    ObservedResponsesTransport,
    ObservedTransportDeclaration,
)
from incident_platform.experiments.paired_archive import _publish
from incident_platform.experiments.records import FactorReference
from incident_platform.output.observed_context import observed_policy_version
from incident_platform.experiments.paired_checkpoint import CheckpointConflictError
from incident_platform.tracing.source_context_diagnostics import observe_source_context
from incident_platform.inference.gemini_generate_content import validate_gemini_model_id
from incident_platform.inference.transport_diagnostics import observe_openai_transport, transport_observation_enabled
from incident_platform.inference.model import STATUS_ERROR_CODES
from incident_platform.inference.port import OPENAI_RESPONSE_REJECTION_SUBTYPES_V1

_FINAL_ONLY_SLOW_NOTICE_SECONDS = 120


def _progress(message: str) -> None:
    try:
        print(f"[DEV30] {message}", file=sys.stderr, flush=True)
    except OSError:
        # A closed diagnostic stream must not interrupt checkpoint settlement.
        pass


def _meter(completed: int, total: int) -> str:
    width = 20
    filled = min(width, completed * width // max(total, 1))
    return f"[{'#' * filled}{'.' * (width - filled)}] {completed}/{total}"


def _planning_progress(phase: str, completed: int, total: int) -> None:
    _progress(f"Plan {phase} {_meter(completed, total)} (no provider calls)")


def _campaign_progress(event: ObservedCampaignProgress) -> None:
    prefix = f"DT-{event.condition} {event.phase} {_meter(event.retained_cells, event.planned_cells)}"
    if event.kind == "start":
        _progress(f"{prefix} recorded cells; starting or resuming")
    elif event.kind == "attempt-start":
        _progress(f"{prefix}: {event.baseline} {event.case_id} starting")
    elif event.kind == "acceptance-failure":
        detail = durable_acceptance_detail(event.acceptance_failure)
        if detail is not None:
            _progress(f"{prefix}: {event.baseline} {event.case_id} acceptance failure: {detail}")
    else:
        outcome = event.status or "unknown"
        details = ", ".join(value for value in (event.failure_class, event.provider_code) if value)
        if details:
            outcome += f" ({details})"
        _progress(
            f"{prefix}: {event.baseline} {event.case_id} {outcome}; "
            f"model calls: {event.model_calls}"
        )


def _openai_http_progress(status: int | None) -> None:
    if status is None:
        _progress("OpenAI: sending Responses API request")
    elif status == 429:
        _progress("OpenAI HTTP 429: check rate limits or credit under API Billing")
    elif status in (401, 403):
        _progress(f"OpenAI HTTP {status}: check the API key and project/model access")
    else:
        _progress(f"OpenAI HTTP {status}")


class SetupError(Exception):
    def __init__(self, code: str, fix: str) -> None:
        super().__init__(code)
        self.code, self.fix = code, fix


class B4ReviewRequired(Exception):
    """A presentation boundary only; never an admission to the native B4 gate."""


@dataclass(frozen=True)
class Setup:
    root: Path
    work: Path
    template: ObservedCampaignTemplate
    runtime: ObservedRuntimeConfig
    plans: tuple[ObservedNativePlan, ObservedNativePlan]
    b4_sandbox_fixture: B4SandboxFixture | None = None

    @property
    def directory(self) -> Path:
        return self.work / "setup"


def _pilot_denominators(plan: ObservedNativePlan) -> dict[str, object]:
    scope = dev30_campaign_scope(plan.configs[0].suite_id)
    if scope == "dev30":
        return {}
    b4 = sum(config.configuration == "B4" for config in plan.configs)
    return {
        "campaign_scope": scope,
        "planned_b1_b3_cells": len(plan.configs) - b4,
        "planned_b4_cells": b4,
    }


def _scoped_template(template: ObservedCampaignTemplate, *, pilot: bool,
                     final_only: bool, fresh_default_openai: bool = False) -> ObservedCampaignTemplate:
    if final_only and (pilot or dev30_campaign_scope(template.suite_id) != "dev30"):
        raise SetupError("B4_PILOT_REQUIRES_DURABLE",
                         "Use the B4 pilot without --final-only or --dev10.")
    if pilot and fresh_default_openai:
        # The durable supervisor also covers owned request and result publication.
        # The physical provider deadline and its frozen call resources stay at 60s.
        common = template.common_factors
        acceptance = common.acceptance.model_copy(update={"assessor_timeout_ms": 180_000})
        template = template.model_copy(update={
            "common_factors": common.model_copy(update={
                "acceptance": acceptance,
                "validator": FactorReference.resolved(
                    "observed-output-acceptance", observed_policy_version(acceptance),
                ),
            }),
        })
    # The full template digest in the pilot identity binds the longer supervisor.
    return apply_dev30_b4_pilot_scope(template) if pilot else template


def repository_root(explicit: Path | None) -> Path:
    choices = (explicit,) if explicit is not None else (Path.cwd(), *Path.cwd().parents)
    for candidate in choices:
        if (
            candidate is not None
            and (candidate / "scenarios").is_dir()
            and (candidate / "apps/api/pyproject.toml").is_file()
        ):
            return candidate.resolve()
    raise SetupError("REPOSITORY_NOT_FOUND", "Run from the checkout, or provide --repo CHECKOUT.")


def _read_setup(root: Path, work: Path, *, for_execution: bool = False) -> Setup:
    directory = work / "setup"
    template = load_observed_template((directory / "template.json").read_bytes())
    if for_execution:
        _template_transport_check(template)
    runtime = ObservedRuntimeConfig.model_validate(
        strict_json_loads((directory / "runtime.json").read_bytes())
    )
    plans = read_observed_plans(directory / "plans", progress=_planning_progress)
    # Rebuilding checks every source and the complete matrix; equality also binds
    # the saved operator template. Do not run the same full validation twice.
    print(
        "Revalidating saved DEV30 plans; this can take several minutes. No provider access in this step.",
        file=sys.stderr,
        flush=True,
    )
    if plans != build_observed_plans(root, template, progress=_planning_progress):
        raise SetupError(
            "SETUP_CHANGED", "Restore the original setup; use a new --work for a different profile."
        )
    expected = tuple(
        ObservedBatchAllocation.model_validate(
            {
                key: value
                for key, value in _allocation(plan).items()
                if key not in {"condition", "planned_cells"}
            }
        )
        for plan in plans
    )
    if runtime.allocations != expected or any(
        getattr(runtime, total) != sum(getattr(item, field) for item in expected)
        for total, field in (
            ("max_total_attempts", "max_attempts"),
            ("max_total_model_calls", "max_model_calls"),
            ("max_total_reserved_output_tokens", "max_reserved_output_tokens"),
        )
    ):
        raise SetupError(
            "ALLOCATION_CHANGED", "Restore runtime.json generated from these exact plans."
        )
    return Setup(root, work, template, runtime, plans)


_FINAL_ONLY_MARKER = "final-only"


def prepare(arguments: argparse.Namespace) -> Setup:
    root, work = repository_root(arguments.repo), arguments.work.absolute()
    if work.resolve().is_relative_to(root):
        raise SetupError(
            "WORK_INSIDE_REPOSITORY",
            "Choose --work outside the Git checkout, for example ~/sims-dev30/model-a.",
        )
    if any(path.is_symlink() for path in (work, *work.parents)):
        raise SetupError(
            "WORK_DIRECTORY_LINK", "Choose a regular directory on the WSL Linux filesystem."
        )
    final_only = getattr(arguments, "final_only", False)
    b4_pilot = getattr(arguments, "b4_pilot", False)
    if final_only and work.exists():
        raise SetupError("FINAL_ONLY_REQUIRES_FRESH_WORK", "Choose a new --work; final-only cannot resume.")
    if (work / "setup" / _FINAL_ONLY_MARKER).exists():
        raise SetupError("FINAL_ONLY_WORK_NOT_RESUMABLE", "Use the retained final-only result output; this work cannot resume.")
    model_id: str | None = getattr(arguments, "gemini_model", None)
    resolved_model_id: str | None = getattr(arguments, "gemini_resolved_model", None)
    openai_model_id: str | None = getattr(arguments, "openai_model", None)
    if openai_model_id is not None and not re.fullmatch(
        r"gpt-[a-z0-9]+(?:[.-][a-z0-9]+)*", openai_model_id
    ):
        raise SetupError(
            "OPENAI_MODEL_ID_INVALID",
            "Use an exact OpenAI GPT model ID without a router prefix or URL.",
        )
    try:
        for supplied_model in (model_id, resolved_model_id):
            if supplied_model is not None:
                validate_gemini_model_id(supplied_model)
    except ValueError:
        raise SetupError(
            "GEMINI_MODEL_ID_INVALID",
            "Use a Gemini model ID without models/, spaces, or a URL.",
        ) from None
    if model_id is None and resolved_model_id is not None:
        raise SetupError("PROFILE_SELECTION_CONFLICT", "Supply --gemini-model with --gemini-resolved-model.")
    selected = (model_id, openai_model_id, arguments.profile)
    if sum(value is not None for value in selected) > 1:
        raise SetupError(
            "PROFILE_SELECTION_CONFLICT", "Choose one of --gemini-model, --openai-model or --profile."
        )
    if (work / "setup").exists():
        arguments.diagnostic_stage = "saved_plan_revalidation"
        setup = _read_setup(root, work, for_execution=arguments.command == "run")
        arguments.diagnostic_stage = "profile_selection"
        saved_pilot = dev30_campaign_scope(setup.template.suite_id) != "dev30"
        if b4_pilot and not saved_pilot:
            raise SetupError(
                "B4_PILOT_REQUIRES_NEW_WORK", "The saved full plan cannot be converted; choose a new --work."
            )
        if arguments.profile is not None and exact(_scoped_template(
            load_profile(arguments.profile.read_bytes(), root), pilot=saved_pilot, final_only=final_only
        )) != exact(setup.template):
            raise SetupError(
                "PROFILE_CHANGED", "Use the original profile, or choose a new --work directory."
            )
        saved_transport = setup.template.common_factors.transport
        if model_id is not None and (
            not isinstance(saved_transport, ObservedGeminiTransport)
            or setup.template.common_factors.model.model_id != model_id
            or (
                resolved_model_id is not None
                and saved_transport.expected_resolved_model_id != resolved_model_id
            )
        ):
            raise SetupError("PROFILE_CHANGED", "Use the saved Gemini model or a different --work directory.")
        if openai_model_id is not None and (
            not isinstance(saved_transport, ObservedResponsesTransport)
            or saved_transport.settings_evidence_policy not in (OPENAI_DEFAULTS_POLICY, OPENAI_MODEL_DEFAULTS_POLICY, OPENAI_REQUIRED_CLAIMS_POLICY)
            or setup.template.common_factors.model.model_id != openai_model_id
        ):
            raise SetupError(
                "PROFILE_CHANGED", "Use the saved OpenAI model or a different --work directory."
            )
        if arguments.command == "run" and openai_model_id is not None and (
            isinstance(saved_transport, ObservedResponsesTransport)
            and saved_transport.parallel_tool_calls is not False
        ):
            raise SetupError(
                "OPENAI_SERIAL_TOOLS_REQUIRES_NEW_WORK",
                "This checkpoint uses the old tool dispatch policy. Keep it; use a new --work for serial tool calls.",
            )
        if arguments.command == "run" and openai_model_id is not None and (
            isinstance(saved_transport, ObservedResponsesTransport)
            and saved_transport.tool_choice_policy not in OPENAI_BOUNDED_TOOLS_POLICIES
        ):
            raise SetupError(
                "OPENAI_BOUNDED_TOOLS_REQUIRES_NEW_WORK",
                "Keep this checkpoint; use a new --work for bounded tool choice.",
            )
        if arguments.command == "run" and openai_model_id is not None and (
            isinstance(saved_transport, ObservedResponsesTransport)
            and saved_transport.source_tool_exposure != OPENAI_SOURCE_EXPOSURE_POLICY
        ):
            raise SetupError(
                "OPENAI_SOURCE_EXPOSURE_REQUIRES_NEW_WORK",
                "Keep this checkpoint; use a new --work for condition-aware source tools.",
            )
        for supplied, saved in (
            (arguments.database_env, setup.runtime.database_url_env),
            (arguments.key_env, setup.runtime.provider_key_env),
        ):
            if supplied is not None and supplied != saved:
                raise SetupError(
                    "ENVIRONMENT_SELECTION_CHANGED",
                    "Set the saved environment variable names; do not replace setup during resume.",
                )
        return setup
    if all(value is None for value in selected):
        raise SetupError(
            "PROFILE_REQUIRED",
            "First run: use --gemini-model MODEL, --openai-model MODEL or --profile FILE. Resume uses --work.",
        )
    arguments.diagnostic_stage = "profile_selection"
    if model_id is not None:
        template = gemini_exploratory_template(root, model_id, resolved_model_id)
    elif openai_model_id is not None:
        template = openai_defaults_template(root, openai_model_id)
    else:
        assert arguments.profile is not None
        template = load_profile(arguments.profile.read_bytes(), root)
    template = _scoped_template(
        template, pilot=b4_pilot, final_only=final_only,
        fresh_default_openai=openai_model_id is not None,
    )
    fixture_path = getattr(arguments, "b4_sandbox_fixture", None)
    fixture = None
    if fixture_path is not None:
        arguments.diagnostic_stage = "b4_sandbox_fixture"
        try:
            fixture = load_b4_sandbox_fixture(fixture_path, root)
            template = apply_b4_sandbox_profile(template, fixture)
        except (ArtifactRejectedError, OSError, ValueError) as error:
            raise SetupError(
                "B4_SANDBOX_FIXTURE_INVALID",
                "Use the matching reviewed synthetic sandbox manifest and original DEV30 sources.",
            ) from error
        requested = _requested_final_case_ids(arguments)
        if requested is None or not requested <= {entry.case_id for entry in fixture.cases}:
            raise SetupError(
                "B4_SANDBOX_CASE_OUTSIDE_FIXTURE",
                "Select case IDs covered by the explicit sandbox manifest.",
            )
    if arguments.command == "run":
        _template_transport_check(template)
    show_plan_progress = not final_only or getattr(arguments, "progress", False)
    if show_plan_progress:
        print(
            "Freezing both DEV30 plans; this can take several minutes. No provider access in this step.",
            file=sys.stderr,
            flush=True,
        )
    arguments.diagnostic_stage = "plan_freeze"
    if getattr(arguments, "b4_diagnostic", False):
        template, plans = build_b4_diagnostic_plans(
            root, template, _requested_final_case_ids(arguments),
            progress=_planning_progress if show_plan_progress else None,
            atomic_claims=getattr(arguments, "b4_atomic_claims", False),
            planning_evidence_handles=getattr(arguments, "b4_planner_evidence_handles", False),
            reported_location_coverage=getattr(arguments, "b4_reported_location_coverage", False),
            summary_facts_only=getattr(arguments, "b4_summary_facts_only", False),
            role_basis_echo=getattr(arguments, "b4_role_basis_echo", False),
            deferred_sop=getattr(arguments, "b4_deferred_sop", False),
            claim_units=getattr(arguments, "b4_claim_units", False),
        )
    else:
        plans = build_observed_plans(root, template, progress=_planning_progress if show_plan_progress else None)
    allocations = tuple(
        ObservedBatchAllocation.model_validate(
            {
                key: value
                for key, value in _allocation(plan).items()
                if key not in {"condition", "planned_cells"}
            }
        )
        for plan in plans
    )
    runtime = ObservedRuntimeConfig(
        schema_id="observed_runtime_installation",
        schema_version="1.0.0",
        owner_id="dev30-operator",
        database_url_env=arguments.database_env or "DATABASE_URL",
        provider_key_env=arguments.key_env
        or default_provider_key(template.common_factors.transport.kind),
        allocations=allocations,
        max_total_attempts=sum(item.max_attempts for item in allocations),
        max_total_model_calls=sum(item.max_model_calls for item in allocations),
        max_total_reserved_output_tokens=sum(
            item.max_reserved_output_tokens for item in allocations
        ),
    )
    files = {"template.json": exact(template), "runtime.json": exact(runtime)}
    if final_only:
        # Atomically mark this setup as never resumable. Its source-owner state
        # may exist, but it has no durable campaign checkpoint or replay proof.
        files[_FINAL_ONLY_MARKER] = b"DEV30 final-only; no durable campaign checkpoint.\n"
    files.update(
        {f"plans/dt-{plan.configs[0].dt_condition}/plan.json": exact(plan) for plan in plans}
    )

    def verify(directory: Path) -> None:
        if any((directory / name).read_bytes() != raw for name, raw in files.items()):
            raise SetupError("SETUP_CHANGED", "Retry preparation in a new empty --work directory.")

    if show_plan_progress:
        _progress("Saving checked plans to the work directory (no provider calls)")
    _publish(work / "setup", files, verify)
    return Setup(root, work, template, runtime, plans, fixture)


def _requested_transport_check(transport: ObservedTransportDeclaration, seed: int | None) -> None:
    if isinstance(transport, ObservedModalTransport):
        raise SetupError(
            "MODAL_SETTINGS_UNATTESTED",
            "The installed Modal adapter reports provider_managed settings, but the verifier requires applied settings. "
            "Obtain a reviewed effective-settings transport/profile; do not edit the verifier or label requested values as applied.",
        )
    if isinstance(transport, ObservedGeminiTransport):
        return
    if seed is not None:
        raise SetupError(
            "RESPONSES_SEED_UNSUPPORTED",
            "The installed Responses adapter cannot apply a requested seed. Use a separately approved compatible profile in a new work directory.",
        )


def _template_transport_check(template: ObservedCampaignTemplate) -> None:
    for repetition in template.repetitions:
        _requested_transport_check(
            template.common_factors.transport, repetition.randomness.requested_seed
        )


def transport_check(setup: Setup) -> None:
    """Static incompatibility check, NOT proof of runtime or effective settings."""
    for plan in setup.plans:
        for config in plan.configs:
            _requested_transport_check(
                config.common_factors.transport, config.randomness.requested_seed
            )


def _check_credential(name: str, read: Callable[[], SecretStr]) -> None:
    try:
        read()
    except MissingEnvironmentError as error:
        raise SetupError(
            "ENVIRONMENT_MISSING",
            f"Set {name} in the checkout's ignored .env. An empty shell value overrides the file.",
        ) from error
    except LocalEnvironmentError as error:
        raise SetupError(
            "LOCAL_ENVIRONMENT_INVALID",
            f"Check the selected name {name} and the checkout's regular UTF-8 .env "
            "for invalid syntax, duplicate selected names or an unsafe file.",
        ) from error


def credential_check(setup: Setup, *, provider: bool) -> None:
    private = RuntimeEnvironment(
        setup.root,
        setup.runtime.database_url_env,
        setup.runtime.provider_key_env,
        setup.template.common_factors.transport.kind,
    )
    _check_credential(private.database_name, private.database)
    if provider:
        _check_credential(private.provider_name, private.provider)


def _measured_summary(values: list[int | None]) -> dict[str, int | None]:
    known = [value for value in values if value is not None]
    return {
        "measured_total": sum(known) if known else None,
        "measured_attempts": len(known),
        "retained_attempts": len(values),
    }


def _pilot_agreement_detail(
    attempt: ObservedNativeAttempt, gold: Dev30GoldSelection | None,
) -> tuple[float | None, bool, str | None]:
    if gold is None:
        return None, False, "reviewed_gold_unavailable"
    if attempt.acceptance is None or attempt.acceptance.result.output is None:
        return None, False, "no_retained_accepted_output"
    try:
        diagnostic = score_dev30_observed_attempt(attempt, gold)
    except (ScoringInputError, ArtifactRejectedError, KeyError):
        return None, True, "score_input_rejected"
    accepted = diagnostic.accepted
    if accepted.pilot_decision_class_agreement is not None:
        return accepted.pilot_decision_class_agreement, False, None
    reason = accepted.unavailable_reason
    if reason not in {
        "original_attempt_not_completed",
        "independent_original_basis_unavailable",
        "historical_acceptance_is_not_policy_handoff_terminal_content",
    }:
        reason = "score_unavailable"
    return None, False, reason


def _pilot_agreement(
    attempt: ObservedNativeAttempt, gold: Dev30GoldSelection | None,
) -> tuple[float | None, bool]:
    agreement, rejected, _ = _pilot_agreement_detail(attempt, gold)
    return agreement, rejected


def _reviewed_gold(root: Path) -> Dev30GoldSelection | None:
    try:
        return load_dev30_gold(
            root, review_source=RetainedGold3ReviewSource(root),
            review_ids=tuple(row[0] for row in RETAINED_GOLD3_REVIEWS),
            content_author_ids=frozenset({"automated-dev8-gold-author"}),
        )
    except (ArtifactRejectedError, OSError, ValueError, TypeError, KeyError):
        # A rejected score source must not erase original retained results.
        return None


def _b1_b3_summary(
    plan: ObservedNativePlan, attempts: tuple[ObservedNativeAttempt, ...] = (),
    *, pending_config_id: str | None = None, gold: Dev30GoldSelection | None = None,
    agreements: dict[str, tuple[float | None, bool]] | None = None,
    case_ids: frozenset[str] | None = None,
    baseline_ids: frozenset[str] | None = None,
    exact_cells: frozenset[FinalCell] | None = None,
) -> list[dict[str, object]]:
    """Summarize original in-memory outcomes; perform no archive reads."""
    result: list[dict[str, object]] = []
    scheduled = selected_final_cells(plan, case_ids, baseline_ids=baseline_ids)
    if exact_cells is not None:
        scheduled = exact_final_cells(scheduled, exact_cells, require_all=False)
    for baseline in FINAL_ONLY_BASELINES:
        if baseline_ids is not None and baseline not in baseline_ids:
            continue
        planned = {config.config_id for config in scheduled if config.configuration == baseline}
        retained = [attempt for attempt in attempts if attempt.record.config_id in planned]
        records = [attempt.record for attempt in retained]
        # Archive order is the validated retry order. Count the latest cell
        # outcome, but count every retained attempt for cost and duration.
        latest = {attempt.record.config_id: attempt for attempt in retained}
        pending_ids = {pending_config_id} if pending_config_id in planned else set()
        settled = [
            attempt for config_id, attempt in latest.items()
            if config_id not in pending_ids and attempt.record.execution_status in (
                "completed", "failed", "timeout", "cancelled"
            ) and attempt.record.state_commit_status != "unresolved"
        ]
        valid = [
            attempt for attempt in settled
            if attempt.record.execution_status == "completed" and attempt.record.terminal_outcome is not None
        ]
        outcomes = [
            _pilot_agreement(attempt, gold) if agreements is None
            else agreements.get(attempt.record.run_id, (None, False))
            for attempt in valid
        ]
        scored = [agreement for agreement, _ in outcomes if agreement is not None]
        rejected_scores = sum(rejected for _, rejected in outcomes)
        result.append({
            "baseline": baseline,
            "planned_cells": len(planned),
            "settled_cells": len(settled),
            "valid_terminal_cells": len(valid),
            "failed_cells": len(settled) - len(valid),
            "pending_cells": len(pending_ids),
            "unresolved_cells": len(set(latest) - pending_ids) - len(settled),
            "missing_cells": len(planned - set(latest) - pending_ids),
            "retained_attempts": len(records),
            "attempt_wall_duration_ms": _measured_summary([record.duration_ms for record in records]),
            "provider_reported_latency_ms": _measured_summary([
                record.usage.provider_latency_ms.value for record in records
            ]),
            "input_tokens": _measured_summary([record.usage.input_tokens.value for record in records]),
            "output_tokens": _measured_summary([record.usage.output_tokens.value for record in records]),
            "pilot_decision_accuracy": {
                "value": sum(scored) / len(scored) if scored else None,
                "correct_cells": sum(value == 1 for value in scored),
                "scored_cells": len(scored),
                "unscored_valid_cells": len(valid) - len(scored),
                "rejected_score_inputs": rejected_scores,
                "gold_available": gold is not None,
            },
            "full_task_accuracy": None,
            "full_task_accuracy_reason": "reviewed Gold3 covers pilot decision class only",
        })
    return result


def _observed_default_sets(attempt: ObservedNativeAttempt) -> tuple[tuple[frozenset[float], bool], ...]:
    calls = tuple(
        capture.result for capture in attempt.calls
        if capture.result is not None and capture.result.adapter_invoked
    )
    evidence = []
    for name in ("temperature", "top_p"):
        values = [
            item.effective for call in calls for item in call.effective_settings
            if item.name == name and item.requested is None and item.status == "applied"
            and item.effective is not None
        ]
        evidence.append((frozenset(float(value) for value in values), bool(calls) and len(values) == len(calls)))
    return tuple(evidence)


def _matched_default_summary(
    attempts: tuple[ObservedNativeAttempt, ...], agreements: dict[str, tuple[float | None, bool]],
    *, baseline_ids: frozenset[str] | None = None,
) -> list[dict[str, object]]:
    """Fair-pair accuracy needs reported matching defaults; no raw values leave provenance."""
    latest = {
        (a.record.configuration, a.record.scenario_instance_id, a.record.scenario_version,
         a.record.repetition_index, a.record.dt_condition): a for a in attempts
    }
    summaries = []
    for baseline in FINAL_ONLY_BASELINES:
        if baseline_ids is not None and baseline not in baseline_ids:
            continue
        matched = different = unknown = correct_on = correct_off = 0
        for key, on in latest.items():
            if key[0] != baseline or key[-1] != "on":
                continue
            off = latest.get((*key[:-1], "off"))
            if off is None:
                continue
            on_score = agreements.get(on.record.run_id, (None, False))[0]
            off_score = agreements.get(off.record.run_id, (None, False))[0]
            if on_score is None or off_score is None:
                continue
            observed = tuple(zip(_observed_default_sets(on), _observed_default_sets(off), strict=True))
            if any((left and right and left != right) or len(left) > 1 or len(right) > 1
                   for (left, _), (right, _) in observed):
                different += 1
            elif any(not (known_left and known_right) for (_, known_left), (_, known_right) in observed):
                unknown += 1
            else:
                matched += 1
                correct_on += on_score == 1
                correct_off += off_score == 1
        summaries.append({
            "baseline": baseline, "scored_pairs": matched,
            "excluded_different_observed_defaults": different,
            "excluded_unreported_defaults": unknown,
            "dt_on_accuracy": correct_on / matched if matched else None,
            "dt_off_accuracy": correct_off / matched if matched else None,
        })
    return summaries


async def operate(setup: Setup, arguments: argparse.Namespace) -> list[dict[str, object]]:
    running = arguments.command == "run"
    arguments.diagnostic_transport = setup.template.common_factors.transport.kind
    if running:
        arguments.diagnostic_stage = "transport_check"
        transport_check(setup)
        arguments.diagnostic_stage = "credentials"
        _progress(f"Checking environment for {arguments.diagnostic_transport} (no provider calls)")
        credential_check(setup, provider=True)
    results: list[dict[str, object]] = []
    for plan in setup.plans:
        condition = plan.configs[0].dt_condition
        if arguments.condition != "both" and arguments.condition != condition:
            continue
        arguments.diagnostic_condition = condition
        arguments.diagnostic_stage = "checkpoint_lookup"
        authority, bundles = setup.work / "private", setup.work / "bundles"
        exists = observed_checkpoint_directory(authority, plan).exists()
        if not running and not exists:
            results.append(
                {
                    "condition": condition,
                    **_pilot_denominators(plan),
                    "status": "not-started",
                    "runtime_verified": False,
                    "planned_cells": len(plan.configs),
                    "retained_attempts": 0,
                    "missing_cells": len(plan.configs),
                    "pending": False,
                }
            )
            continue
        arguments.diagnostic_stage = "credentials"
        credential_check(setup, provider=running)
        admission = arguments.b4_on if condition == "on" else arguments.b4_off
        arguments.diagnostic_stage = "runtime_installation"
        _progress(f"DT-{condition}: opening runtime and original data")
        installation = await install_observed_campaign(
            plan=plan,
            repository_root=setup.root,
            authority_directory=authority,
            bundle_directory=bundles,
            runtime_config=setup.directory / "runtime.json",
            b4_admission=admission,
            inspection_only=not running,
            openai_http_progress=_openai_http_progress if running else None,
        )
        try:
            if running and admission is None:

                async def pause_b4(*_args: object) -> None:
                    raise B4ReviewRequired

                installation = replace(installation, admit_b4=pause_b4)
            elif running:
                async def check_admission(
                    config: ObservedNativeConfig,
                    checkpoint: InspectedObservedArchive,
                    admit: Callable[
                        [ObservedNativeConfig, InspectedObservedArchive], Awaitable[None]
                    ] = installation.admit_b4,
                ) -> None:
                    arguments.diagnostic_stage = "b4_admission"
                    try:
                        await admit(config, checkpoint)
                    except FileNotFoundError as error:
                        raise SetupError(
                            "B4_ADMISSION_INPUT_MISSING",
                            "Check the selected B4 admission JSON and its referenced failure-analysis file.",
                        ) from error
                    arguments.diagnostic_stage = "campaign_execution"

                installation = replace(installation, admit_b4=check_admission)
            def report_progress(event: ObservedCampaignProgress) -> None:
                if event.kind == "start":
                    # The runner emits start only after its original inspection.
                    arguments.diagnostic_stage = "campaign_execution"
                _campaign_progress(event)

            producer = OwnedObservedCampaignProducer(
                installation, authority_directory=authority, bundle_directory=bundles,
                progress=report_progress if running else None,
            )
            status = "retained"
            try:
                arguments.diagnostic_stage = "checkpoint_inspection"
                _progress(f"DT-{condition}: checking retained checkpoint")
                if running:
                    limit: int | None = getattr(arguments, "max_attempts_per_condition", None)
                    checkpoint = await producer.run(resume=None, max_new_attempts=limit)
                    if limit is not None and checkpoint.verified.manifest.missing_or_unexecuted:
                        status = "attempt-limit-reached"
                else:
                    checkpoint = await producer.inspect()
            except B4ReviewRequired:
                arguments.diagnostic_stage = "checkpoint_inspection"
                _progress(f"DT-{condition}: B4 paused for admission; checking the prerequisite checkpoint")
                checkpoint = await producer.inspect_review_pause()
                status = "b4-review-required"
            except ObservedCampaignPendingError:
                arguments.diagnostic_stage = "checkpoint_inspection"
                checkpoint = await producer.inspect()
                status = "pending-owner-reconciliation"
            row: dict[str, object] = {"condition": condition, "status": status, **_pilot_denominators(plan)}
            if checkpoint is None:
                row.update(
                    status="not-started",
                    runtime_verified=False,
                    planned_cells=len(plan.configs),
                    retained_attempts=0,
                    missing_cells=len(plan.configs),
                    pending=False,
                )
            else:
                manifest = checkpoint.verified.manifest
                row.update(
                    directory=str(checkpoint.directory),
                    manifest_sha256=checkpoint.manifest_sha256,
                    planned_cells=manifest.planned_run_count,
                    retained_attempts=len(checkpoint.verified.attempts),
                    missing_cells=len(manifest.missing_or_unexecuted),
                    pending=manifest.in_flight is not None,
                )
            if status == "b4-review-required":
                row["next"] = (
                    f"Review original B1–B3 failure analysis and supply --b4-{condition} ADMISSION.json; rerun the same command."
                )
            elif status == "pending-owner-reconciliation":
                row["next"] = (
                    "Keep the original private checkpoints; reconcile the original owner. Do not delete a lock/reservation or redispatch."
                )
            _progress(f"DT-{condition}: {row['status']}; retained attempts: {row['retained_attempts']}")
            results.append(row)
        finally:
            await installation.close()
    return results


def _inference_timeout_detail(
    attempt: ObservedNativeAttempt, headers_by_request: tuple[int | None, ...],
) -> dict[str, str | int | bool | None] | None:
    details = attempt.record.failure_details
    if details is None or details.get("code") != "ORIGINAL_INFERENCE_TIMEOUT" or not attempt.calls:
        return None
    call = attempt.calls[-1]
    result = call.result
    if result is None or result.status != "timeout":
        return None
    invoked = sum(item.result is not None and item.result.adapter_invoked for item in attempt.calls)
    exact_observation = (
        result.requested_model.provider == "openai" and result.adapter_invoked
        and bool(headers_by_request) and len(headers_by_request) == invoked
    )
    stage = details.get("stage")
    return {
        "reason": "application_model_call_deadline_exceeded",
        "phase": stage if stage in ("reasoning", "verification") and isinstance(stage, str) else None,
        "call_index": len(attempt.calls),
        "adapter_invoked": result.adapter_invoked,
        "configured_request_timeout_ms": call.request.timeout_ms,
        "response_headers_observed": headers_by_request[-1] is not None if exact_observation else None,
    }


def _final_only_result(
    attempt: ObservedNativeAttempt, score: tuple[float | None, bool],
    *, unavailable_reason: str | None = None, headers_by_request: tuple[int | None, ...] = (),
) -> dict[str, object]:
    record, usage = attempt.record, attempt.record.usage
    agreement, score_rejected = score
    details = record.failure_details
    rejection = None
    planning = (
        retained_planning_rejection(details.get("planning_rejection"))
        if details is not None and details.get("code") in (
            "MODEL_PLANNING_OUTPUT_INVALID", "MODEL_ROLE_RESPONSE_INVALID",
        ) else None
    )
    if details is not None and details.get("code") == "ORIGINAL_INFERENCE_REJECTED" and attempt.calls:
        last = attempt.calls[-1].result
        if last is not None and last.status == "rejected" and last.error is not None:
            code = last.error.code
            stage = details.get("stage")
            rejection = {
                "code": code if code in STATUS_ERROR_CODES["rejected"] else None,
                "stage": stage if isinstance(stage, str) and stage in {"reasoning", "verification"} else None,
                "recorded_call_count": len(attempt.calls),
                "adapter_invoked": last.adapter_invoked,
            }
            subtype = last.error.provider_code
            if (last.requested_model.provider == "openai" and code == "INVALID_ADAPTER_RESPONSE"
                    and subtype in OPENAI_RESPONSE_REJECTION_SUBTYPES_V1):
                rejection["subtype"] = subtype
    tool_failure = (
        source_tool_failure(attempt.tools, attempt.action_trace)
        if details is not None and details.get("code") == "SOURCE_TOOL_FAILED" else None
    )
    timeout = _inference_timeout_detail(attempt, headers_by_request)
    return {
        "kind": "case_result",
        "condition": record.dt_condition,
        "baseline": record.configuration,
        "case_id": record.scenario_instance_id,
        "repetition": record.repetition_index,
        "status": record.execution_status,
        "terminal_outcome": record.terminal_outcome,
        "failure_class": record.failure_class,
        "failure_code": (
            record.failure_details.get("code") if record.failure_details is not None else None
        ),
        "inference_rejection": rejection,
        **({"inference_timeout": timeout} if timeout is not None else {}),
        **({"source_tool_failure": tool_failure} if tool_failure is not None else {}),
        **({"planning_rejection": planning} if planning is not None else {}),
        "wall_duration_ms": record.duration_ms,
        "provider_reported_latency_ms": usage.provider_latency_ms.value,
        "input_tokens": usage.input_tokens.value,
        "output_tokens": usage.output_tokens.value,
        "pilot_decision_agreement": agreement,
        "pilot_decision_score_rejected": score_rejected,
        "pilot_decision_unavailable_reason": unavailable_reason,
    }


def _b4_routing_label(fixture: B4SandboxFixture | None) -> dict[str, object]:
    if fixture is None:
        return {"routing_mode": "original-fail-closed"}
    return {
        "routing_mode": "synthetic-sandbox",
        "routing_fixture_id": "synthetic-advisory-only-r1",
        "authority": fixture.authority,
        "official_quality_comparison": False,
        "production_authority": False,
    }


from incident_platform.experiments.dev30_reported_location_coverage import (
    latest_reported_location_coverage,
    reported_location_coverage_enabled,
)


def _b4_diagnostic_result(
    attempt: ObservedNativeAttempt, routes: tuple[RouteDiagnostic, ...],
    *, fixture: B4SandboxFixture | None = None,
) -> dict[str, object]:
    record = attempt.record
    adapter_calls = sum(
        call.result is not None and call.result.adapter_invoked for call in attempt.calls
    )
    return {
        "mode": "standalone-b4-diagnostic-no-resume",
        **_b4_routing_label(fixture),
        "record_schema_id": record.schema_id,
        "audit_equivalent": False,
        "reference_b3_run_id": record.reference_b3_run_id,
        "adapter_model_calls": adapter_calls,
        "policy_only_handoff": adapter_calls == 0 and record.terminal_outcome == "policy_handoff",
        "model_call_records": len(attempt.calls),
        "confirmed_router_observations": routes,
        "failure_location": failure_location(
            record.failure_details, adapter_invoked=bool(
                attempt.calls and attempt.calls[-1].result and attempt.calls[-1].result.adapter_invoked
            ),
        ),
        "routing_observations": [
            {"decision": result.decision, "reason_codes": result.reason_codes}
            for event in attempt.action_trace.events if isinstance(event, FinishedEvent)
            and isinstance(result := event.details.result, RoutingResult)
        ],
        "verification_verdicts": [
            result.verdict for event in attempt.action_trace.events if isinstance(event, FinishedEvent)
            and isinstance(result := event.details.result, VerificationResult)
        ],
        "source_receipts": len(attempt.source_receipts),
        **({"reported_location_coverage": latest_reported_location_coverage(
                 tuple(call.request for call in attempt.calls),
             ) or {"status": "no_original_planning_projection"}}
           if reported_location_coverage_enabled("B4", record.suite_id, "planning") else {}),
        "semantic_verifier": verification_summary(
            attempt.acceptance.result.verification if attempt.acceptance is not None else None,
        ),
        "acceptance_outcome": attempt.acceptance.result.outcome if attempt.acceptance else None,
    }


def _requested_b4_cells(arguments: argparse.Namespace) -> frozenset[B4FinalCell] | None:
    raw_cells = tuple(getattr(arguments, "b4_cell", ()) or ())
    if not raw_cells:
        return None
    if (arguments.command != "run" or not arguments.final_only
            or not getattr(arguments, "b4_diagnostic", False)
            or getattr(arguments, "condition", "both") != "both"
            or any(getattr(arguments, flag, False) for flag in ("b4_pilot", "dev10", "case_id", "baseline"))):
        raise SetupError("B4_EXACT_CELL_SCOPE_CONFLICT",
                         "Use --b4-cell only with run --final-only --b4-diagnostic and no other scope flags.")
    cells: set[B4FinalCell] = set()
    for raw in raw_cells:
        parts = raw.split(":")
        if len(parts) != 3 or parts[0] not in ("on", "off") or not parts[1] or parts[2] != "1":
            raise SetupError("B4_EXACT_CELL_INVALID", "Use --b4-cell on|off:CASE_ID:1.")
        key = (parts[0], parts[1], 1)
        if key in cells:
            raise SetupError("B4_EXACT_CELL_DUPLICATE", "Supply each exact B4 cell once.")
        cells.add(key)
    return frozenset(cells)


def _requested_final_case_ids(arguments: argparse.Namespace) -> frozenset[str] | None:
    cells = _requested_b4_cells(arguments)
    if cells is not None:
        return frozenset(cell[1] for cell in cells)
    explicit = tuple(getattr(arguments, "case_id", ()) or ())
    dev10 = getattr(arguments, "dev10", False)
    if explicit:
        if dev10 or getattr(arguments, "b4_pilot", False):
            raise SetupError("CASE_SCOPE_CONFLICT", "Use --case-id without --dev10 or --b4-pilot.")
        if arguments.command != "run" or not arguments.final_only:
            raise SetupError("CASE_SCOPE_REQUIRES_FINAL_ONLY", "Use --case-id with run --final-only.")
        if len(set(explicit)) != len(explicit):
            raise SetupError("CASE_SCOPE_DUPLICATE", "Supply each --case-id only once.")
        return frozenset(explicit)
    return DEV10_CASE_IDS if dev10 else None


def _requested_final_baseline_ids(arguments: argparse.Namespace) -> frozenset[str] | None:
    explicit = tuple(getattr(arguments, "baseline", ()) or ())
    if not explicit:
        return None
    if getattr(arguments, "b4_pilot", False) or arguments.command != "run" or not arguments.final_only:
        raise SetupError("BASELINE_SCOPE_REQUIRES_FINAL_ONLY", "Use --baseline with run --final-only, not --b4-pilot.")
    if len(set(explicit)) != len(explicit):
        raise SetupError("BASELINE_SCOPE_DUPLICATE", "Supply each --baseline only once.")
    return frozenset(explicit)



def _requested_final_case_ids(arguments: argparse.Namespace) -> frozenset[str] | None:
    explicit = tuple(getattr(arguments, "case_id", ()) or ())
    dev10 = getattr(arguments, "dev10", False)
    if explicit:
        if dev10 or getattr(arguments, "b4_pilot", False):
            raise SetupError("CASE_SCOPE_CONFLICT", "Use --case-id without --dev10 or --b4-pilot.")
        if arguments.command != "run" or not arguments.final_only:
            raise SetupError("CASE_SCOPE_REQUIRES_FINAL_ONLY", "Use --case-id with run --final-only.")
        if len(set(explicit)) != len(explicit):
            raise SetupError("CASE_SCOPE_DUPLICATE", "Supply each --case-id only once.")
        return frozenset(explicit)
    return DEV10_CASE_IDS if dev10 else None


def _requested_final_baseline_ids(arguments: argparse.Namespace) -> frozenset[str] | None:
    explicit = tuple(getattr(arguments, "baseline", ()) or ())
    if not explicit:
        return None
    if getattr(arguments, "b4_pilot", False) or arguments.command != "run" or not arguments.final_only:
        raise SetupError("BASELINE_SCOPE_REQUIRES_FINAL_ONLY", "Use --baseline with run --final-only, not --b4-pilot.")
    if len(set(explicit)) != len(explicit):
        raise SetupError("BASELINE_SCOPE_DUPLICATE", "Supply each --baseline only once.")
    return frozenset(explicit)


def _requested_exact_cells(arguments: argparse.Namespace) -> frozenset[FinalCell] | None:
    supplied = getattr(arguments, "cell", ()) or ()
    if not supplied:
        return None
    if (arguments.command != "run" or not arguments.final_only
            or any(getattr(arguments, option, False)
                   for option in ("baseline", "case_id", "dev10", "b4_pilot", "b4_diagnostic", "b4_cell"))):
        raise SetupError("EXACT_CELL_SCOPE_CONFLICT",
                         "Use --cell with fresh run --final-only, without --baseline, --case-id, --dev10 or B4.")
    result: set[FinalCell] = set()
    for raw in supplied:
        fields = raw.split(":")
        if (len(fields) != 4 or fields[0] not in FINAL_ONLY_BASELINES or fields[1] not in ("on", "off")
                or not fields[2] or fields[3] != "1"):
            raise SetupError("EXACT_CELL_INVALID", "Use --cell BASELINE:on|off:CASE_ID:1.")
        baseline, arm, case, _ = fields
        key = (baseline, arm, case, 1)
        if key in result:
            raise SetupError("EXACT_CELL_DUPLICATE", "Specify each exact cell only once.")
        result.add(key)
    return frozenset(result)


async def operate_final_only(setup: Setup, arguments: argparse.Namespace) -> dict[str, object]:
    arguments.diagnostic_transport = setup.template.common_factors.transport.kind
    show_progress = getattr(arguments, "progress", False)
    case_ids = _requested_final_case_ids(arguments)
    baseline_ids = _requested_final_baseline_ids(arguments)
    exact_scope = _requested_exact_cells(arguments)
    if exact_scope is not None:
        case_ids = frozenset(cell[2] for cell in exact_scope)
        baseline_ids = frozenset(cell[0] for cell in exact_scope)
    exact_b4_scope = _requested_b4_cells(arguments)
    explicit_scope = exact_b4_scope is not None or exact_scope is not None or bool(getattr(arguments, "case_id", ()))
    b4_diagnostic = getattr(arguments, "b4_diagnostic", False)
    fixture = setup.b4_sandbox_fixture
    requested_condition = getattr(arguments, "condition", "both")
    conditions = final_only_conditions(requested_condition, b4_diagnostic=b4_diagnostic, case_ids=case_ids)
    execution_plans = tuple(plan for plan in setup.plans if plan.configs[0].dt_condition in conditions)
    if {plan.configs[0].dt_condition for plan in execution_plans} != set(conditions):
        raise SetupError("CONDITION_SCOPE_NOT_FROZEN", "The selected DT arm is missing from this original setup.")
    # Validate all selected arms before opening runtime owners or dispatching requests.
    if explicit_scope and case_ids is not None:
        for plan in execution_plans:
            if not case_ids <= {config.scenario.scenario_instance_id for config in plan.configs}:
                raise SetupError("CASE_SCOPE_UNKNOWN", "Choose exact case IDs in the frozen DEV30 catalog.")
    selected = tuple(
        selected_final_cells(plan, case_ids, baseline_ids=baseline_ids, b4_diagnostic=b4_diagnostic)
        for plan in execution_plans
    )
    exact_b4_selected = None
    if exact_b4_scope is not None:
        try:
            exact_b4_selected = exact_b4_final_cells(
                tuple(config for pair in zip(*selected, strict=True) for config in pair), exact_b4_scope,
            )
        except ValueError as error:
            raise SetupError("B4_EXACT_CELL_UNKNOWN", "Choose exact standalone B4 cells from the frozen plans.") from error
    if exact_scope is not None:
        try:
            exact_final_cells(tuple(cell for arm in selected for cell in arm), exact_scope)
        except ValueError as error:
            raise SetupError("EXACT_CELL_UNKNOWN", "Use only exact cells available in the frozen plans.") from error
        selected = tuple(exact_final_cells(arm, exact_scope, require_all=False) for arm in selected)
    campaign_started = monotonic()
    active_started = campaign_started
    active_stage = "starting"
    slow_timer: asyncio.TimerHandle | None = None
    headers_by_request: list[int | None] = []
    last_routes: tuple[RouteDiagnostic, ...] = ()

    def http_progress(status: int | None) -> None:
        if status is None:
            headers_by_request.append(None)
        elif headers_by_request:
            headers_by_request[-1] = status
        if show_progress and not transport_observation_enabled():
            _progress(f"Final-only {active_stage}; OpenAI request {len(headers_by_request)}")
            _openai_http_progress(status)

    arguments.diagnostic_stage = "transport_check"
    if show_progress:
        _progress("Final-only: checking runtime and credentials (no provider calls)")
    transport_check(setup)
    arguments.diagnostic_stage = "credentials"
    credential_check(setup, provider=True)
    installations: dict[str, ObservedCampaignInstallation] = {}
    pending_id = None
    gold = None if b4_diagnostic else _reviewed_gold(setup.root)
    agreements: dict[str, tuple[float | None, bool]] = {}
    review = None
    try:
        if getattr(arguments, "retain_responses", False):
            review = open_response_review(setup.work)
        for plan in execution_plans:
            condition = plan.configs[0].dt_condition
            arguments.diagnostic_condition = condition
            arguments.diagnostic_stage = "runtime_installation"
            installations[condition] = await install_observed_campaign(
                plan=plan, repository_root=setup.root,
                authority_directory=setup.work / "private",
                bundle_directory=setup.work / "bundles",
                runtime_config=setup.directory / "runtime.json",
                openai_http_progress=http_progress,
                **({"b4_sandbox_fixture": fixture} if fixture is not None else {}),
            )

        async def on_final(_config: ObservedNativeConfig, attempt: ObservedNativeAttempt) -> None:
            if slow_timer is not None:
                slow_timer.cancel()
            if review is not None:
                write_response_review(review, attempt)
            agreement, rejected, unavailable_reason = (
                (None, False, "standalone-b4-not-officially-scored")
                if b4_diagnostic else _pilot_agreement_detail(attempt, gold)
            )
            score = (agreement, rejected)
            agreements[attempt.record.run_id] = score
            row = _final_only_result(attempt, score, unavailable_reason=unavailable_reason,
                                     headers_by_request=tuple(headers_by_request))
            if b4_diagnostic:
                row.update(_b4_diagnostic_result(attempt, last_routes, fixture=fixture))
                if show_progress and (location := row["failure_location"]) is not None:
                    _progress("Standalone B4 failure location: " + json.dumps(location, sort_keys=True))
            if show_progress and (timeout := row.get("inference_timeout")) is not None:
                _progress("Final-only model-call timeout: " + json.dumps(timeout, sort_keys=True))
            print(json.dumps(row, sort_keys=True), flush=True)

        def cell_label(config: ObservedNativeConfig) -> str:
            return (
                f"DT-{config.dt_condition} {config.configuration} "
                f"{config.scenario.scenario_instance_id} rep {config.repetition_index}"
            )

        def slow_notice(config: ObservedNativeConfig) -> None:
            elapsed = max(0, int(monotonic() - active_started))
            _progress(f"Final-only {cell_label(config)}: {elapsed}s elapsed at {active_stage}; still running")

        def on_cell_start(config: ObservedNativeConfig, settled: int, total: int) -> None:
            nonlocal slow_timer, active_started, active_stage, last_routes
            headers_by_request.clear()
            last_routes = ()
            if not show_progress:
                return
            if slow_timer is not None:
                slow_timer.cancel()
            active_started = monotonic()
            active_stage = "starting"
            elapsed = max(0, int(active_started - campaign_started))
            slow_timer = asyncio.get_running_loop().call_later(_FINAL_ONLY_SLOW_NOTICE_SECONDS, slow_notice, config)
            _progress(
                f"Final-only {_meter(settled, total)} settled; elapsed {elapsed}s; starting {cell_label(config)}"
            )

        def on_cell_update(config: ObservedNativeConfig, progress: CellProgress) -> None:
            nonlocal active_stage, last_routes
            active_stage = progress.stage
            last_routes = progress.route_diagnostics
            if not show_progress:
                return
            if progress.stage == "routing" and last_routes:
                _progress(f"Final-only {cell_label(config)} route: "
                          + json.dumps(last_routes[-1], sort_keys=True))
            elapsed = max(0, int(monotonic() - active_started))
            acceptance = (
                f"; acceptance failure: {'/'.join(progress.acceptance_failure)}"
                if progress.acceptance_failure is not None else ""
            )
            if progress.acceptance is not None:
                observed = progress.acceptance
                acceptance += f"; acceptance outcome: {observed.outcome}"
                if observed.rejection_stage is not None:
                    reasons = ",".join(observed.rejection_codes) or "UNCLASSIFIED"
                    acceptance += f" ({observed.rejection_stage}: {reasons})"
            model_error = f" ({progress.last_model_error_code})" if progress.last_model_error_code else ""
            failure = progress.source_failure
            source_error = (
                f"; source tool failure: {failure['operation'] or 'unclassified'}/"
                f"{failure['status']}/{failure['code'] or 'unclassified'}; "
                f"handler invoked: {'yes' if failure['handler_invoked'] else 'no'}"
                if failure is not None else ""
            )
            _progress(
                f"Final-only {cell_label(config)}: {active_stage}; {elapsed}s elapsed; "
                f"model settled/reserved: {progress.settled_model_calls}/{progress.reserved_model_calls}; "
                f"last model: {progress.last_model_status or 'none'}{model_error}; tools: {progress.tool_executions}"
                + acceptance + source_error
            )

        arguments.diagnostic_condition = None
        arguments.diagnostic_stage = "campaign_execution"
        try:
            with observe_source_context() if show_progress else nullcontext():
                attempts = await run_final_only(
                    installations=installations, on_final=on_final,
                    on_cell_start=on_cell_start,
                    on_cell_update=on_cell_update if show_progress or b4_diagnostic else None,
                    **({"case_ids": case_ids} if case_ids is not None else {}),
                    **({"baseline_ids": baseline_ids} if baseline_ids is not None else {}),
                    **({"b4_diagnostic": True} if b4_diagnostic else {}),
                    **({"cell_ids": exact_scope} if exact_scope is not None else {}),
                    **({"b4_cell_ids": exact_b4_scope} if exact_b4_scope is not None else {}),
                    **({"requested_condition": requested_condition} if len(conditions) == 1 else {}),
                )
        except FinalOnlyPendingError as error:
            attempts, pending_id = error.attempts, error.pending_config_id
            if b4_diagnostic:
                attempt = attempts[-1]
                row = _final_only_result(
                    attempt, (None, False), unavailable_reason="standalone-b4-not-officially-scored",
                    headers_by_request=tuple(headers_by_request),
                )
                row.update(_b4_diagnostic_result(attempt, last_routes, fixture=fixture))
                if show_progress and (location := row["failure_location"]) is not None:
                    _progress("Standalone B4 failure location: " + json.dumps(location, sort_keys=True))
                print(json.dumps(row, sort_keys=True), flush=True)
    finally:
        if slow_timer is not None:
            slow_timer.cancel()
        try:
            for installation in installations.values():
                await installation.close()
        finally:
            if review is not None:
                review.close()
    if b4_diagnostic:
        return {
            "kind": "final_summary",
            "status": "completed" if pending_id is None else "stopped-unresolved",
            "mode": "standalone-b4-diagnostic-no-resume",
            **_b4_routing_label(fixture),
            "audit_equivalent": False,
            "planned_b4_cells": len(exact_b4_selected) if exact_b4_selected is not None else sum(map(len, selected)),
            **({"case_scope": "exact-selective-fresh-b4-r1",
                "scheduled_exact_cells": [f"{arm}:{case}:{rep}"
                                          for arm, case, rep in map(b4_final_cell_key, exact_b4_selected)]}
               if exact_b4_selected is not None else {}),
            **({"condition_scope": "single-arm-diagnostic", "scheduled_conditions": list(conditions)}
               if len(conditions) == 1 else {}),
            "attempts": len(attempts),
            "settled_cells": len(agreements),
            "scheduled_cases": list(dict.fromkeys(
                config.scenario.scenario_instance_id for config in selected[0]
            )),
            "unresolved_config_id": pending_id,
        }
    return {
        "kind": "final_summary",
        "status": "completed" if pending_id is None else "stopped-unresolved",
        "mode": "final-only-no-resume",
        "audit_equivalent": False,
        **({
            "baseline_scope": ("exact-selective-baselines-r1" if exact_scope is not None else
                               "selected-paired-baselines-r1"),
            "scheduled_baselines": [baseline for baseline in FINAL_ONLY_BASELINES if baseline in baseline_ids],
        } if baseline_ids is not None else {}),
        **({
            "case_scope": ("exact-selective-fresh-r1" if exact_scope is not None else
                           "user-selected-paired-diagnostic-r1" if explicit_scope else
                           "dev10-paired-pilot-r1" if case_ids is not None else "full-dev30-case-catalog"),
            "scheduled_cases": list(dict.fromkeys(
                config.scenario.scenario_instance_id for arm in selected for config in arm
            )),
            "planned_b1_b3_cells": sum(map(len, selected)),
        } if case_ids is not None or baseline_ids is not None else {}),
        **({"scheduled_exact_cells": [":".join((*key[:3], str(key[3])))
                                      for arm in selected for key in map(final_cell_key, arm)]}
           if exact_scope is not None else {}),
        **({
            "matched_pilot_decision_accuracy": _matched_default_summary(attempts, agreements, baseline_ids=baseline_ids),
        } if exact_scope is None and isinstance(setup.template.common_factors.transport, ObservedResponsesTransport)
             and setup.template.common_factors.transport.settings_evidence_policy in (OPENAI_MODEL_DEFAULTS_POLICY, OPENAI_REQUIRED_CLAIMS_POLICY)
          else {}),
        "unresolved_config_id": pending_id,
        "conditions": [{
            "condition": plan.configs[0].dt_condition,
            "b1_b3_summary": _b1_b3_summary(
                plan, attempts, gold=gold, agreements=agreements, case_ids=case_ids, baseline_ids=baseline_ids,
                exact_cells=exact_scope,
            ),
        } for plan in setup.plans],
    }


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("command", choices=("schema", "prepare", "run", "status", "export"))
    result.add_argument("--work", type=Path)
    result.add_argument("--profile", type=Path)
    result.add_argument("--gemini-model", help="Gemini model ID for the exploratory profile; no profile JSON required.")
    result.add_argument("--openai-model", help="Exact OpenAI GPT model ID; use provider defaults without a profile JSON.")
    result.add_argument("--gemini-resolved-model", help="Expected exact Gemini response modelVersion if it differs from the requested ID.")
    result.add_argument("--max-attempts-per-condition", type=int, help="Optional bound on new attempts per DT condition in this invocation.")
    result.add_argument("--repo", type=Path)
    result.add_argument("--database-env")
    result.add_argument("--key-env")
    result.add_argument("--condition", choices=("both", "on", "off"), default="both")
    result.add_argument("--retain-responses", action="store_true",
                        help="Keep settled structured responses in private WORK/response-review/cases.ndjson (final-only).")
    result.add_argument("--final-only", action="store_true",
                        help="Fresh full matched B1–B3, one JSON result per cell; no campaign checkpoint or resume.")
    result.add_argument("--b4-diagnostic", action="store_true",
                        help="Fresh matched standalone B4; no B3 input, official score or checkpoint.")
    result.add_argument("--b4-sandbox-fixture", type=Path, metavar="FILE",
                        help="Explicit synthetic advisory-only B4 routing manifest; diagnostics, not scoring.")
    result.add_argument("--b4-deferred-sop", action="store_true",
                        help="Standalone B4 experiment: defer SOP until all bounded reported anchors are read.")
    result.add_argument("--b4-role-basis-echo", action="store_true",
                        help="Versioned exact current State binding echo for standalone retrieval replies.")
    result.add_argument("--b4-summary-facts-only", action="store_true",
                        help="Opt into standalone B4 planner factual summary and terminal disposition guidance.")
    result.add_argument("--b4-reported-location-coverage", action="store_true",
                        help="Opt into standalone B4 reported-smoke DT coverage hints and diagnostics.")
    result.add_argument("--b4-planner-evidence-handles", action="store_true",
                        help="Opt into exact owned evidence handles for standalone B4 planning only.")
    result.add_argument("--b4-atomic-claims", action="store_true",
                        help="Opt-in fresh standalone B4 claim-shape diagnostic; leave routing and proof unchanged.")
    result.add_argument("--b4-claim-units", action="store_true",
                        help="Opt into single-edge DT and unbundled SOP planning guidance in standalone B4.")
    result.add_argument("--b4-pilot", action="store_true",
                        help="Freeze a durable matched three-case B4 pilot with original B1–B3 prerequisites.")
    result.add_argument("--baseline", action="append", choices=FINAL_ONLY_BASELINES,
                        help="Repeatable final-only baseline selection; always runs both DT conditions.")
    result.add_argument("--b4-cell", action="append", metavar="ARM:CASE_ID:1",
                        help="Repeatable exact fresh standalone B4 cell; validates both original DT plans.")
    result.add_argument("--case-id", action="append", metavar="CASE_ID",
                        help="Repeatable final-only diagnostic: all B1–B3 cells for each exact case in both DT arms.")
    result.add_argument("--cell", action="append", metavar="BASELINE:ARM:CASE_ID:1",
                        help="Repeatable exact fresh final-only cell; no resume, other selectors or paired score.")
    result.add_argument("--dev10", action="store_true",
                        help="Final-only: a fixed paired 10-case pilot from the original DEV30 catalog.")
    result.add_argument("--progress", action="store_true",
                        help="Show final-only planning and active cells on stderr; keep stdout JSON unchanged.")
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
            "fix": "A runtime value failed the installed schema. Keep the original work and use the redacted diagnosis to inspect the failing runtime contract.",
        }
    return {
        "status": "blocked",
        "code": "RUNTIME_ARTIFACT_REJECTED",
        "error_type": "ArtifactRejectedError",
        "runtime_rejection": planning_parse_rejection(error),
        "fix": "A runtime artifact failed verification. Keep the original work and use the redacted diagnosis to inspect the original artifact contract.",
    }


def main(argv: list[str] | None = None) -> int:
    arguments = parser().parse_args(argv)
    arguments.diagnostic_stage = "arguments"
    try:
        requested_cases = _requested_final_case_ids(arguments)
        _requested_final_baseline_ids(arguments)
        if arguments.b4_diagnostic and (
            arguments.command != "run" or not arguments.final_only
            or arguments.b4_pilot or arguments.baseline
            or not (arguments.case_id or arguments.dev10 or arguments.b4_cell)
        ):
            raise SetupError(
                "B4_DIAGNOSTIC_SCOPE_REQUIRED",
                "Use run --final-only --b4-diagnostic with --case-id, --dev10 or --b4-cell, without --baseline.",
            )
        if arguments.b4_deferred_sop and not arguments.b4_diagnostic:
            raise SetupError("B4_DEFERRED_SOP_REQUIRES_DIAGNOSTIC",
                             "Use --b4-deferred-sop only with a fresh standalone B4 diagnostic.")
        if arguments.b4_role_basis_echo and not arguments.b4_diagnostic:
            raise SetupError("B4_ROLE_BASIS_ECHO_REQUIRES_DIAGNOSTIC",
                             "Use --b4-role-basis-echo only with a fresh standalone B4 diagnostic.")
        if arguments.b4_summary_facts_only and not arguments.b4_diagnostic:
            raise SetupError("B4_SUMMARY_FACTS_REQUIRES_DIAGNOSTIC",
                             "Use --b4-summary-facts-only only with a fresh standalone B4 diagnostic.")
        if arguments.b4_reported_location_coverage and not arguments.b4_diagnostic:
            raise SetupError("B4_REPORTED_LOCATION_COVERAGE_REQUIRES_DIAGNOSTIC",
                             "Use --b4-reported-location-coverage only with a fresh standalone B4 diagnostic.")
        if arguments.b4_planner_evidence_handles and not arguments.b4_diagnostic:
            raise SetupError("B4_PLANNING_EVIDENCE_HANDLES_REQUIRES_DIAGNOSTIC",
                             "Use --b4-planner-evidence-handles only with a fresh standalone B4 diagnostic.")
        if arguments.b4_claim_units and not (arguments.b4_diagnostic and arguments.b4_atomic_claims):
            raise SetupError("B4_CLAIM_UNITS_REQUIRES_ATOMIC_DIAGNOSTIC",
                             "Use --b4-claim-units only with standalone B4 and --b4-atomic-claims.")
        if arguments.b4_atomic_claims and not arguments.b4_diagnostic:
            raise SetupError("B4_ATOMIC_CLAIMS_REQUIRES_DIAGNOSTIC",
                             "Use --b4-atomic-claims only with a fresh standalone B4 diagnostic.")
        if arguments.b4_sandbox_fixture is not None and not arguments.b4_diagnostic:
            raise SetupError(
                "B4_SANDBOX_REQUIRES_DIAGNOSTIC",
                "Use --b4-sandbox-fixture only with run --final-only --b4-diagnostic.",
            )
        _requested_exact_cells(arguments)
        if arguments.b4_pilot and (arguments.final_only or arguments.dev10 or arguments.command == "schema"):
            raise SetupError("B4_PILOT_REQUIRES_DURABLE",
                             "Use --b4-pilot with durable prepare/run, not --final-only or --dev10.")
        if arguments.retain_responses and not arguments.final_only:
            raise SetupError("RETAIN_RESPONSES_REQUIRES_FINAL_ONLY", "Use --retain-responses with run --final-only.")
        if arguments.dev10 and not arguments.final_only:
            raise SetupError("DEV10_REQUIRES_FINAL_ONLY", "Use --dev10 with run --final-only.")
        if arguments.progress and not arguments.final_only:
            raise SetupError("PROGRESS_REQUIRES_FINAL_ONLY", "Use --progress with run --final-only.")
        if arguments.final_only and (
            arguments.command != "run"
            or arguments.max_attempts_per_condition is not None or arguments.b4_on is not None
            or arguments.b4_off is not None or arguments.output is not None
        ):
            raise SetupError(
                "FINAL_ONLY_FULL_B1_B3_REQUIRED",
                "Use --final-only with run, both DT conditions, no attempt cap, B4 admissions or --output.",
            )
        if arguments.final_only:
            try:
                final_only_conditions(arguments.condition, b4_diagnostic=arguments.b4_diagnostic,
                                      case_ids=requested_cases)
            except ValueError as error:
                raise SetupError("FINAL_ONLY_CONDITION_SCOPE_INVALID", str(error)) from error
        if arguments.command == "schema":
            print(json.dumps(profile_schema(), sort_keys=True))
            return 0
        if arguments.work is None:
            raise SetupError(
                "WORK_REQUIRED", "Add --work DIRECTORY outside Git on the WSL Linux filesystem."
            )
        if arguments.max_attempts_per_condition is not None and (
            arguments.command != "run" or arguments.max_attempts_per_condition < 1
        ):
            raise SetupError("ATTEMPT_LIMIT_INVALID", "Use a positive --max-attempts-per-condition with run.")
        if arguments.command == "export" and arguments.condition != "both":
            raise SetupError(
                "EXPORT_REQUIRES_BOTH_CONDITIONS",
                "Omit --condition when exporting the matched two-condition campaign.",
            )
        if arguments.command in {"status", "export"} and not (arguments.work / "setup").exists():
            if arguments.command == "status":
                print(json.dumps({"status": "not-prepared", "runtime_verified": False}))
                return 0
            raise SetupError(
                "SETUP_REQUIRED",
                "Prepare this work directory before exporting; no files were created.",
            )
        arguments.diagnostic_stage = "setup"
        setup = prepare(arguments)
        if arguments.command == "prepare":
            result: object = {
                "status": "prepared-not-runtime-verified",
                "planned_cells": sum(len(plan.configs) for plan in setup.plans),
                "allocations": [_allocation(plan) | _pilot_denominators(plan) for plan in setup.plans],
                "provider_accessed": False,
            }
        elif arguments.final_only:
            if arguments.progress:
                with observe_openai_transport(lambda event: _progress(
                    "OpenAI transport " + json.dumps(event, sort_keys=True)
                )):
                    final = asyncio.run(operate_final_only(setup, arguments))
            else:
                final = asyncio.run(operate_final_only(setup, arguments))
            print(json.dumps(final, sort_keys=True), flush=True)
            return 0 if final["status"] == "completed" else 1
        elif arguments.command == "export":
            from incident_platform.evaluation.dev30_campaign_cli import main as export_main

            rows = asyncio.run(operate(setup, arguments))
            arguments.diagnostic_stage = "report_export"
            output = arguments.output or setup.work / "scores.json"
            if output.exists():
                raise SetupError(
                    "REPORT_EXISTS",
                    "Choose a new --output path; original reports are not overwritten.",
                )
            command = [
                "score",
                "--repo",
                str(setup.root),
                "--model-key",
                setup.template.suite_id,
                "--native-family",
                "observed8",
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
        else:
            result = asyncio.run(operate(setup, arguments))
        print(json.dumps(result, sort_keys=True))
        return 0
    except SetupError as error:
        diagnostic = {"status": "blocked", "code": error.code, "fix": error.fix}
    except MissingEnvironmentError:
        diagnostic = {
            "status": "blocked",
            "code": "ENVIRONMENT_MISSING",
            "fix": "Fill the variable names saved in setup/runtime.json once in the checkout's ignored .env, or set them in process environment. Explicit empty process values override .env. Never pass secret values as arguments.",
        }
    except LocalEnvironmentError:
        diagnostic = {
            "status": "blocked",
            "code": "LOCAL_ENVIRONMENT_INVALID",
            "fix": "Use a regular UTF-8 .env file in the checkout (maximum 64 KiB), without duplicate selected names or malformed dotenv syntax. Do not use symlinks/.env.example or a Modal credential name for Responses.",
        }
    except (ValidationError, ArtifactRejectedError) as error:
        if arguments.diagnostic_stage == "campaign_execution":
            diagnostic = _runtime_rejection(error)
        else:
            diagnostic = {
                "status": "blocked",
                "code": "PROFILE_OR_SETUP_INVALID",
                "fix": "Check the profile schema and original setup files. Preserve explicit null/absent fields and use a new work directory for changed factors.",
            }
    except CheckpointConflictError:
        diagnostic = {
            "status": "blocked",
            "code": "CHECKPOINT_CONFLICT",
            "fix": "Stop concurrent writers and retain the original checkpoint. Reconcile uncertain work; do not delete receipts or locks.",
        }
    except SQLAlchemyError:
        diagnostic = {
            "status": "blocked",
            "code": "DATABASE_UNAVAILABLE",
            "fix": "Check the database environment variable, reachable PostgreSQL and the existing repository schema. No migration is run automatically.",
        }
    except (OSError, ValueError, TypeError, RuntimeError) as error:
        diagnostic = {
            "error_type": type(error).__name__,
            "status": "blocked",
            "code": "ORIGINAL_INPUT_OR_OWNER_REJECTED",
            "fix": {
                "profile_selection": "Check that the selected --profile exists and is readable.",
                "plan_freeze": "Check that the original scenario and source files are present.",
                "saved_plan_revalidation": "Check the original setup and scenario/source files; do not refreeze over this work directory.",
                "runtime_installation": "Check that the saved runtime, database configuration and authority paths belong to this campaign.",
                "checkpoint_inspection": "Use the original private checkpoint and original database. Do not delete locks or receipts.",
                "b4_admission": "Check the reviewed admission against the exact B1–B3 attempts, failure analysis and B4 plan.",
                "report_export": "Check the output path and the original status/archives for both conditions.",
            }.get(
                arguments.diagnostic_stage,
                "Keep the original checkpoints and inspect the reported stage before retrying.",
            ),
        }
        if arguments.diagnostic_stage == "campaign_execution":
            detail = durable_rejection_detail(error)
            if detail is not None:
                diagnostic["durable_rejection"] = detail
    diagnostic["stage"] = arguments.diagnostic_stage
    condition = getattr(arguments, "diagnostic_condition", None)
    if condition is not None and arguments.diagnostic_stage != "report_export":
        diagnostic["condition"] = condition
    transport = getattr(arguments, "diagnostic_transport", None)
    if transport is not None:
        diagnostic["transport"] = transport
    print(json.dumps(diagnostic))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
