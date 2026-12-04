"""Prepare and check the inputs for a comparison run."""

import argparse
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from pydantic import SecretStr

from incident_platform.common.environment import EnvironmentSettingsError, MissingEnvironmentError
from incident_platform.common.json_bytes import write_model_json
from incident_platform.contracts.baselines import B4, BASELINES
from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.contracts.run_names import is_routing_check
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.experiments.commands.campaign_progress import (
    print_plan_progress,
    show_progress_message,
)
from incident_platform.experiments.inputs.build_plan import (
    ObservedCampaignTemplate,
    build_observed_plans,
    build_selected_b4_plans,
    load_observed_template,
    read_campaign_scope,
    read_observed_plans,
    rebuild_b4_case_plans,
    select_b4_check_cases,
)
from incident_platform.experiments.inputs.comparison_profile import (
    load_profile,
    make_generate_content_template,
    make_responses_defaults_template,
)
from incident_platform.experiments.inputs.digital_twin_conditions import (
    DIGITAL_TWIN_CONDITIONS,
    DIGITAL_TWIN_OFF,
    DIGITAL_TWIN_ON,
)
from incident_platform.experiments.inputs.runtime_keys import (
    DATABASE_URL_ENV,
    RuntimeEnvironment,
    default_provider_key,
)
from incident_platform.experiments.inputs.settings import ObservedNativePlan
from incident_platform.experiments.inputs.transport_settings import (
    OPENAI_DEFAULTS_POLICY,
    OPENAI_MODEL_DEFAULTS_POLICY,
    OPENAI_REQUIRED_CLAIMS_POLICY,
    OPENAI_SOURCE_EXPOSURE_POLICY,
    OPENAI_SOURCE_LIMIT_POLICIES,
    ObservedGeminiTransport,
    ObservedModalTransport,
    ObservedResponsesTransport,
    ObservedTransportDeclaration,
    ObservedWorkerTransport,
)
from incident_platform.experiments.runs.b4_progress import (
    B4RoutingTestPlan,
    load_b4_routing_test_plan,
    use_b4_routing_test_rules,
)
from incident_platform.experiments.runs.run_selected_cases import (
    CaseRunKey,
)
from incident_platform.experiments.runs.set_up_case import (
    COMPARISON_RUNTIME,
    ObservedRuntimeConfig,
    plan_budget,
)
from incident_platform.experiments.sources.case_catalog import load_comparison_cases
from incident_platform.experiments.storage.publish_files import (
    ExportIntegrityError,
    list_archive_files,
    save_archive_files,
)
from incident_platform.experiments.storage.run_records import (
    FactorReference,
)
from incident_platform.inference import _transformers_tool_worker
from incident_platform.inference.gemini_generate_content import check_generate_content_model_id
from incident_platform.inference.transformers_tool_adapter import (
    MAX_INPUT_CHARS,
    MAX_RESPONSE_BYTES,
    MAX_TIMEOUT_MS,
    MODEL,
)
from incident_platform.output.source_output_settings import observed_policy_version


class CampaignSetupError(Exception):
    def __init__(self, code: str, fix: str) -> None:
        super().__init__(code)
        self.code, self.fix = code, fix


@dataclass(frozen=True)
class CampaignSetup:
    root: Path
    work: Path
    template: ObservedCampaignTemplate
    runtime: ObservedRuntimeConfig
    plans: tuple[ObservedNativePlan, ObservedNativePlan]
    b4_test_plan: B4RoutingTestPlan | None = None

    @property
    def directory(self) -> Path:
        return self.work / "setup"


def count_check_cases(plan: ObservedNativePlan) -> dict[str, object]:
    scope = read_campaign_scope(plan.configs[0].suite_id)
    if scope == "all_cases":
        return {}
    b4 = sum(config.configuration == B4 for config in plan.configs)
    return {
        "campaign_scope": scope,
        "planned_b1_b3_cells": len(plan.configs) - b4,
        "planned_b4_cells": b4,
    }


def _scoped_template(template: ObservedCampaignTemplate, *, case_check: bool,
                     built_from_responses_model: bool = False) -> ObservedCampaignTemplate:
    if case_check and built_from_responses_model:
        # The time limit includes saving the request and result.
        # The physical provider deadline and its saved call limits stay at 60s.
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
    # The B4 check ID also covers this longer time limit.
    return select_b4_check_cases(template) if case_check else template


def repository_root(explicit: Path | None) -> Path:
    choices = (explicit,) if explicit is not None else (Path.cwd(), *Path.cwd().parents)
    for candidate in choices:
        if (
            candidate is not None
            and (candidate / "scenarios").is_dir()
            and (candidate / "apps/api/pyproject.toml").is_file()
        ):
            return candidate.resolve()
    raise CampaignSetupError("REPOSITORY_NOT_FOUND", "Run from the checkout, or provide --repo CHECKOUT.")


def _read_setup(root: Path, work: Path, *, for_execution: bool = False) -> CampaignSetup:
    directory = work / "setup"
    template = load_observed_template((directory / "template.json").read_bytes())
    if for_execution:
        _template_transport_check(template)
    runtime = ObservedRuntimeConfig.model_validate(
        strict_json_loads((directory / "runtime.json").read_bytes())
    )
    plans = read_observed_plans(directory / "plans", progress=print_plan_progress)
    # Rebuilding checks every source and the complete matrix; equality also binds
    # the saved operator template. Do not run the same full validation twice.
    print(
        "Checking the saved plans. This may take several minutes.",
        file=sys.stderr,
        flush=True,
    )
    rebuilt = (
        rebuild_b4_case_plans(root, template, frozenset(config.scenario.scenario_instance_id for config in plans[0].configs))
        if is_routing_check(template.suite_id)
        else build_observed_plans(root, template, progress=print_plan_progress)
    )
    if plans != rebuilt:
        raise CampaignSetupError(
            "SETUP_CHANGED", "Restore the original setup; use a new --work for a different profile."
        )
    expected = tuple(plan_budget(plan) for plan in plans)
    if runtime.allocations != expected or any(
        getattr(runtime, total) != sum(getattr(item, field) for item in expected)
        for total, field in (
            ("max_total_attempts", "max_attempts"),
            ("max_total_model_calls", "max_model_calls"),
            ("max_total_reserved_output_tokens", "max_reserved_output_tokens"),
        )
    ):
        raise CampaignSetupError(
            "ALLOCATION_CHANGED", "Restore runtime.json generated from these exact plans."
        )
    return CampaignSetup(root, work, template, runtime, plans)


_SETUP_FILES = {
    "template.json",
    "runtime.json",
    *(f"plans/dt-{condition}/plan.json" for condition in DIGITAL_TWIN_CONDITIONS),
}


def prepare(arguments: argparse.Namespace) -> CampaignSetup:
    root, work = repository_root(arguments.repo), arguments.work.absolute()
    if work.resolve().is_relative_to(root):
        raise CampaignSetupError(
            "WORK_INSIDE_REPOSITORY",
            "Choose --work outside the Git checkout, for example ~/sims-runs/model-a.",
        )
    if any(path.is_symlink() for path in (work, *work.parents)):
        raise CampaignSetupError(
            "WORK_DIRECTORY_LINK", "Choose a directory that is not a link."
        )
    b4_case_check = getattr(arguments, "b4_case_check", False)
    reading = arguments.command in {"status", "export"}
    if work.exists() and (not work.is_dir() or (not reading and any(entry.name != "setup" for entry in work.iterdir()))):
        raise CampaignSetupError("WORK_ALREADY_USED", "Open the saved results or choose a new work directory.")
    if (work / "setup").exists() or (work / "setup").is_symlink():
        try:
            saved_files = list_archive_files(work / "setup")
        except (FileNotFoundError, NotADirectoryError, ExportIntegrityError):
            saved_files = set()
        if saved_files != _SETUP_FILES:
            raise CampaignSetupError("WORK_ALREADY_USED", "Open the saved results or choose a new work directory.")
    model_id: str | None = getattr(arguments, "gemini_model", None)
    resolved_model_id: str | None = getattr(arguments, "gemini_resolved_model", None)
    openai_model_id: str | None = getattr(arguments, "openai_model", None)
    if openai_model_id is not None and not re.fullmatch(
        r"gpt-[a-z0-9]+(?:[.-][a-z0-9]+)*", openai_model_id
    ):
        raise CampaignSetupError(
            "OPENAI_MODEL_ID_INVALID",
            "Use an exact OpenAI GPT model ID without a router prefix or URL.",
        )
    try:
        for supplied_model in (model_id, resolved_model_id):
            if supplied_model is not None:
                check_generate_content_model_id(supplied_model)
    except ValueError:
        raise CampaignSetupError(
            "GEMINI_MODEL_ID_INVALID",
            "Use a Gemini model ID without models/, spaces, or a URL.",
        ) from None
    if model_id is None and resolved_model_id is not None:
        raise CampaignSetupError("PROFILE_SELECTION_CONFLICT", "Supply --gemini-model with --gemini-resolved-model.")
    selected = (model_id, openai_model_id, arguments.profile)
    if sum(value is not None for value in selected) > 1:
        raise CampaignSetupError(
            "PROFILE_SELECTION_CONFLICT", "Choose one of --gemini-model, --openai-model or --profile."
        )
    if (work / "setup").exists():
        arguments.error_stage = "saved_plan_revalidation"
        setup = _read_setup(root, work, for_execution=arguments.command == "run")
        if reading:
            return setup
        if uses_b4_test_settings(arguments):
            raise CampaignSetupError("B4_SELECTION_NEEDS_NEW_WORK", "Choose a new work directory for the selected B4 settings.")
        arguments.error_stage = "profile_selection"
        saved_case_check = read_campaign_scope(setup.template.suite_id) != "all_cases"
        if b4_case_check and not saved_case_check:
            raise CampaignSetupError(
                "B4_CASE_CHECK_REQUIRES_NEW_WORK", "The saved full plan cannot be converted; choose a new --work."
            )
        if arguments.profile is not None and write_model_json(_scoped_template(
            load_profile(arguments.profile.read_bytes(), root), case_check=saved_case_check
        )) != write_model_json(setup.template):
            raise CampaignSetupError(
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
            raise CampaignSetupError("PROFILE_CHANGED", "Use the saved Gemini model or a different --work directory.")
        if openai_model_id is not None and (
            not isinstance(saved_transport, ObservedResponsesTransport)
            or saved_transport.settings_evidence_policy not in (OPENAI_DEFAULTS_POLICY, OPENAI_MODEL_DEFAULTS_POLICY, OPENAI_REQUIRED_CLAIMS_POLICY)
            or setup.template.common_factors.model.model_id != openai_model_id
        ):
            raise CampaignSetupError(
                "PROFILE_CHANGED", "Use the saved OpenAI model or a different --work directory."
            )
        if arguments.command == "run" and openai_model_id is not None and (
            isinstance(saved_transport, ObservedResponsesTransport)
            and saved_transport.parallel_tool_calls is not False
        ):
            raise CampaignSetupError(
                "OPENAI_SERIAL_TOOLS_REQUIRES_NEW_WORK",
                "Choose a new --work for serial tool calls.",
            )
        if arguments.command == "run" and openai_model_id is not None and (
            isinstance(saved_transport, ObservedResponsesTransport)
            and saved_transport.tool_choice_policy not in OPENAI_SOURCE_LIMIT_POLICIES
        ):
            raise CampaignSetupError(
                "SOURCE_CALL_LIMITS_NEED_NEW_WORK",
                "Choose a new --work directory to limit model tool calls.",
            )
        if arguments.command == "run" and openai_model_id is not None and (
            isinstance(saved_transport, ObservedResponsesTransport)
            and saved_transport.source_tool_exposure != OPENAI_SOURCE_EXPOSURE_POLICY
        ):
            raise CampaignSetupError(
                "OPENAI_SOURCE_EXPOSURE_REQUIRES_NEW_WORK",
                "Choose a new --work to set up tools for each Digital Twin condition.",
            )
        for supplied, saved in (
            (arguments.database_env, setup.runtime.database_url_env),
            (arguments.key_env, setup.runtime.provider_key_env),
        ):
            if supplied is not None and supplied != saved:
                raise CampaignSetupError(
                    "ENVIRONMENT_SELECTION_CHANGED",
                    "Use the environment variable names saved during preparation.",
                )
        return setup
    if all(value is None for value in selected):
        raise CampaignSetupError(
            "PROFILE_REQUIRED",
            "Supply --gemini-model MODEL, --openai-model MODEL or --profile FILE for a new work directory.",
        )
    arguments.error_stage = "profile_selection"
    if model_id is not None:
        template = make_generate_content_template(root, model_id, resolved_model_id)
    elif openai_model_id is not None:
        template = make_responses_defaults_template(root, openai_model_id)
    else:
        assert arguments.profile is not None
        template = load_profile(arguments.profile.read_bytes(), root)
    template = _scoped_template(
        template, case_check=b4_case_check,
        built_from_responses_model=openai_model_id is not None,
    )
    routing_test_path = getattr(arguments, "b4_test_plan", None)
    routing_test_plan = None
    if routing_test_path is not None:
        arguments.error_stage = "b4_routing_test_data"
        try:
            routing_test_plan = load_b4_routing_test_plan(routing_test_path, root)
            template = use_b4_routing_test_rules(template, routing_test_plan)
        except (ArtifactRejectedError, OSError, ValueError) as error:
            raise CampaignSetupError(
                "B4_ROUTING_TEST_DATA_INVALID",
                "Use the matching routing test plan and its original case sources.",
            ) from error
        requested = b4_test_case_ids(read_case_selection(arguments))
        if requested is None or not requested <= {entry.case_id for entry in routing_test_plan.cases}:
            raise CampaignSetupError(
                "B4_CASE_MISSING_FROM_ROUTING_TEST_DATA",
                "Select case IDs from the B4 routing test file.",
            )
    if arguments.command == "run":
        _template_transport_check(template)
    show_plan_progress = arguments.command == "prepare" or getattr(arguments, "progress", False)
    if show_plan_progress:
        print(
            "Saving fixed plans for both Digital Twin settings. This may take several minutes.",
            file=sys.stderr,
            flush=True,
        )
    arguments.error_stage = "build_run_plan"
    if uses_b4_test_settings(arguments):
        template, plans = build_selected_b4_plans(
            root, template, b4_test_case_ids(read_case_selection(arguments)),
            progress=print_plan_progress if show_plan_progress else None,
            atomic_claims=getattr(arguments, "b4_atomic_claims", False),
            planning_evidence_handles=getattr(arguments, "b4_planner_evidence_handles", False),
            reported_location_coverage=getattr(arguments, "b4_reported_location_coverage", False),
            summarize_cited_facts=getattr(arguments, "b4_summarize_cited_facts", False),
            role_basis_echo=getattr(arguments, "b4_role_basis_echo", False),
            deferred_sop=getattr(arguments, "b4_deferred_sop", False),
            claim_units=getattr(arguments, "b4_claim_units", False),
        )
    else:
        plans = build_observed_plans(root, template, progress=print_plan_progress if show_plan_progress else None)
    allocations = tuple(plan_budget(plan) for plan in plans)
    runtime = ObservedRuntimeConfig(
        schema_id=COMPARISON_RUNTIME,
        service_id="campaign-operator",
        database_url_env=arguments.database_env or DATABASE_URL_ENV,
        provider_key_env=arguments.key_env
        or default_provider_key(template.common_factors.transport.kind),
        allocations=allocations,
        max_total_attempts=sum(item.max_attempts for item in allocations),
        max_total_model_calls=sum(item.max_model_calls for item in allocations),
        max_total_reserved_output_tokens=sum(
            item.max_reserved_output_tokens for item in allocations
        ),
    )
    files = {"template.json": write_model_json(template), "runtime.json": write_model_json(runtime)}
    files.update(
        {f"plans/dt-{plan.configs[0].dt_condition}/plan.json": write_model_json(plan) for plan in plans}
    )

    def verify(directory: Path) -> None:
        if any((directory / name).read_bytes() != raw for name, raw in files.items()):
            raise CampaignSetupError("SETUP_CHANGED", "Retry preparation in a new empty --work directory.")

    if show_plan_progress:
        show_progress_message("Saving checked plans to the work directory")
    save_archive_files(work / "setup", files, verify)
    return CampaignSetup(root, work, template, runtime, plans, routing_test_plan)


def _requested_transport_check(transport: ObservedTransportDeclaration, seed: int | None) -> None:
    if isinstance(transport, ObservedModalTransport):
        raise CampaignSetupError(
            "MODAL_SETTINGS_UNATTESTED",
            "The installed Modal adapter reports provider_managed settings, but the verifier requires applied settings. "
            "Obtain a reviewed effective-settings transport/profile; do not edit the verifier or label requested values as applied.",
        )
    if isinstance(transport, (ObservedGeminiTransport, ObservedWorkerTransport)):
        return
    if seed is not None:
        raise CampaignSetupError(
            "RESPONSES_SEED_UNSUPPORTED",
            "The installed Responses adapter cannot apply a requested seed. Use a separately approved compatible profile in a new work directory.",
        )


def _template_transport_check(template: ObservedCampaignTemplate) -> None:
    common = template.common_factors
    if isinstance(common.transport, ObservedWorkerTransport):
        settings = common.inference.settings
        if (
            common.model != MODEL or settings.temperature != 0.0 or settings.top_p is not None
            or settings.seed is not None or any(item.randomness.requested_seed is not None for item in template.repetitions)
            or settings.max_output_tokens is None
            or settings.max_output_tokens > _transformers_tool_worker.MAX_OUTPUT_TOKENS
            or common.inference.timeout_ms > MAX_TIMEOUT_MS
            or common.transport.limits.max_request_bytes != MAX_INPUT_CHARS
            or common.transport.limits.max_response_bytes != MAX_RESPONSE_BYTES
        ):
            raise CampaignSetupError("WORKER_SETTINGS_INVALID", "Use the checked model and limits for the installed worker.")
    for repetition in template.repetitions:
        _requested_transport_check(
            template.common_factors.transport, repetition.randomness.requested_seed
        )


def transport_check(setup: CampaignSetup) -> None:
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
        raise CampaignSetupError(
            "ENVIRONMENT_MISSING",
            f"Set {name} in the checkout's ignored .env. An empty shell value overrides the file.",
        ) from error
    except EnvironmentSettingsError as error:
        raise CampaignSetupError(
            "RUN_ENVIRONMENT_INVALID",
            f"Check the selected name {name} and the checkout's regular UTF-8 .env "
            "for invalid syntax, duplicate selected names or an unsafe file.",
        ) from error


def credential_check(setup: CampaignSetup, *, provider: bool) -> None:
    private = RuntimeEnvironment(
        setup.root,
        setup.runtime.database_url_env,
        setup.runtime.provider_key_env,
        setup.template.common_factors.transport.kind,
    )
    _check_credential(private.database_name, private.database)
    if provider and private.provider_name is not None:
        _check_credential(private.provider_name, private.provider)




def _requested_case_ids(arguments: argparse.Namespace) -> frozenset[str] | None:
    explicit = tuple(getattr(arguments, "case_id", ()) or ())
    standard_cases = getattr(arguments, "standard_cases", False)
    if explicit:
        if standard_cases or getattr(arguments, "b4_case_check", False):
            raise CampaignSetupError("CASE_SCOPE_CONFLICT", "Use --case-id without --standard-cases or --b4-case-check.")
        if arguments.command != "run":
            raise CampaignSetupError("CASE_SELECTION_NEEDS_RUN", "Use --case-id with run.")
        if len(set(explicit)) != len(explicit):
            raise CampaignSetupError("CASE_SCOPE_DUPLICATE", "Supply each --case-id only once.")
        return frozenset(explicit)
    if standard_cases:
        root = repository_root(getattr(arguments, "repo", None))
        return frozenset(case.case_id for case in load_comparison_cases(root) if case.in_standard_set)
    return None


def _requested_baselines(arguments: argparse.Namespace) -> frozenset[str] | None:
    explicit = tuple(getattr(arguments, "baseline", ()) or ())
    if not explicit:
        return None
    if arguments.command != "run":
        raise CampaignSetupError("BASELINE_SCOPE_REQUIRES_RUN", "Use --baseline with run.")
    if len(set(explicit)) != len(explicit):
        raise CampaignSetupError("BASELINE_SCOPE_DUPLICATE", "Supply each --baseline only once.")
    return frozenset(explicit)


def _requested_exact_cells(arguments: argparse.Namespace) -> frozenset[CaseRunKey] | None:
    supplied = getattr(arguments, "cell", ()) or ()
    if not supplied:
        return None
    if (arguments.command != "run"
            or any(getattr(arguments, option, False)
                   for option in ("baseline", "case_id", "standard_cases", "b4_case_check"))):
        raise CampaignSetupError("EXACT_CELL_SCOPE_CONFLICT",
                         "Use --cell with run and no other case selection flags.")
    result: set[CaseRunKey] = set()
    for raw in supplied:
        fields = raw.split(":")
        if (len(fields) != 4 or fields[0] not in BASELINES or fields[1] not in (DIGITAL_TWIN_ON, DIGITAL_TWIN_OFF)
                or not fields[2] or not re.fullmatch(r"[1-9][0-9]*", fields[3])):
            raise CampaignSetupError("EXACT_CELL_INVALID", "Use --cell BASELINE:on|off:CASE_ID:REPETITION.")
        baseline, arm, case, repetition = fields
        key = (baseline, arm, case, int(repetition))
        if key in result:
            raise CampaignSetupError("EXACT_CELL_DUPLICATE", "Specify each exact cell only once.")
        result.add(key)
    return frozenset(result)


@dataclass(frozen=True)
class _CaseSelection:
    case_ids: frozenset[str] | None
    baseline_ids: frozenset[str] | None
    exact_cells: frozenset[CaseRunKey] | None
    explicit: bool

    @property
    def b4_only(self) -> bool:
        return self.baseline_ids == frozenset({B4})


def read_case_selection(arguments: argparse.Namespace) -> _CaseSelection:
    saved = getattr(arguments, "case_selection", None)
    if isinstance(saved, _CaseSelection):
        return saved
    case_ids = _requested_case_ids(arguments)
    baseline_ids = _requested_baselines(arguments)
    cells = _requested_exact_cells(arguments)
    if cells is not None:
        baseline_ids = frozenset(cell[0] for cell in cells)
    return _CaseSelection(
        case_ids, baseline_ids, cells,
        cells is not None or bool(getattr(arguments, "case_id", ())),
    )


def uses_b4_test_settings(arguments: argparse.Namespace) -> bool:
    return any(getattr(arguments, option, False) for option in (
        "b4_test_plan", "b4_deferred_sop", "b4_role_basis_echo", "b4_summarize_cited_facts",
        "b4_reported_location_coverage", "b4_planner_evidence_handles", "b4_atomic_claims",
        "b4_claim_units",
    ))


def b4_test_case_ids(selection: _CaseSelection) -> frozenset[str] | None:
    if selection.exact_cells is not None:
        return frozenset(cell[2] for cell in selection.exact_cells)
    return selection.case_ids
