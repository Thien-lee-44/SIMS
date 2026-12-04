"""Check a run against the original evidence and database records."""

from collections.abc import Callable
from pathlib import Path

from incident_platform.contracts.baselines import B1
from incident_platform.contracts.incident_reply import (
    HUMAN_HANDOFF,
    INFORMATION_REQUIRED,
    POLICY_HANDOFF,
)
from incident_platform.contracts.raw_evidence import bind_raw_evidence
from incident_platform.experiments.inputs.settings import (
    ObservedNativeConfig,
    ObservedRoleConfiguration,
    check_run_settings_hashes,
)
from incident_platform.experiments.runs.run_dependencies import (
    ObservedAttemptIds,
    RunEvidenceInput,
)
from incident_platform.experiments.sources.setup_case_sources import CaseSourceSetup
from incident_platform.experiments.sources.source_read_log import CaseSourceLog
from incident_platform.experiments.storage.archive import ObservedNativeAttempt
from incident_platform.experiments.storage.run_records import RUN_COMPLETED, path_safe_id
from incident_platform.inference.model import RunContext
from incident_platform.output.reference_output import (
    RAW_EVIDENCE_SCOPE_BASIS,
    RawEvidenceScopeBasis,
)
from incident_platform.persistence.decisions.final_decision_records import DECISION_NOT_FINISHED
from incident_platform.persistence.roles.role_record_kinds import RoleRecordKind
from incident_platform.persistence.roles.source_output_check_records import (
    observed_acceptance_record,
)
from incident_platform.persistence.roles.source_role_history_store import SourceRoleHistoryStore
from incident_platform.persistence.roles.source_role_records import ObservedRoleProfile
from incident_platform.persistence.roles.source_run_completion import SourceRunCompletionStore
from incident_platform.persistence.state_store import PostgresStore
from incident_platform.state.binding import bind_incident_state


def _never_clock() -> str:
    raise RuntimeError("Checking earlier results cannot create a new command.")


def _original_bytes(saved_result: dict[str, bytes], original: dict[str, bytes], *, complete: bool) -> None:
    if (complete and saved_result != original) or any(original.get(name) != raw for name, raw in saved_result.items()):
        raise ValueError("The archived files differ from the original files returned by the installed store.")


def _source_not_started(attempt: ObservedNativeAttempt, authority: Path) -> bool:
    """An authenticated early failure makes no source-observation readiness claim."""
    record = attempt.record
    if (record.execution_status == RUN_COMPLETED or record.failure_details is None
        or record.failure_details.get("stage") not in ("reserved", "ingestion")
        or attempt.calls or attempt.tools or attempt.source_receipts or attempt.acceptance is not None
        or attempt.role_history_files or attempt.decision_files or record.role_execution_id is not None
        or record.decision_command_id is not None or "scenario-run" in attempt.inputs):
        return False
    if any(parent.is_symlink() for parent in (authority, *authority.parents)):
        raise ValueError("original source authority cannot contain symbolic links")
    return not authority.exists() or (authority.is_dir() and
        all(path.name == ".coordinator.lock" for path in authority.iterdir()))


async def check_original_run_artifacts(
    *, store: PostgresStore, config: ObservedNativeConfig, attempt: ObservedNativeAttempt,
    sources_for: Callable[[ObservedNativeConfig, ObservedAttemptIds], CaseSourceSetup],
    raw_for: Callable[[RunContext], RunEvidenceInput],
    source_checkpoint: Callable[[ObservedNativeConfig, ObservedAttemptIds], CaseSourceLog],
    authority_directory: Path, service_id: str,
) -> None:
    """Verify historical originals; the installed factory also authenticates native origin.

    A failed run keeps the records acknowledged before it stopped. A complete
    archive includes the entire original history and the final result.
    """
    config_hash = check_run_settings_hashes(config)
    record = attempt.record
    if (record.config_id, record.config_hash, record.configuration) != (
        config.config_id, config.config_hash, config.configuration
    ):
        raise ValueError("The settings used to check the original run differ from the archive.")
    complete = record.execution_status == RUN_COMPLETED
    ids = ObservedAttemptIds(config.config_id, record.run_id, record.trace_id, record.incident_id,
        record.ingestion_trace_id, record.role_execution_id or record.run_id,
        record.retry_of_run_id)
    ingestion_context = RunContext(run_id=record.run_id, incident_id=record.incident_id,
        trace_id=record.ingestion_trace_id, state_version=None, role=None)
    expected_authority = authority_directory.absolute() / "sources" / path_safe_id(record.run_id)
    # These concrete factories reopen only. Missing authority cannot be replaced
    # with newly created empty directories during archive inspection.
    if not _source_not_started(attempt, expected_authority):
        installation = sources_for(config, ids)
        selected = installation._selected(ingestion_context)
        if (selected.case_id, selected.dt_mode, selected.ingestion_parent_trace_id) != (
            config.scenario.scenario_instance_id, config.dt_condition, record.ingestion_trace_id
        ):
            raise ValueError("original source installation differs from this run's case/condition")
        checkpoint = source_checkpoint(config, ids)
        if checkpoint.authority_directory != expected_authority or checkpoint.ingestion_context != ingestion_context:
            raise ValueError("source checkpoint is outside the independently installed original authority")
        if complete:
            if config.configuration == B1:
                raw = raw_for(ingestion_context)
                scope = bind_raw_evidence(raw.selection_key, raw.evidence)
                if record.final_basis != RawEvidenceScopeBasis(kind=RAW_EVIDENCE_SCOPE_BASIS, scope=scope):
                    raise ValueError("raw final basis differs from original accepted evidence")
                await checkpoint.verify_original_receipts(attempt.source_receipts,
                    evidence=raw.evidence, raw_scope=scope)
            else:
                await checkpoint.verify_original_receipts(attempt.source_receipts, store=store)
        else:
            await checkpoint.verify_failed_receipts(attempt.source_receipts)
    if config.configuration == B1:
        if attempt.role_history_files or attempt.decision_files or record.role_execution_id or record.decision_command_id:
            raise ValueError("The B1 result must have no incident state or saved role decision.")
        return
    if record.final_basis is not None:
        if isinstance(record.final_basis, RawEvidenceScopeBasis):
            raise ValueError("This configuration needs an incident state for its final result.")
        historical = await store.state_at(record.final_basis.state)
        if bind_incident_state(historical) != record.final_basis.state:
            raise ValueError("The state saved with the final result differs from the original state.")
    if record.role_execution_id is None:
        if complete or attempt.role_history_files or attempt.decision_files or record.decision_command_id is not None:
            raise ValueError("State completion lacks its original role execution")
        return
    specific = config.configuration_specific
    profile = ObservedRoleProfile(schema_id=RoleRecordKind.COMPARISON_PROFILE,
        config_id=config.config_id, config_hash=config_hash.value,
        configuration=config.configuration,
        roles=specific.roles if isinstance(specific, ObservedRoleConfiguration) else (),
        orchestration=specific.orchestration if isinstance(specific, ObservedRoleConfiguration) else None,
        max_agent_calls=config.common_factors.resources.max_calls,
        run_limits=config.common_factors.acceptance.policy)
    role_history_store = SourceRoleHistoryStore(store, service_id=service_id, profile=profile, calls=None, clock=_never_clock)
    if record.decision_command_id is not None and record.decision_command_id != record.role_execution_id:
        raise ValueError("final command differs from original role execution")
    completion_store = SourceRunCompletionStore(role_history_store, sources=None, clock=_never_clock)
    history, original_role_history_files, original_decision_files, outcome = await completion_store.read_recorded_execution(
        record.role_execution_id, include_completion=record.decision_command_id is not None,
    )
    if (history.execution.initial_basis.run_id, history.execution.initial_basis.incident_id,
        history.execution.trace_id) != (record.run_id, record.incident_id, record.trace_id):
        raise ValueError("original role history belongs to another run/trace/incident")
    _original_bytes(attempt.role_history_files, original_role_history_files, complete=complete)
    if complete:
        if history.reserved_role is not None:
            raise ValueError("The finished result still has an unfinished role.")
        if record.final_outcome != POLICY_HANDOFF or history.acceptance is not None or attempt.acceptance is not None:
            original = history.acceptance
            saved_result = attempt.acceptance
            if original is None or saved_result is None or (
                original.planning_call_id, original.verifier_call_id, original.candidate, original.acceptance,
            ) != (saved_result.planning_call_id, saved_result.verifier_call_id, saved_result.candidate,
                  observed_acceptance_record(saved_result.context, saved_result.result)):
                raise ValueError("The archived output check differs from the original completed role record.")
            if original.calls != attempt.calls[:len(original.calls)] or (
                record.final_outcome != POLICY_HANDOFF and original.calls != attempt.calls
            ):
                raise ValueError("original acceptance call prefix differs from archived actual calls")
        if record.decision_command_id != record.role_execution_id:
            raise ValueError("completed State attempt lacks its original final command identity")
    if record.decision_command_id is not None:
        _original_bytes(attempt.decision_files, original_decision_files, complete=complete)
        if outcome is None:
            raise ValueError("archived final command has no original outcome")
        if complete:
            if record.final_outcome == INFORMATION_REQUIRED:
                if outcome.disposition != DECISION_NOT_FINISHED:
                    raise ValueError("information request cannot claim state with a final decision")
            elif outcome.state is None or outcome.state.final_decision.outcome != (
                HUMAN_HANDOFF if record.final_outcome == POLICY_HANDOFF else record.final_outcome
            ):
                raise ValueError("archived final outcome differs from original committed State")
    elif attempt.decision_files:
        raise ValueError("final artifacts lack their original command identity")
