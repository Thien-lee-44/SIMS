"""Original source/State ownership checks after private native origin verification.

The concrete runtime installation first calls verify_private_observed_origin on
the installed campaign authority, including B1's original provider observations.
This module then checks the separate original source and PostgreSQL authorities.
Neither archive hashes nor source-read receipts prove provider output ownership.
Nothing here restores a callable inference owner or changes an uncertain result.
"""

from collections.abc import Callable
from pathlib import Path

from incident_platform.contracts.raw_evidence import bind_raw_evidence
from incident_platform.experiments.dev30_source_checkpoint import OwnedDev30SourceCheckpoint
from incident_platform.experiments.dev30_source_installation import Dev30SourceInstallation
from incident_platform.experiments.observed_native_archive import ObservedNativeAttempt
from incident_platform.experiments.observed_native_records import (
    ObservedNativeConfig, ObservedRoleConfiguration, require_frozen_config,
)
from incident_platform.experiments.observed_runtime_types import ObservedAttemptIds, RawIngestionOwner
from incident_platform.experiments.records import path_safe_id
from incident_platform.inference.model import RunContext
from incident_platform.output.common_model import BoundRawBasis
from incident_platform.persistence.observed_records import observed_acceptance_record
from incident_platform.persistence.observed_role_journal import ObservedRoleJournal
from incident_platform.persistence.observed_role_records import ObservedRoleProfile
from incident_platform.persistence.observed_terminal_commands import ObservedTerminalStore
from incident_platform.persistence.store import PostgresStore
from incident_platform.state.binding import bind_incident_state


def _never_clock() -> str:
    raise RuntimeError("ownership inspection cannot create a new command")


def _original_bytes(retained: dict[str, bytes], original: dict[str, bytes], *, complete: bool) -> None:
    if (complete and retained != original) or any(original.get(name) != raw for name, raw in retained.items()):
        raise ValueError("archived artifacts differ from original installed owner bytes")


def _source_not_started(attempt: ObservedNativeAttempt, authority: Path) -> bool:
    """An authenticated early failure makes no source-observation readiness claim."""
    record = attempt.record
    if (record.execution_status == "completed" or record.failure_details is None
        or record.failure_details.get("stage") not in ("reserved", "ingestion")
        or attempt.calls or attempt.tools or attempt.source_receipts or attempt.acceptance is not None
        or attempt.journals or attempt.terminal_artifacts or record.role_execution_id is not None
        or record.terminal_command_id is not None or "scenario-run" in attempt.inputs):
        return False
    if any(parent.is_symlink() for parent in (authority, *authority.parents)):
        raise ValueError("original source authority cannot contain symbolic links")
    return not authority.exists() or (authority.is_dir() and
        all(path.name == ".coordinator.lock" for path in authority.iterdir()))


async def verify_owned_observed_artifacts(
    *, store: PostgresStore, config: ObservedNativeConfig, attempt: ObservedNativeAttempt,
    sources_for: Callable[[ObservedNativeConfig, ObservedAttemptIds], Dev30SourceInstallation],
    raw_for: Callable[[RunContext], RawIngestionOwner],
    source_checkpoint: Callable[[ObservedNativeConfig, ObservedAttemptIds], OwnedDev30SourceCheckpoint],
    authority_directory: Path, owner_id: str,
) -> None:
    """Verify historical originals; the installed factory also authenticates native origin.

    Failed snapshots may retain only an actual acknowledged artifact prefix. They
    never become completed or resumable merely because more DB bytes now exist.
    Completed snapshots must contain the entire original journal/terminal result.
    """
    require_frozen_config(config)
    record = attempt.record
    if (record.config_id, record.config_hash, record.configuration) != (
        config.config_id, config.config_hash, config.configuration
    ):
        raise ValueError("original ownership inspection configuration differs from archived run")
    complete = record.execution_status == "completed"
    ids = ObservedAttemptIds(config.config_id, record.run_id, record.trace_id, record.incident_id,
        record.ingestion_trace_id, record.role_execution_id or record.run_id,
        record.retry_of_run_id, record.reference_b3_run_id)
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
            if config.configuration == "B1":
                raw = raw_for(ingestion_context)
                scope = bind_raw_evidence(raw.selection_key, raw.evidence)
                if record.final_basis != BoundRawBasis(kind="raw_evidence", scope=scope):
                    raise ValueError("raw final basis differs from original canonical evidence")
                await checkpoint.verify_original_receipts(attempt.source_receipts,
                    evidence=raw.evidence, raw_scope=scope)
            else:
                await checkpoint.verify_original_receipts(attempt.source_receipts, store=store)
        else:
            await checkpoint.verify_failed_receipts(attempt.source_receipts)
    if config.configuration == "B1":
        if attempt.journals or attempt.terminal_artifacts or record.role_execution_id or record.terminal_command_id:
            raise ValueError("raw B1 cannot acquire a hidden canonical State/role terminal artifact")
        return
    if record.final_basis is not None:
        if isinstance(record.final_basis, BoundRawBasis):
            raise ValueError("State configuration cannot retain a raw final basis")
        historical = await store.state_at(record.final_basis.state)
        if bind_incident_state(historical) != record.final_basis.state:
            raise ValueError("archived final active basis differs from original canonical history")
    if record.role_execution_id is None:
        if complete or attempt.journals or attempt.terminal_artifacts or record.terminal_command_id is not None:
            raise ValueError("State completion lacks its original role execution")
        return
    specific = config.configuration_specific
    profile = ObservedRoleProfile(schema_id="owned_role_episode_profile", schema_version="5.0.0",
        config_id=config.config_id, config_hash=config.config_hash.value,
        configuration=config.configuration,
        roles=specific.roles if isinstance(specific, ObservedRoleConfiguration) else (),
        orchestration=specific.orchestration if isinstance(specific, ObservedRoleConfiguration) else None,
        max_agent_calls=config.common_factors.resources.max_calls,
        bounds=config.common_factors.acceptance.policy)
    journal = ObservedRoleJournal(store, owner_id=owner_id, profile=profile, calls=None, clock=_never_clock)
    if record.terminal_command_id is not None and record.terminal_command_id != record.role_execution_id:
        raise ValueError("terminal command differs from original role execution")
    terminal = ObservedTerminalStore(journal, sources=None, clock=_never_clock)
    history, journal_originals, terminal_originals, outcome = await terminal.inspect_owned_execution(
        record.role_execution_id, include_terminal=record.terminal_command_id is not None,
    )
    if (history.execution.initial_basis.run_id, history.execution.initial_basis.incident_id,
        history.execution.trace_id) != (record.run_id, record.incident_id, record.trace_id):
        raise ValueError("original role journal belongs to another run/trace/incident")
    _original_bytes(attempt.journals, journal_originals, complete=complete)
    if complete:
        if history.pending_role is not None:
            raise ValueError("completed archive still has a pending original role")
        if record.terminal_outcome != "policy_handoff" or history.acceptance is not None or attempt.acceptance is not None:
            original = history.acceptance
            retained = attempt.acceptance
            if original is None or retained is None or (
                original.planning_call_id, original.verifier_call_id, original.candidate, original.acceptance,
            ) != (retained.planning_call_id, retained.verifier_call_id, retained.candidate,
                  observed_acceptance_record(retained.context, retained.result)):
                raise ValueError("archived acceptance differs from original owned role completion")
            if original.calls != attempt.calls[:len(original.calls)] or (
                record.terminal_outcome != "policy_handoff" and original.calls != attempt.calls
            ):
                raise ValueError("original acceptance call prefix differs from archived actual calls")
        if record.terminal_command_id != record.role_execution_id:
            raise ValueError("completed State attempt lacks its original terminal command identity")
    if record.terminal_command_id is not None:
        _original_bytes(attempt.terminal_artifacts, terminal_originals, complete=complete)
        if outcome is None:
            raise ValueError("archived terminal command has no original outcome")
        if complete:
            if record.terminal_outcome == "information_required":
                if outcome.disposition != "not_terminal":
                    raise ValueError("information request cannot claim terminal State")
            elif outcome.state is None or outcome.state.terminal.outcome != (
                "human_handoff" if record.terminal_outcome == "policy_handoff" else record.terminal_outcome
            ):
                raise ValueError("archived terminal outcome differs from original committed State")
    elif attempt.terminal_artifacts:
        raise ValueError("terminal artifacts lack their original command identity")
