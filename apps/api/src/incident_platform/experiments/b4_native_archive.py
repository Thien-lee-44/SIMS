"""Write-once native B4 owner archive using separate exact v7 manifest.

The archive retains original owned workflow/adaptive/child event documents,
not a fabricated single trace. It never overwrites earlier artifacts or starts
an inference request. Existing v6 benchmark exporters and readers are unchanged.
"""

import hashlib
import os
import shutil
import tempfile
from pathlib import Path
from typing import Literal, Self

import rfc8785
from pydantic import BaseModel, JsonValue, model_validator

from incident_platform.contracts.envelope import check_envelope
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.source_snapshot import source_snapshot
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.experiments.adaptive_bridge import B4OwnedWorkflowObservation
from incident_platform.experiments.b4_action_inventory import inspect_b4_original_actions
from incident_platform.experiments.b4_config_hash import B4ConfigHashV7
from incident_platform.experiments.b4_native_records import (
    B4NativeConfigV7,
    B4NativeRunV7,
)
from incident_platform.experiments.b4_native_runner import B4NativeAttempt, unresolved_b4_usage
from incident_platform.experiments.b4_route_trace import inspect_b4_route_trace
from incident_platform.experiments.identities import hash_event_sequence
from incident_platform.experiments.records import Sha256Hex
from incident_platform.output.full_model import FullRecord
from incident_platform.persistence.adaptive_records import AdaptiveHistory
from incident_platform.persistence.role_execution_records import exact_bytes
from incident_platform.persistence.terminal_records import TerminalCommandOutcome
from incident_platform.scenario.model import ScenarioDefinition


class B4ArchiveEntryV7(FullRecord):
    path: str
    sha256: Sha256Hex
    size: int

    @model_validator(mode="after")
    def _path(self) -> Self:
        path = Path(self.path)
        if (
            path.is_absolute()
            or not self.path
            or any(part in {"", ".", ".."} for part in self.path.split("/"))
            or "\\" in self.path
            or self.size < 0
        ):
            raise ValueError("B4 archive entry must be a safe relative path")
        return self


class B4ArchiveManifestV7(FullRecord):
    schema_id: Literal["export_manifest"]
    schema_version: Literal["7.0.0"]
    configuration: Literal["B4"]
    config_id: StableId
    config_hash: B4ConfigHashV7
    planned_run_ids: tuple[StableId, ...]
    retained_run_ids: tuple[StableId, ...]
    missing_or_unexecuted: tuple[StableId, ...]
    files: tuple[B4ArchiveEntryV7, ...]

    @model_validator(mode="after")
    def _complete_index(self) -> Self:
        planned = self.planned_run_ids
        retained = self.retained_run_ids
        if not planned or len(set(planned)) != len(planned):
            raise ValueError("native B4 archive requires distinct planned attempts")
        if len(set(retained)) != len(retained) or not set(retained).issubset(planned):
            raise ValueError("retained B4 attempt differs from planned run IDs")
        if self.missing_or_unexecuted != tuple(n for n in planned if n not in retained):
            raise ValueError("B4 manifest must account for every unexecuted attempt")
        names = [entry.path for entry in self.files]
        if (
            len({name.casefold() for name in names}) != len(names)
            or "manifest.json" in names
        ):
            raise ValueError("duplicate or reserved B4 archive file path")
        return self


def _reconcile_b4_event_count(
    *, child_events: int, verifier_events: int, original_inventory_events: int | None,
) -> int:
    """Include genuine verifier capture once before auditing original owner totals."""
    total = child_events + verifier_events
    if original_inventory_events is not None and original_inventory_events != total:
        raise ValueError("B4 archive original trace capture count differs")
    return total


def _canonical(value: JsonValue) -> bytes:
    return rfc8785.dumps(value)


def _as_doc(value: BaseModel) -> bytes:
    return _canonical(value.model_dump(mode="json"))


def _read_event_sequence(path: Path, error_message: str) -> list[object]:
    """Validate archive content while preserving its existing ValueError boundary."""
    value = strict_json_loads(path.read_bytes())
    if isinstance(value, list):
        return value
    raise ValueError(error_message)


def _require_assessed_completion_decision(
    history: AdaptiveHistory, outcome: TerminalCommandOutcome
) -> None:
    """Bind the committed terminal decision to the original adaptive acceptance.

    The command/request hash and terminal State binding are necessary, but not
    sufficient: a modified outcome can carry a different decision with a
    matching recomputed State hash. The parent acceptance is the source of
    truth for the exact final decision, not the archive's reported terminal.
    """
    if outcome.disposition != "committed":
        return
    completion = history.completion
    if (
        outcome.state is None
        or completion is None
        or completion.completed.decision is None
        or outcome.state.terminal != completion.completed.decision
    ):
        raise ValueError(
            "B4 assessed terminal decision differs from original parent completion"
        )


def _original_terminal_documents(
    observed: B4OwnedWorkflowObservation,
) -> dict[str, bytes]:
    """Retain exactly the original committed/nonterminal terminal owner response."""
    result = observed.result
    if result.assessed is not None and result.policy is not None:
        raise ValueError("B4 archive cannot retain two terminal owner lanes")
    if observed.audit.workflow_disposition != result.disposition:
        raise ValueError("B4 archived audit differs from the original owner disposition")
    if result.assessed is not None:
        _require_assessed_completion_decision(
            result.snapshot.history, result.assessed
        )
        return {"assessed-outcome.json": _as_doc(result.assessed)}
    if result.policy is not None:
        return {"policy-outcome.json": _as_doc(result.policy)}
    if result.disposition in ("assessed_terminal", "policy_terminal"):
        raise ValueError("B4 terminal outcome requires its original owner result")
    return {}


def _archive_payloads(
    config: B4NativeConfigV7,
    attempts: tuple[B4NativeAttempt, ...],
) -> dict[str, bytes]:
    payloads = {"config.json": _as_doc(config)}
    for attempt in attempts:
        record = B4NativeRunV7.model_validate(attempt.record)
        if record.config_id != config.config_id or record.config_hash != config.config_hash:
            raise ValueError("native B4 archive cannot combine distinct frozen configs")
        prefix = f"runs/{record.run_id}"
        payloads[f"{prefix}/run.json"] = _as_doc(record)
        snapshot = attempt.snapshot
        if snapshot is None:
            if record.workflow_disposition not in ("ingestion_failed", "ingestion_unresolved") or attempt.observed is not None:
                raise ValueError("B4 missing workflow requires an original ingestion failure")
        else:
            if record.workflow_disposition in ("ingestion_failed", "ingestion_unresolved"):
                raise ValueError("pre-dispatch outcome cannot possess an owned workflow")
            if snapshot.execution.execution_id != record.workflow_id:
                raise ValueError("native B4 run differs from its original workflow ID")
            history = snapshot.history
            if (
                history.execution.trace_id != record.trace_id
                or history.last_hash != record.original_journal_hash
                or history.execution.initial_basis != record.original_basis
            ):
                raise ValueError("native B4 run differs from its original replay journal")
            payloads[f"{prefix}/workflow.json"] = exact_bytes(snapshot.execution)
            payloads[f"{prefix}/adaptive.json"] = exact_bytes(history.execution)
            payloads[f"{prefix}/adaptive-events.json"] = _canonical([
                event.model_dump(mode="json") for event in history.events
            ])
        if attempt.parent_trace is not None:
            original = attempt.parent_trace
            if (
                original.run_id != record.run_id
                or original.incident_id != record.incident_id
                or original.trace_id != record.trace_id
                or original.config.config_id != config.config_id
                or original.config.config_hash != config.config_hash
            ):
                raise ValueError("B4 original parent trace differs from frozen owner")
            payloads[f"{prefix}/parent-trace.json"] = _as_doc(original)
        if attempt.ingestion_trace is not None:
            trace = attempt.ingestion_trace
            if (
                trace.run_id != record.run_id
                or trace.incident_id != record.incident_id
                or trace.config.config_id != config.config_id
                or trace.config.config_hash != config.config_hash
            ):
                raise ValueError("B4 ingestion trace differs from frozen config/run")
            payloads[f"{prefix}/ingestion-trace.json"] = _as_doc(trace)
        if attempt.planned_scenario is not None:
            if (
                attempt.planned_scenario.scenario_id != config.reference_b3.scenario.scenario_id
                or attempt.planned_scenario.scenario_version != config.reference_b3.scenario.scenario_version
                or attempt.planned_scenario.scenario_instance_id != config.reference_b3.scenario.scenario_instance_id
                or attempt.planned_scenario.evidence_variant != config.reference_b3.scenario.evidence_variant
                or hash_event_sequence(attempt.planned_scenario)
                != config.reference_b3.scenario.event_sequence_identity
            ):
                raise ValueError("B4 actual source differs from frozen scenario")
            payloads[f"{prefix}/scenario.json"] = _canonical(
                attempt.planned_scenario.model_dump(mode="json", exclude_unset=True)
            )
        observed = attempt.observed
        if observed is None:
            if record.workflow_disposition not in (
                "unresolved", "ingestion_failed", "ingestion_unresolved",
            ):
                raise ValueError(
                    "observed B4 run requires its original owner outcome for archival"
                )
            continue
        if observed.result.snapshot != attempt.snapshot:
            raise ValueError("native B4 archive would mix original owner snapshots")
        for name, raw in _original_terminal_documents(observed).items():
            payloads[f"{prefix}/{name}"] = raw
        if (
            observed.audit.workflow_disposition != record.workflow_disposition
            or observed.audit.terminal.state != record.terminal_state
        ):
            raise ValueError("B4 original terminal observation differs from run record")
        child_ids: set[str] = set()
        for child in observed.child_histories:
            child_id = child.execution.execution_id
            if child_id in child_ids:
                raise ValueError("duplicate original B4 child history")
            child_ids.add(child_id)
            child_prefix = f"{prefix}/children/{child_id}"
            payloads[f"{child_prefix}/execution.json"] = exact_bytes(child.execution)
            payloads[f"{child_prefix}/events.json"] = _canonical([
                event.model_dump(mode="json") for event in child.events
            ])
    return payloads


def write_b4_native_archive(
    directory: Path,
    config: B4NativeConfigV7,
    *,
    planned_run_ids: tuple[str, ...],
    attempts: tuple[B4NativeAttempt, ...],
) -> B4ArchiveManifestV7:
    """Atomically publish a distinct B4 export; never overwrite committed files."""
    checked = B4NativeConfigV7.model_validate(config)
    recorded = tuple(a.record.run_id for a in attempts)
    if len(set(recorded)) != len(recorded):
        raise ValueError("duplicate native B4 run in export")
    files = _archive_payloads(checked, attempts)
    entries = tuple(
        B4ArchiveEntryV7(
            path=path,
            sha256=hashlib.sha256(content).hexdigest(),
            size=len(content),
        )
        for path, content in sorted(files.items())
    )
    manifest = B4ArchiveManifestV7(
        schema_id="export_manifest",
        schema_version="7.0.0",
        configuration="B4",
        config_id=checked.config_id,
        config_hash=checked.config_hash,
        planned_run_ids=planned_run_ids,
        retained_run_ids=recorded,
        missing_or_unexecuted=tuple(
            n for n in planned_run_ids if n not in recorded
        ),
        files=entries,
    )
    files["manifest.json"] = _as_doc(manifest)

    if directory.exists():
        raise FileExistsError("native B4 archive must never overwrite a target")
    directory.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".b4-native-", dir=directory.parent))
    try:
        for relative, content in files.items():
            target = stage / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
        if directory.exists():
            raise FileExistsError("another native B4 archive already exists")
        stage.rename(directory)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return manifest


def verify_b4_native_archive(directory: Path) -> B4ArchiveManifestV7:
    """Require the exact indexed original files and reject hidden/changed files."""
    manifest_path = directory / "manifest.json"
    if directory.is_symlink() or manifest_path.is_symlink():
        raise ValueError("B4 archive root and manifest must not be symlinks")
    raw = strict_json_loads(manifest_path.read_bytes())
    if not isinstance(raw, dict):
        raise TypeError("B4 manifest must contain a JSON object")
    check_envelope(raw, "export_manifest", frozenset({"7.0.0"}))
    manifest = B4ArchiveManifestV7.model_validate(source_snapshot(raw))
    indexed = {entry.path for entry in manifest.files}
    expected = indexed | {"manifest.json"}
    semantic_paths = {"config.json"}
    actual = {
        file.relative_to(directory).as_posix()
        for file in directory.rglob("*")
        if file.is_file() or file.is_symlink()
    }
    if expected != actual:
        raise ValueError("B4 archive file inventory differs from manifest")
    for entry in manifest.files:
        file = directory / entry.path
        if file.is_symlink():
            raise ValueError("B4 archive cannot follow a symlink")
        data = file.read_bytes()
        if len(data) != entry.size or hashlib.sha256(data).hexdigest() != entry.sha256:
            raise ValueError("B4 archive original artifact digest differs")
    config_data = (directory / "config.json").read_bytes()
    from incident_platform.experiments.b4_native_records import (
        parse_b4_native_config_json,
        parse_b4_native_run_json,
    )
    config = parse_b4_native_config_json(config_data)
    if config.config_id != manifest.config_id or config.config_hash != manifest.config_hash:
        raise ValueError("B4 manifest config differs from frozen original")
    from incident_platform.inference.model import Measurement
    from incident_platform.persistence.adaptive_child_records import (
        SingleRoleEvent,
        SingleRoleExecution,
    )
    from incident_platform.persistence.adaptive_measurement import (
        inspect_adaptive_child_usage,
        inspect_adaptive_observed_usage,
        inspect_adaptive_routing,
        inspect_adaptive_workflow_result,
    )
    from incident_platform.persistence.adaptive_records import (
        AdaptiveEvent,
        AdaptiveExecution,
        RouteAdmitted,
        replay_adaptive,
    )
    from incident_platform.persistence.adaptive_workflow import (
        OwnedAdaptiveWorkflowExecution,
        OwnedAdaptiveWorkflowResult,
        OwnedAdaptiveWorkflowSnapshot,
    )
    from incident_platform.persistence.policy_handoff_records import PolicyHandoffOutcome
    from incident_platform.persistence.role_tool_history import (
        ToolEpisodeHistory,
        replay_single_role,
    )
    from incident_platform.persistence.role_tool_records import (
        SourceToolObserved,
        SourceToolReserved,
        ToolCallObserved,
    )
    from incident_platform.tracing.model import TraceRecordV7

    for run_id in manifest.retained_run_ids:
        scope = f"runs/{run_id}"
        semantic_paths.add(f"{scope}/run.json")
        prefix = directory / "runs" / run_id
        run = parse_b4_native_run_json((prefix / "run.json").read_bytes())
        source_path = prefix / "scenario.json"
        if source_path.exists():
            semantic_paths.add(f"{scope}/scenario.json")
            scenario = ScenarioDefinition.model_validate(
                strict_json_loads(source_path.read_bytes())
            )
            selected_scenario = config.reference_b3.scenario
            if (
                scenario.scenario_id != selected_scenario.scenario_id
                or scenario.scenario_version != selected_scenario.scenario_version
                or scenario.scenario_instance_id != selected_scenario.scenario_instance_id
                or scenario.evidence_variant != selected_scenario.evidence_variant
                or hash_event_sequence(scenario) != selected_scenario.event_sequence_identity
            ):
                raise ValueError("B4 archived scenario differs from frozen source")
        if (
            run.run_id != run_id
            or run.config_id != manifest.config_id
            or run.config_hash != manifest.config_hash
        ):
            raise ValueError("B4 archive run identity differs from manifest")
        disposition = run.workflow_disposition
        if disposition == "ingestion_failed" or disposition == "ingestion_unresolved":
            semantic_paths.add(f"{scope}/ingestion-trace.json")
            if any((prefix / name).exists() for name in (
                "workflow.json", "adaptive.json", "adaptive-events.json",
                "parent-trace.json", "children", "assessed-outcome.json",
                "policy-outcome.json",
            )):
                raise ValueError("unsettled B4 ingestion acquired synthetic owner artifacts")
            failed_ingestion = TraceRecordV7.model_validate(
                strict_json_loads((prefix / "ingestion-trace.json").read_bytes())
            )
            if (
                failed_ingestion.run_id != run_id
                or failed_ingestion.incident_id != run.incident_id
                or failed_ingestion.trace_id == run.trace_id
                or failed_ingestion.config.config_id != config.config_id
                or failed_ingestion.config.config_hash != config.config_hash
            ):
                raise ValueError("B4 unsettled ingestion trace differs from its original run")
            continue
        semantic_paths.update({
            f"{scope}/workflow.json",
            f"{scope}/adaptive.json",
            f"{scope}/adaptive-events.json",
        })
        workflow = OwnedAdaptiveWorkflowExecution.model_validate(
            strict_json_loads((prefix / "workflow.json").read_bytes())
        )
        original = AdaptiveExecution.model_validate(
            strict_json_loads((prefix / "adaptive.json").read_bytes())
        )
        raw_events = _read_event_sequence(
            prefix / "adaptive-events.json",
            "B4 original journal must contain an event sequence",
        )
        events = tuple(AdaptiveEvent.model_validate(value) for value in raw_events)
        replayed = replay_adaptive(original, events)
        if (
            run.run_id != run_id
            or run.config_id != manifest.config_id
            or run.config_hash != manifest.config_hash
            or workflow.execution_id != run.workflow_id
            or workflow.adaptive_execution_id != original.execution_id
            or workflow.profile.adaptive != original.profile
            or workflow.profile != config.workflow_profile
            or workflow.initial_basis != original.initial_basis
            or workflow.initial_basis != run.original_basis
            or workflow.trace_id != run.trace_id
            or replayed.last_hash != run.original_journal_hash
            or replayed.basis != run.final_active_basis
        ):
            raise ValueError("B4 archived run differs from original owner replay")
        selected_routes = {
            event.observation.child_execution_id: event.observation
            for event in events
            if isinstance(event.observation, RouteAdmitted)
            and event.observation.child_execution_id is not None
        }
        parent_path = prefix / "parent-trace.json"
        parent_trace = None
        if parent_path.exists():
            semantic_paths.add(f"{scope}/parent-trace.json")
            parent_trace = TraceRecordV7.model_validate(
                strict_json_loads(parent_path.read_bytes())
            )
            if (
                parent_trace.run_id != run_id
                or parent_trace.incident_id != run.incident_id
                or parent_trace.trace_id != run.trace_id
                or parent_trace.config.config_id != config.config_id
                or parent_trace.config.config_hash != config.config_hash
            ):
                raise ValueError("B4 parent trace differs from original owner")
            coverage = inspect_b4_route_trace(replayed, parent_trace)
            if coverage.status == "partial":
                raise ValueError("B4 archive has incomplete original routing trace coverage")
        ingestion_path = prefix / "ingestion-trace.json"
        if ingestion_path.exists():
            semantic_paths.add(f"{scope}/ingestion-trace.json")
            trace = TraceRecordV7.model_validate(
                strict_json_loads(ingestion_path.read_bytes())
            )
            if (
                trace.run_id != run_id
                or trace.incident_id != run.incident_id
                or trace.config.config_id != config.config_id
                or trace.config.config_hash != config.config_hash
                or trace.trace_id == run.trace_id
            ):
                raise ValueError("B4 ingestion trace differs from original execution")
        child_root = prefix / "children"
        replayed_children: list[ToolEpisodeHistory] = []
        source_reservations = source_observations = captured_events = 0
        if child_root.exists():
            for child_path in child_root.iterdir():
                if not child_path.is_dir() or child_path.is_symlink():
                    raise ValueError("B4 archived child must be an original directory")
                semantic_paths.update({
                    f"{scope}/children/{child_path.name}/execution.json",
                    f"{scope}/children/{child_path.name}/events.json",
                })
                child = SingleRoleExecution.model_validate(
                    strict_json_loads((child_path / "execution.json").read_bytes())
                )
                original_child_events = _read_event_sequence(
                    child_path / "events.json",
                    "B4 child history must contain an event sequence",
                )
                child_events = tuple(
                    SingleRoleEvent.model_validate(item)
                    for item in original_child_events
                )
                replayed_children.append(replay_single_role(child, child_events))
                for original_event in child_events:
                    value = original_event.observation
                    if isinstance(value, SourceToolReserved):
                        source_reservations += 1
                    if isinstance(value, SourceToolObserved):
                        source_observations += 1
                    if isinstance(value, ToolCallObserved | SourceToolObserved):
                        captured_events += len(value.events)
                route = selected_routes.get(child.execution_id)
                if (
                    child.execution_id != child_path.name
                    or route is None
                    or child.initial_basis != route.after
                    or child.profile_hash != route.child_profile_hash
                    or child.profile.parent_execution_id != original.execution_id
                    or child.profile.parent_decision_id != route.decision_id
                    or child.initial_basis.run_id != run.run_id
                    or child.initial_basis.incident_id != run.incident_id
                ):
                    raise ValueError("B4 archived child differs from original route")

        assessed_path = prefix / "assessed-outcome.json"
        policy_path = prefix / "policy-outcome.json"
        if assessed_path.exists():
            semantic_paths.add(f"{scope}/assessed-outcome.json")
        if policy_path.exists():
            semantic_paths.add(f"{scope}/policy-outcome.json")
        if assessed_path.exists() and policy_path.exists():
            raise ValueError("B4 original terminal lanes cannot both be present")
        if disposition == "unresolved":
            if assessed_path.exists() or policy_path.exists():
                raise ValueError("unresolved B4 run cannot assert a terminal owner outcome")
        else:
            assessed = (
                TerminalCommandOutcome.model_validate(
                    strict_json_loads(assessed_path.read_bytes())
                )
                if assessed_path.exists() else None
            )
            policy = (
                PolicyHandoffOutcome.model_validate(
                    strict_json_loads(policy_path.read_bytes())
                )
                if policy_path.exists() else None
            )
            if assessed is not None:
                _require_assessed_completion_decision(replayed, assessed)
            owner_result = OwnedAdaptiveWorkflowResult(
                snapshot=OwnedAdaptiveWorkflowSnapshot(workflow, replayed),
                disposition=disposition,
                assessed=assessed,
                policy=policy,
            )
            owner_audit = inspect_adaptive_workflow_result(
                owner_result, tuple(replayed_children)
            )
            if (
                owner_audit.workflow_disposition != disposition
                or owner_audit.terminal.state != run.terminal_state
            ):
                raise ValueError(
                    "B4 terminal owner outcome differs from original run or journal"
                )
        audit = inspect_adaptive_routing(replayed, tuple(replayed_children))
        original_inventory_events = None
        if disposition != "unresolved":
            # Replay the original captured actions, not synthesized journal events.
            inventory = inspect_b4_original_actions(
                replayed, tuple(replayed_children), owner_audit, parent_trace,
            )
            original_inventory_events = inventory.captured_event_count
        captured_events = _reconcile_b4_event_count(
            child_events=captured_events,
            verifier_events=(
                len(replayed.verification_result.events)
                if replayed.verification_result is not None else 0
            ),
            original_inventory_events=original_inventory_events,
        )
        child_usage = inspect_adaptive_child_usage(audit)
        totals = inspect_adaptive_observed_usage(replayed, child_usage)
        child_requests = tuple(episode.agent_calls for episode in audit.episodes)
        agent_calls = (
            Measurement.unavailable("one-or-more-original-children-unavailable")
            if any(value is None for value in child_requests)
            else Measurement.reported(
                sum(value for value in child_requests if value is not None)
                + int(replayed.verification_request is not None)
            )
        )
        tool_calls = (
            Measurement.unavailable("one-or-more-original-tool-results-unavailable")
            if len(replayed_children) != len(selected_routes)
            or source_reservations != source_observations
            else Measurement.reported(source_observations)
        )
        expected_usage = run.usage.model_copy(update={
            "agent_calls": agent_calls,
            "llm_calls": totals.provider_calls,
            "tool_calls": tool_calls,
            "retrieval_calls": totals.handler_calls,
            "input_tokens": totals.input_tokens,
            "output_tokens": totals.output_tokens,
            "provider_latency_ms": totals.provider_latency_ms,
            "provider_cost": totals.provider_cost,
        })
        if (
            (run.usage != unresolved_b4_usage() if disposition == "unresolved" else run.usage != expected_usage)
            or run.routing_retrieval_admissions != audit.retrieval_admissions
            or run.routing_replan_admissions != audit.replan_admissions
            or run.action_event_count is not None
            and run.action_event_count != captured_events
        ):
            raise ValueError("B4 archived measurements differ from original owner events")
    if indexed != semantic_paths:
        raise ValueError("B4 indexed artifacts include missing or unowned paths")
    return manifest
