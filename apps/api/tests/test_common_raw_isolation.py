"""Shared schemas may describe State; a raw execution must never construct one."""

import ast
from pathlib import Path

from test_common_archive_boundaries import selected
from test_common_runner import EngineeringReplies, installed

from incident_platform.experiments.common_checkpoint import CommonCheckpointStore
from incident_platform.experiments.common_execution import execute_common_batch
from incident_platform.experiments.tool_state import DurableToolStateSession
from incident_platform.persistence import PostgresStore
from incident_platform.state.model import IncidentState
from incident_platform.state.reconstruction import StateReconstructionService


def test_raw_module_dependencies_stop_at_declared_shared_contract_seams():
    package = Path(__file__).resolve().parents[1] / "src" / "incident_platform" / "experiments"
    shared = {"paired_records", "paired_archive", "paired_runner", "full_acceptance", "acceptance_revalidation",
              "tool_loop", "payload_scope", "common_tool_acceptance", "common_runner"}
    state_only = {"b2", "b2_durable", "tool_state", "state_tool_application", "owned_tool_sources", "source_tool_update"}
    visited = set()

    def visit(name):
        if name in visited or name in shared:
            return
        assert name not in state_only, f"raw-only module depends on {name}"
        source = package / f"{name}.py"
        if not source.exists():
            return
        visited.add(name)
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            modules = ([node.module] if isinstance(node, ast.ImportFrom) and node.module else
                       [alias.name for alias in node.names] if isinstance(node, ast.Import) else [])
            for module in modules:
                assert not module.startswith("incident_platform.state"), (name, module)
                assert not module.startswith("incident_platform.evaluation"), (name, module)
                if module.startswith("incident_platform.experiments."):
                    visit(module.removeprefix("incident_platform.experiments."))

    for root in ("b1", "raw_ingestion", "raw_tool_application"):
        visit(root)
    assert {"b1", "raw_ingestion", "raw_tool_application", "source_tool_model", "source_tool_profile"} <= visited


async def test_raw_sources_acceptance_archive_and_restart_never_construct_or_persist_state(tmp_path, monkeypatch):
    _config, plan = selected()
    adapter = EngineeringReplies()
    env, assessor = installed(adapter)

    def prohibited(*args, **kwargs):
        raise AssertionError("raw-B1 attempted hidden State construction, transition or persistence")

    monkeypatch.setattr(IncidentState, "__init__", prohibited)
    monkeypatch.setattr(IncidentState, "model_validate", prohibited)
    monkeypatch.setattr(IncidentState, "model_construct", prohibited)
    monkeypatch.setattr(IncidentState, "model_validate_json", prohibited)
    monkeypatch.setattr(StateReconstructionService, "reconstruct", prohibited)
    monkeypatch.setattr(DurableToolStateSession, "__init__", prohibited)
    for method in ("__init__", "register_incident", "current_state", "state_at", "commit_delta",
                   "commit_owned_source_tool_delta"):
        monkeypatch.setattr(PostgresStore, method, prohibited)
    # Patch transition aliases too: an imported function must not bypass the guard.
    import sys
    for module_name, module in tuple(sys.modules.items()):
        if module_name.startswith("incident_platform.") and hasattr(module, "apply_state_delta"):
            monkeypatch.setattr(module, "apply_state_delta", prohibited)
    checkpoints = CommonCheckpointStore(tmp_path / "authority", env)
    first = await execute_common_batch(plan, env, checkpoint_store=checkpoints, bundle_directory=tmp_path / "bundles")
    second = await execute_common_batch(plan, env, checkpoint_store=checkpoints, bundle_directory=tmp_path / "bundles")
    attempt, = second.verified.attempts
    assert first.manifest_sha256 == second.manifest_sha256 and len(adapter.received) == 2
    assert assessor.calls > 1  # Real offline verification, never provider redispatch.
    assert attempt.record.execution_status == "completed"
    assert attempt.record.final_basis.kind == "raw_evidence"
    assert not attempt.state_receipt_ids and not attempt.observation_receipt_ids
    assert attempt.initial_snapshot_id is None and not attempt.execution.tool_updates
    assert all(request.context.state_version is None for request in attempt.execution.requests)
