"""Shared schemas may describe State; a raw execution must never construct one."""

from check_source_imports import PACKAGE, is_in_package, read_imports, source_files
from test_batch_archive_validation import selected
from test_raw_evidence_workflow import ProcedureSampleReplies, installed

from incident_platform.experiments.runs.tool_run import execute_common_batch
from incident_platform.experiments.storage.run_records import RUN_COMPLETED
from incident_platform.experiments.storage.tool_run_checkpoints import CommonCheckpointStore
from incident_platform.persistence import PostgresStore
from incident_platform.state.model import IncidentState
from incident_platform.state.rebuild import StateRebuilder
from incident_platform.tools.tool_state import DurableToolStateSession


def test_raw_dependencies_stop_at_shared_contracts() -> None:
    roots = {
        "experiments.runs.evidence_attempt",
        "experiments.runs.evidence_batch",
        "experiments.runs.run_from_evidence",
        "experiments.sources.evidence_ingestion",
        "experiments.sources.tools_for_evidence",
    }
    # These shared readers and runners choose an explicit raw or State path.
    shared = {
        "experiments.runs.check_tool_output",
        "experiments.runs.paired_runner",
        "experiments.runs.run_tool_cases",
        "experiments.runs.tool_loop",
        "experiments.storage.check_saved_acceptance",
        "experiments.storage.paired_archive",
        "experiments.storage.paired_records",
        "output.full_acceptance",
        "output.full_validator",
        "output.check_source_read_proofs",
        "output.payload_scope",
    }
    # These output contracts describe State in one branch.
    state_types = {
        "output.reference_output": {"state.model"},
        "output.full_model": {"state.binding", "state.model"},
        "output.output_with_source_findings": {"state.model"},
    }
    state_only = {
        "experiments.runs.run_from_state",
        "experiments.runs.save_state_for_run",
        "tools.source_updates",
        "tools.select_source_reads",
        "tools.state_source_tools",
        "tools.tool_state",
    }
    watched = tuple(f"{PACKAGE}.{name}" for name in ("experiments", "agents", "output", "tools"))
    sources = source_files()
    visited: set[str] = set()

    def visit(module: str) -> None:
        name = module.removeprefix(f"{PACKAGE}.")
        assert name not in state_only, f"Raw execution imports {module}"
        if module not in sources:
            module += ".__init__"
        assert module in sources, f"Missing source for {module}"
        if name in visited:
            return
        visited.add(name)
        imports = read_imports(module, include_type_imports=False)
        for dependency in imports:
            assert not is_in_package(dependency, f"{PACKAGE}.evaluation"), (module, dependency)
            if name in shared:
                continue
            if is_in_package(dependency, f"{PACKAGE}.state"):
                assert dependency.removeprefix(f"{PACKAGE}.") in state_types.get(name, ()), (
                    module, dependency,
                )
            if any(is_in_package(dependency, package) for package in watched):
                visit(dependency)

    for root in sorted(roots):
        visit(f"{PACKAGE}.{root}")
    assert roots | {"output.reference_acceptance", "tools.source_contracts", "tools.source_settings"} <= visited


async def test_raw_sources_acceptance_archive_and_restart_never_construct_or_persist_state(tmp_path, monkeypatch):
    _config, plan = selected()
    adapter = ProcedureSampleReplies()
    env, assessor = installed(adapter)

    def prohibited(*args, **kwargs):
        raise AssertionError("B1 tried to create, change or save incident state.")

    monkeypatch.setattr(IncidentState, "__init__", prohibited)
    monkeypatch.setattr(IncidentState, "model_validate", prohibited)
    monkeypatch.setattr(IncidentState, "model_construct", prohibited)
    monkeypatch.setattr(IncidentState, "model_validate_json", prohibited)
    monkeypatch.setattr(StateRebuilder, "rebuild", prohibited)
    monkeypatch.setattr(DurableToolStateSession, "__init__", prohibited)
    for method in ("__init__", "register_incident", "current_state", "state_at", "commit_delta",
                   "save_source_tool_change"):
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
    assert assessor.calls > 1  # Checking the saved result does not make another model call.
    assert attempt.record.execution_status == RUN_COMPLETED
    assert attempt.record.final_basis.kind == "raw_evidence"
    assert not attempt.state_receipt_ids and not attempt.observation_receipt_ids
    assert attempt.initial_saved_state_id is None and not attempt.execution.tool_updates
    assert all(request.context.state_version is None for request in attempt.execution.requests)
