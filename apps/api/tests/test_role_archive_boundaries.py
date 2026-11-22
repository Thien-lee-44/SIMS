"""Independent source capture and publication failure boundaries for B3."""

import asyncio
from pathlib import Path

import pytest
from full_output_fixtures import fixture
from sop_engine_fixtures import synthetic_requirement_ref
from test_digital_twin_context import _environment

from incident_platform.experiments.archive_publication import publish_inspected_files
from incident_platform.experiments.export import ExportIntegrityError
from incident_platform.experiments.role_sources import (
    CapturedContexts,
    CapturedReader,
    SourceCapture,
)
from incident_platform.sop.model import RequirementRef
from incident_platform.state.binding import bind_incident_state


def test_context_capture_requires_real_retained_snapshot_and_permission() -> None:
    env = _environment()
    context = env.service.retrieve(env.query)
    reference = env.sources.retain(context)
    capture = SourceCapture([])
    proxy = CapturedContexts(env.service, env.sources, capture)
    assert proxy.verify_retained(reference) == context
    assert [r.operation for r in capture.reads] == ["context", "snapshot"]
    with pytest.raises(ValueError, match="does not grant retrieval"):
        proxy.retrieve(env.query)
    with pytest.raises(ValueError, match="snapshot owner"):
        CapturedContexts(env.service, None, capture).verify_retained(reference)


def test_canonical_history_capture_does_not_promote_current_candidates() -> None:
    value = fixture()
    capture = SourceCapture([])
    reader = CapturedReader(value.sources, value.context.run_id, (), capture)
    state = bind_incident_state(value.state)
    history = reader.history_for(state)
    requirement = RequirementRef.model_validate(synthetic_requirement_ref("req-boolean"))
    assert history.for_requirement(requirement) == value.sources.history.for_requirement(requirement)
    assert history.for_missing_id("missing-req-boolean") == value.sources.history.for_missing_id("missing-req-boolean")
    reference = value.context.sop_evaluations[0]
    assert history.evaluation_json(reference) == value.sources.history.evaluation_json(reference)
    assert [r.operation for r in capture.reads] == ["history_requirement", "history_missing", "history_evaluation"]
    with pytest.raises(ValueError, match="another run"):
        reader.history_for(state.model_copy(update={"run_id": "another-run"}))
    assert reader.evidence_json(value.context.evidence_sources[0]) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["exception", "cancelled"])
async def test_failed_independent_inspection_retains_only_unaccepted_bytes(tmp_path: Path, failure: str) -> None:
    data = {"observation.json": b'{"observation":"synthetic failure test"}'}

    async def inspect(directory: Path) -> None:
        assert (directory / "observation.json").read_bytes() == data["observation.json"]
        if failure == "cancelled":
            raise asyncio.CancelledError()
        raise RuntimeError("synthetic independent dependency failure")

    with pytest.raises((RuntimeError, asyncio.CancelledError)):
        await publish_inspected_files(tmp_path / "bundle", data, inspect)
    assert not (tmp_path / "bundle").exists()
    assert (tmp_path / "bundle.unaccepted" / "observation.json").read_bytes() == data["observation.json"]


@pytest.mark.asyncio
async def test_publication_rechecks_bytes_after_awaited_callback(tmp_path: Path) -> None:
    data = {"observation.json": b'{"observation":"original synthetic bytes"}'}

    async def inspect(directory: Path) -> None:
        await asyncio.sleep(0)
        (directory / "observation.json").write_bytes(b"changed synthetic bytes")

    with pytest.raises(ExportIntegrityError, match="bytes changed"):
        await publish_inspected_files(tmp_path / "bundle", data, inspect)
    assert not (tmp_path / "bundle").exists()
    assert (tmp_path / "bundle.unaccepted" / "observation.json").read_bytes() == data["observation.json"]


@pytest.mark.parametrize("document", [
    {"operation": "sop", "selector": 1, "documents": None},
    {"operation": "sop", "selector": "source", "documents": [b"not-json-text-input"]},
    {"operation": "unregistered", "selector": "source", "documents": None},
    {"operation": "sop", "selector": "source", "documents": None, "authority": True},
])
def test_source_observations_reject_coercion_and_unregistered_fields(document: object) -> None:
    from pydantic import ValidationError

    from incident_platform.experiments.role_records import SourceRead

    with pytest.raises(ValidationError):
        SourceRead.model_validate(document)


@pytest.mark.parametrize("raw", [b"[]", b'{"schema_id":"role_execution","schema_version":"1.1.0"}',
    b'{"schema_id":"role_execution","schema_version":"1.0.0","schema_version":"1.0.0"}'])
def test_new_role_reader_is_exact_and_rejects_duplicate_fields(raw: bytes) -> None:
    from incident_platform.contracts.envelope import EnvelopeError
    from incident_platform.contracts.strict_json import InvalidJsonError
    from incident_platform.experiments.role_records import RoleExecutionRecord, load_role_record

    with pytest.raises((TypeError, EnvelopeError, InvalidJsonError)):
        load_role_record(raw, RoleExecutionRecord, "role_execution", "1.0.0")


def test_source_capture_requires_lossless_source_bytes() -> None:
    capture = SourceCapture([])
    with pytest.raises(TypeError):
        capture.retain("sop", "selection", ("not-bytes",))
    with pytest.raises(UnicodeDecodeError):
        capture.retain("sop", "selection", (b"\xff",))
    capture.retain("sop", "selection", None)
    assert capture.reads[-1].documents is None


@pytest.mark.asyncio
async def test_registered_sop_tool_keeps_independent_source_bytes() -> None:
    from test_fixed_workflow import workflow

    from incident_platform.experiments.role_sources import capture_registry
    from incident_platform.inference.model import RunContext, ToolDeclaration
    from incident_platform.tools.executor import ToolRegistry

    value = fixture()
    flow, _, _, _ = workflow(value)
    capture = SourceCapture([])
    reader = CapturedReader(value.sources, value.context.run_id, (), capture)
    with pytest.raises(ValueError, match="unavailable"):
        capture_registry(ToolRegistry([]), reader, None, capture)
    registry = capture_registry(flow.tools.registry, reader, None, capture)
    selected = registry.resolve(ToolDeclaration(name="sop.read", version="1.0.0"))
    assert selected is not None
    evaluation = next(iter(value.sources.history.evaluations.values()))
    from incident_platform.sop.evaluation import load_sop_evaluation_json
    reference = load_sop_evaluation_json(evaluation).input.sop_sources[0]
    context = RunContext(run_id=value.context.run_id, incident_id=value.context.incident_id,
                         trace_id="tool-read", state_version=0, role="sop_context_retrieval")
    result = await selected.handler(context, reference)
    assert result.sop_id == reference.sop_id
    assert capture.reads[-1].documents == (value.sources.sop_json(reference).decode(),)
    value.sources.sops.clear()
    with pytest.raises((ValueError, TypeError)):
        await selected.handler(context, reference)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["missing_manifest", "inventory", "digest", "config_refs", "config_value", "scenario_bytes", "missing_cells", "unregistered_file", "missing_run", "case_collision"])
async def test_unexecuted_archive_metadata_is_not_authority(tmp_path: Path, case: str) -> None:
    import hashlib
    import json

    from test_role_benchmark_adapter import profile

    from incident_platform.experiments.export import MANIFEST_PATH
    from incident_platform.experiments.role_archive import verify_role_export, write_role_export

    plan, environment, adapter = profile()
    directory = tmp_path / "unexecuted"
    await write_role_export(directory, plan=plan, attempts=(), environment=environment, export_id="unexecuted",
                            created_at=environment.clock().isoformat())
    manifest_path = directory / MANIFEST_PATH
    document = json.loads(manifest_path.read_bytes())
    if case == "missing_manifest":
        manifest_path.unlink()
    elif case == "inventory":
        document["artifact_index"] = []
    elif case == "digest":
        document["artifact_index"][0]["sha256"] = "0" * 64
    elif case == "config_refs":
        document["config_refs"] = []
    elif case in {"config_value", "scenario_bytes"}:
        path = document["config_refs"][0] if case == "config_value" else f"sources/{plan.configs[0].config_id}.json"
        raw = (directory / path).read_bytes()
        if case == "config_value":
            config = json.loads(raw)
            config["config_id"] = "different-config"
            raw = json.dumps(config).encode()
        else:
            raw += b"\n"
        (directory / path).write_bytes(raw)
        for entry in document["artifact_index"]:
            if entry["path"] == path:
                entry["sha256"] = hashlib.sha256(raw).hexdigest()
    elif case == "missing_cells":
        document["missing_or_unexecuted"] = []
    elif case == "missing_run":
        document["runs"] = ["runs/unretained.json"]
    else:
        names = ["unregistered.json"] if case == "unregistered_file" else ["extra.json", "EXTRA.json"]
        for name in names:
            (directory / name).write_bytes(b"{}")
            document["artifact_index"].append({"path": name, "sha256": hashlib.sha256(b"{}").hexdigest()})
    if case != "missing_manifest":
        manifest_path.write_text(json.dumps(document))
    with pytest.raises(ExportIntegrityError):
        await verify_role_export(directory, environment=environment)
    assert adapter.dispatches == 0


@pytest.mark.asyncio
async def test_installed_plan_and_checkpoint_namespace_are_required(tmp_path: Path) -> None:
    from test_role_benchmark_adapter import profile

    from incident_platform.experiments.paired_checkpoint import CheckpointConflictError
    from incident_platform.experiments.role_archive import verify_role_export, write_role_export
    from incident_platform.experiments.role_checkpoint import RoleCheckpointStore

    plan, environment, adapter = profile()
    directory = tmp_path / "bundle"
    await write_role_export(directory, plan=plan, attempts=(), environment=environment, export_id="empty",
                            created_at=environment.clock().isoformat())
    other = plan.model_copy(update={"execution_scope": "execution_unverified"})
    with pytest.raises(ExportIntegrityError, match="installed plan"):
        await verify_role_export(directory, environment=environment, expected_plan=other)
    store = RoleCheckpointStore(tmp_path / "authority", environment)
    with pytest.raises(CheckpointConflictError, match="outside"):
        await store.commit(tmp_path / "authority" / "nested", plan=plan, parent=None)
    (tmp_path / "authority" / "partial").write_text("incomplete")
    with pytest.raises(CheckpointConflictError, match="gap"):
        await store.latest(plan)
    assert adapter.dispatches == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["stale_parent", "plan", "row_sequence", "row_parent", "relative_path", "digest"])
async def test_checkpoint_receipts_require_exact_installed_chain(tmp_path: Path, case: str) -> None:
    import json

    from test_role_benchmark_adapter import profile

    from incident_platform.experiments.paired_checkpoint import CheckpointConflictError
    from incident_platform.experiments.role_archive import write_role_export
    from incident_platform.experiments.role_checkpoint import RoleCheckpointStore

    plan, environment, adapter = profile()
    directory = tmp_path / "bundle"
    await write_role_export(directory, plan=plan, attempts=(), environment=environment, export_id="empty",
                            created_at=environment.clock().isoformat())
    store = RoleCheckpointStore(tmp_path / "authority", environment)
    await store.commit(directory, plan=plan, parent=None)
    if case == "stale_parent":
        with pytest.raises(CheckpointConflictError, match="stale"):
            await store.commit(directory, plan=plan, parent=None)
    elif case == "plan":
        with pytest.raises(CheckpointConflictError, match="plan/chain"):
            await store.latest(plan.model_copy(update={"execution_scope": "execution_unverified"}))
    else:
        path = tmp_path / "authority" / "00000000.commit"
        row = json.loads(path.read_bytes())
        key, value = {"row_sequence": ("sequence", 1), "row_parent": ("parent_manifest_sha256", "a" * 64),
            "relative_path": ("directory", "relative-bundle"), "digest": ("manifest_sha256", "a" * 64)}[case]
        row[key] = value
        path.write_text(json.dumps(row))
        with pytest.raises(CheckpointConflictError):
            await store.latest(plan)
    assert adapter.dispatches == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("retention", ["present", "absent", "different"])
async def test_graph_tool_capture_requires_independent_exact_snapshot(retention: str) -> None:
    from test_tool_executor import builtin_environment

    from incident_platform.experiments.role_sources import capture_registry
    from incident_platform.inference.model import RunContext, ToolDeclaration
    from incident_platform.tools.builtins import read_only_registry

    _, _, tool_sources, (policy, query, _) = builtin_environment()
    registry = read_only_registry(sources=tool_sources, graph_policy=policy)
    value, env = fixture(), _environment()
    if retention == "different":
        assert isinstance(env.sources.snapshot, dict)
        env.sources.snapshot = {**env.sources.snapshot, "dt_snapshot_version": "different-version"}
    capture = SourceCapture([])
    wrapped = capture_registry(registry, CapturedReader(value.sources, value.context.run_id, (), capture),
                               None if retention == "absent" else env.sources, capture)
    selected = wrapped.resolve(ToolDeclaration(name="dt.graph.read", version="1.0.0"))
    assert selected is not None
    context = RunContext(run_id=value.context.run_id, incident_id=value.context.incident_id,
                         trace_id="graph-read", state_version=0, role="sop_context_retrieval")
    if retention == "present":
        result = await selected.handler(context, query)
        assert result.resolution_status == "resolved"
        assert capture.reads[-1].operation == "snapshot" and capture.reads[-1].documents
    else:
        with pytest.raises(ValueError, match="snapshot"):
            await selected.handler(context, query)


def test_retained_context_capture_cannot_substitute_its_snapshot_owner() -> None:
    from test_digital_twin_context import SyntheticSources

    env = _environment()
    context = env.service.retrieve(env.query)
    reference = env.sources.retain(context)
    assert isinstance(env.sources.snapshot, dict)
    other = SyntheticSources({**env.sources.snapshot, "dt_snapshot_version": "different-version"})
    with pytest.raises(ValueError, match="snapshot differs"):
        CapturedContexts(env.service, other, SourceCapture([])).verify_retained(reference)


@pytest.mark.parametrize("alternate", [False, True])
def test_context_snapshot_callback_cannot_rebind_captured_context(alternate: bool) -> None:
    from test_digital_twin_context import SyntheticSources

    from incident_platform.digital_twin.context import hash_dt_context
    from incident_platform.digital_twin.loader import parse_dt_snapshot
    from incident_platform.digital_twin.query import snapshot_identity

    env = _environment()
    context = env.service.retrieve(env.query)
    reference = env.sources.retain(context)
    assert isinstance(env.sources.snapshot, dict)
    from copy import deepcopy
    changed = deepcopy(env.sources.snapshot)
    changed["entities"][0]["label"] = "Alternate synthetic graph"
    identity = snapshot_identity(parse_dt_snapshot(changed))

    class MutatingSources(SyntheticSources):
        def load_snapshot(self, selected):
            object.__setattr__(selected.artifact_hash, "value", identity.value)
            return changed if alternate else env.sources.snapshot

    capture = SourceCapture([])
    proxy = CapturedContexts(env.service, MutatingSources(env.sources.snapshot), capture)
    if alternate:
        with pytest.raises(ValueError, match="snapshot differs"):
            proxy.verify_retained(reference)
        assert capture.reads == []
    else:
        returned = proxy.verify_retained(reference)
        assert hash_dt_context(returned) == reference.artifact_hash == hash_dt_context(context)
        assert identity.value not in capture.reads[1].selector
    assert context.query.snapshot.artifact_hash.value != identity.value


@pytest.mark.parametrize("different_context", ["none", "id", "hash"])
def test_context_owner_callback_cannot_rebind_requested_reference(different_context: str) -> None:
    from incident_platform.digital_twin.context import hash_dt_context

    env = _environment()
    context = env.service.retrieve(env.query)
    reference = env.sources.retain(context)
    original_hash = reference.artifact_hash.value

    class Owner:
        def verify_retained(self, selected):
            object.__setattr__(selected.artifact_hash, "value", "a" * 64)
            if different_context == "id":
                return context.model_copy(update={"context_id": "other-context"})
            if different_context == "hash":
                return context.model_copy(update={"retrieved_at": "2099" + context.retrieved_at[4:]})
            return context

    capture = SourceCapture([])
    if different_context != "none":
        with pytest.raises(ValueError, match="requested reference"):
            CapturedContexts(Owner(), env.sources, capture).verify_retained(reference)
        assert capture.reads == []
    else:
        returned = CapturedContexts(Owner(), env.sources, capture).verify_retained(reference.model_dump(mode="json"))
        assert hash_dt_context(returned).value == original_hash
        assert original_hash in capture.reads[0].selector
    assert reference.artifact_hash.value == original_hash


def test_sop_owner_callback_cannot_change_captured_reference() -> None:
    value = fixture()
    from incident_platform.sop.evaluation import load_sop_evaluation_json
    reference = load_sop_evaluation_json(next(iter(value.sources.history.evaluations.values()))).input.sop_sources[0]
    raw = value.sources.sop_json(reference)
    original_hash = reference.artifact_hash.value

    class Owner:
        def sop_json(self, selected):
            object.__setattr__(selected.artifact_hash, "value", "a" * 64)
            return raw

    capture = SourceCapture([])
    assert CapturedReader(Owner(), value.context.run_id, (), capture).sop_json(reference) == raw
    assert reference.artifact_hash.value == original_hash
    assert original_hash in capture.reads[0].selector


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["sop.read", "dt.graph.read"])
async def test_tool_callback_cannot_change_capture_selection(name: str) -> None:
    from dataclasses import replace

    from test_tool_executor import builtin_environment

    from incident_platform.experiments.role_sources import capture_registry
    from incident_platform.inference.model import RunContext, ToolDeclaration
    from incident_platform.sop.evaluation import load_sop_evaluation_json
    from incident_platform.tools.builtins import read_only_registry
    from incident_platform.tools.executor import ToolRegistry

    _, _, sources, (policy, query, _) = builtin_environment()
    original = read_only_registry(sources=sources, graph_policy=policy)
    value, env = fixture(), _environment()
    reference = load_sop_evaluation_json(next(iter(value.sources.history.evaluations.values()))).input.sop_sources[0]
    # Use the common role fixture's SOP owner for the independently checked result.
    from test_fixed_workflow import workflow
    flow, _, _, _ = workflow(value)
    sop = flow.tools.registry.resolve(ToolDeclaration(name="sop.read", version="1.0.0"))
    graph = original.resolve(ToolDeclaration(name="dt.graph.read", version="1.0.0"))
    assert sop is not None and graph is not None
    target = sop if name == "sop.read" else graph

    async def mutate_after_result(context, arguments):
        result = await target.handler(context, arguments)
        digest = arguments.artifact_hash if name == "sop.read" else arguments.snapshot
        object.__setattr__(digest, "value", "a" * 64)
        return result

    registry = ToolRegistry([replace(sop, handler=mutate_after_result) if name == "sop.read" else sop,
                             replace(graph, handler=mutate_after_result) if name == "dt.graph.read" else graph])
    capture = SourceCapture([])
    captured = capture_registry(registry, CapturedReader(value.sources, value.context.run_id, (), capture), env.sources, capture)
    tool = captured.resolve(ToolDeclaration(name=name, version="1.0.0"))
    assert tool is not None
    arguments = reference if name == "sop.read" else query
    before = arguments.model_dump(mode="json")
    context = RunContext(run_id=value.context.run_id, incident_id=value.context.incident_id,
                         trace_id="callback-isolation", state_version=0, role="sop_context_retrieval")
    await tool.handler(context, arguments)
    assert arguments.model_dump(mode="json") == before
    assert "a" * 64 not in capture.reads[-1].selector


def test_current_and_history_callbacks_keep_original_selectors() -> None:
    from incident_platform.experiments.role_sources import CapturedEvaluations

    value = fixture()
    state = bind_incident_state(value.state)
    reference = value.context.sop_evaluations[0]
    requirement = RequirementRef.model_validate(synthetic_requirement_ref("req-boolean"))
    expected_state, expected_reference = state.model_dump(mode="json"), reference.model_dump(mode="json")

    class Owner:
        def history_for(self, selected):
            object.__setattr__(selected, "state_version", 999)
            return self

        def for_requirement(self, selected):
            object.__setattr__(selected, "requirement_id", "changed")
            return ()

        def evaluation_json(self, selected):
            object.__setattr__(selected.artifact_hash, "value", "a" * 64)

        def load(self, selected):
            return self.evaluation_json(selected)

    capture = SourceCapture([])
    history = CapturedReader(Owner(), value.context.run_id, (), capture).history_for(state)
    assert history.for_requirement(requirement) == ()
    assert history.evaluation_json(reference) is None
    assert CapturedEvaluations(Owner(), capture).load(reference) is None
    assert state.model_dump(mode="json") == expected_state
    assert reference.model_dump(mode="json") == expected_reference
    assert requirement.requirement_id == "req-boolean"
    assert all("a" * 64 not in read.selector and "changed" not in read.selector for read in capture.reads)
