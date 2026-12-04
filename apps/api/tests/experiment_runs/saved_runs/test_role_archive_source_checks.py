"""Check B3 source reads and failures when saving the result."""

import asyncio
from pathlib import Path

import pytest
from output_test_data import make_test_output
from sop_evaluation_test_setup import synthetic_requirement_ref
from test_digital_twin_context import _environment

from incident_platform.agents.role_ids import ROLE_SOP_CONTEXT_RETRIEVAL
from incident_platform.experiments.sources.role_sources import (
    ContextReaderWithLog,
    SourceReaderWithLog,
    SourceReadRecorder,
)
from incident_platform.experiments.storage.batch_export import ExportIntegrityError
from incident_platform.experiments.storage.publish_files import publish_inspected_files
from incident_platform.sop.definition_model import RequirementRef
from incident_platform.state.binding import bind_incident_state


def test_context_archive_needs_the_saved_graph_and_its_permission() -> None:
    env = _environment()
    context = env.service.retrieve(env.query)
    reference = env.sources.save_context(context)
    source_log = SourceReadRecorder([])
    proxy = ContextReaderWithLog(env.service, env.sources, source_log)
    assert proxy.check_saved_context(reference) == context
    assert [r.operation for r in source_log.reads] == ["context", "building_map"]
    with pytest.raises(ValueError, match="use a saved context"):
        proxy.retrieve(env.query)
    with pytest.raises(ValueError, match="original Digital Twin map source"):
        ContextReaderWithLog(env.service, None, source_log).check_saved_context(reference)


def test_reading_sop_history_leaves_current_candidates_out_of_it() -> None:
    value = make_test_output()
    source_log = SourceReadRecorder([])
    reader = SourceReaderWithLog(value.sources, value.context.run_id, (), source_log)
    state = bind_incident_state(value.state)
    history = reader.history_for(state)
    requirement = RequirementRef.model_validate(synthetic_requirement_ref("req-boolean"))
    assert history.for_requirement(requirement) == value.sources.history.for_requirement(requirement)
    assert history.for_missing_id("missing-req-boolean") == value.sources.history.for_missing_id("missing-req-boolean")
    reference = value.context.sop_evaluations[0]
    assert history.evaluation_json(reference) == value.sources.history.evaluation_json(reference)
    assert [r.operation for r in source_log.reads] == ["history_requirement", "history_missing", "history_evaluation"]
    with pytest.raises(ValueError, match="another run"):
        reader.history_for(state.model_copy(update={"run_id": "another-run"}))
    assert reader.evidence_json(value.context.evidence_sources[0]) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["exception", "cancelled"])
async def test_failed_independent_inspection_keeps_only_unaccepted_bytes(tmp_path: Path, failure: str) -> None:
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


@pytest.mark.parametrize("other_writer", [False, True])
async def test_publication_reuses_checked_file_and_keeps_another_writer(
    tmp_path: Path, other_writer: bool,
) -> None:
    data = {"observation.json": b"checked observation"}
    bundle = tmp_path / "bundle"

    async def inspect(directory: Path) -> int:
        inode = (directory / "observation.json").stat().st_ino
        if other_writer:
            bundle.mkdir()
            (bundle / "observation.json").write_bytes(b"another observation")
        return inode

    if other_writer:
        with pytest.raises(FileExistsError):
            await publish_inspected_files(bundle, data, inspect)
        assert (bundle / "observation.json").read_bytes() == b"another observation"
    else:
        checked_inode = await publish_inspected_files(bundle, data, inspect)
        assert (bundle / "observation.json").stat().st_ino == checked_inode
        assert (bundle / "observation.json").read_bytes() == data["observation.json"]
    assert list(tmp_path.iterdir()) == [bundle]


@pytest.mark.parametrize("document", [
    {"operation": "sop", "selector": 1, "documents": None},
    {"operation": "sop", "selector": "source", "documents": [b"not-json-text-input"]},
    {"operation": "unregistered", "selector": "source", "documents": None},
    {"operation": "sop", "selector": "source", "documents": None, "authority": True},
])
def test_source_observations_reject_coercion_and_unregistered_fields(document: object) -> None:
    from pydantic import ValidationError

    from incident_platform.experiments.storage.role_records import SourceRead

    with pytest.raises(ValidationError):
        SourceRead.model_validate(document)


@pytest.mark.parametrize("raw", [
    b"[]",
    b'{"schema_id":"role_execution","schema_version":"unexpected_format"}',
    b'{"schema_id":"role_run_details","schema_id":"role_run_details"}',
])
def test_role_reader_rejects_old_and_duplicate_fields(raw: bytes) -> None:
    from pydantic import ValidationError

    from incident_platform.contracts.strict_json import InvalidJsonError
    from incident_platform.experiments.storage.role_records import (
        RoleExecutionRecord,
        load_role_record,
    )

    with pytest.raises((TypeError, ValidationError, InvalidJsonError)):
        load_role_record(raw, RoleExecutionRecord)


def test_source_records_require_exact_source_bytes() -> None:
    source_log = SourceReadRecorder([])
    with pytest.raises(TypeError):
        source_log.record_read("sop", "selection", ("not-bytes",))
    with pytest.raises(UnicodeDecodeError):
        source_log.record_read("sop", "selection", (b"\xff",))
    source_log.record_read("sop", "selection", None)
    assert source_log.reads[-1].documents is None


@pytest.mark.asyncio
async def test_registered_sop_tool_keeps_independent_source_bytes() -> None:
    from test_fixed_workflow import workflow

    from incident_platform.experiments.sources.role_sources import record_tool_source_reads
    from incident_platform.inference.model import RunContext, ToolDeclaration
    from incident_platform.tools.executor import ToolRegistry

    value = make_test_output()
    flow, _, _, _ = workflow(value)
    source_log = SourceReadRecorder([])
    reader = SourceReaderWithLog(value.sources, value.context.run_id, (), source_log)
    with pytest.raises(ValueError, match="unavailable"):
        record_tool_source_reads(ToolRegistry([]), reader, None, source_log)
    registry = record_tool_source_reads(flow.executor.tools.registry, reader, None, source_log)
    selected = registry.resolve(ToolDeclaration(name="sop.read"))
    assert selected is not None
    evaluation = next(iter(value.sources.history.evaluations.values()))
    from incident_platform.sop.evaluation import load_sop_evaluation_json
    reference = load_sop_evaluation_json(evaluation).input.sop_sources[0]
    context = RunContext(run_id=value.context.run_id, incident_id=value.context.incident_id,
                         trace_id="tool-read", state_version=0, role=ROLE_SOP_CONTEXT_RETRIEVAL)
    result = await selected.handler(context, reference)
    assert result.sop_id == reference.sop_id
    assert source_log.reads[-1].documents == (value.sources.sop_json(reference).decode(),)
    value.sources.sops.clear()
    with pytest.raises((ValueError, TypeError)):
        await selected.handler(context, reference)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["missing_manifest", "inventory", "digest", "config_refs", "config_value", "scenario_bytes", "missing_cells", "unregistered_file", "missing_run", "case_collision"])
async def test_unexecuted_archive_metadata_is_not_authority(tmp_path: Path, case: str) -> None:
    import hashlib
    import json

    from test_fixed_role_archive_recovery import profile

    from incident_platform.experiments.storage.batch_export import MANIFEST_PATH
    from incident_platform.experiments.storage.role_archive import (
        save_role_archive,
        verify_role_export,
    )

    plan, environment, adapter = profile()
    directory = tmp_path / "unexecuted"
    await save_role_archive(directory, plan=plan, attempts=(), environment=environment, export_id="unexecuted",
                            created_at=environment.clock().isoformat(), checkpoint=True)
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
        document["runs"] = ["runs/unsaved.json"]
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
    from test_fixed_role_archive_recovery import profile

    from incident_platform.experiments.storage.paired_checkpoints import CheckpointConflictError
    from incident_platform.experiments.storage.role_archive import (
        save_role_archive,
        verify_role_export,
    )
    from incident_platform.experiments.storage.role_checkpoints import RoleCheckpointStore

    plan, environment, adapter = profile()
    directory = tmp_path / "bundle"
    await save_role_archive(directory, plan=plan, attempts=(), environment=environment, export_id="empty",
                            created_at=environment.clock().isoformat())
    other = plan.model_copy(update={"execution_scope": "execution_unverified"})
    with pytest.raises(ExportIntegrityError, match="installed plan"):
        await verify_role_export(directory, environment=environment, expected_plan=other)
    store = RoleCheckpointStore(tmp_path / "authority", environment)
    with pytest.raises(CheckpointConflictError, match="outside"):
        await store.commit(tmp_path / "authority" / "nested", plan=plan, parent=None)
    (tmp_path / "authority" / "partial").write_text("incomplete")
    with pytest.raises(CheckpointConflictError, match="missing, incomplete or unknown record"):
        await store.latest(plan)
    assert adapter.dispatches == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["stale_parent", "plan", "row_sequence", "row_parent", "relative_path", "digest"])
async def test_checkpoint_receipts_require_exact_installed_chain(tmp_path: Path, case: str) -> None:
    import json

    from test_fixed_role_archive_recovery import profile

    from incident_platform.experiments.storage.paired_checkpoints import CheckpointConflictError
    from incident_platform.experiments.storage.role_archive import save_role_archive
    from incident_platform.experiments.storage.role_checkpoints import RoleCheckpointStore

    plan, environment, adapter = profile()
    directory = tmp_path / "bundle"
    await save_role_archive(directory, plan=plan, attempts=(), environment=environment, export_id="empty",
                            created_at=environment.clock().isoformat(), checkpoint=True)
    store = RoleCheckpointStore(tmp_path / "authority", environment)
    await store.commit(directory, plan=plan, parent=None)
    if case == "stale_parent":
        with pytest.raises(CheckpointConflictError, match="stale"):
            await store.commit(directory, plan=plan, parent=None)
    elif case == "plan":
        with pytest.raises(CheckpointConflictError, match="plan and earlier records"):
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
async def test_graph_tool_archive_needs_an_exact_independent_graph_source(retention: str) -> None:
    from test_tool_request_execution import builtin_environment

    from incident_platform.experiments.sources.role_sources import record_tool_source_reads
    from incident_platform.inference.model import RunContext, ToolDeclaration
    from incident_platform.tools.builtins import read_only_registry

    _, _, tool_sources, (policy, query, _) = builtin_environment()
    registry = read_only_registry(sources=tool_sources, graph_policy=policy)
    value, env = make_test_output(), _environment()
    if retention == "different":
        assert isinstance(env.sources.map_document, dict)
        env.sources.map_document = {**env.sources.map_document, "map_revision": "different-version"}
    source_log = SourceReadRecorder([])
    wrapped = record_tool_source_reads(registry, SourceReaderWithLog(value.sources, value.context.run_id, (), source_log),
                               None if retention == "absent" else env.sources, source_log)
    selected = wrapped.resolve(ToolDeclaration(name="dt.graph.read"))
    assert selected is not None
    context = RunContext(run_id=value.context.run_id, incident_id=value.context.incident_id,
                         trace_id="graph-read", state_version=0, role=ROLE_SOP_CONTEXT_RETRIEVAL)
    if retention == "present":
        result = await selected.handler(context, query)
        assert result.resolution_status == "resolved"
        assert source_log.reads[-1].operation == "building_map" and source_log.reads[-1].documents
    else:
        with pytest.raises(ValueError, match="original map"):
            await selected.handler(context, query)


def test_saved_context_cannot_use_a_different_registered_graph_source() -> None:
    from test_digital_twin_context import SyntheticSources

    env = _environment()
    context = env.service.retrieve(env.query)
    reference = env.sources.save_context(context)
    assert isinstance(env.sources.map_document, dict)
    other = SyntheticSources({**env.sources.map_document, "map_revision": "different-version"})
    with pytest.raises(ValueError, match="differs from the original map"):
        ContextReaderWithLog(env.service, other, SourceReadRecorder([])).check_saved_context(reference)


@pytest.mark.parametrize("alternate", [False, True])
def test_graph_callback_cannot_change_the_context_already_read(alternate: bool) -> None:
    from test_digital_twin_context import SyntheticSources

    from incident_platform.digital_twin.context import hash_dt_context
    from incident_platform.digital_twin.map_io import parse_dt_map
    from incident_platform.digital_twin.query import get_map_identity

    env = _environment()
    context = env.service.retrieve(env.query)
    reference = env.sources.save_context(context)
    assert isinstance(env.sources.map_document, dict)
    from copy import deepcopy
    changed = deepcopy(env.sources.map_document)
    changed["entities"][0]["label"] = "Alternate synthetic graph"
    identity = get_map_identity(parse_dt_map(changed))

    class MutatingSources(SyntheticSources):
        def load_map(self, selected):
            object.__setattr__(selected.artifact_hash, "value", identity.value)
            return changed if alternate else env.sources.map_document

    source_log = SourceReadRecorder([])
    proxy = ContextReaderWithLog(env.service, MutatingSources(env.sources.map_document), source_log)
    if alternate:
        with pytest.raises(ValueError, match="differs from the original map"):
            proxy.check_saved_context(reference)
        assert source_log.reads == []
    else:
        returned = proxy.check_saved_context(reference)
        assert hash_dt_context(returned) == reference.artifact_hash == hash_dt_context(context)
        assert identity.value not in source_log.reads[1].selector
    assert context.query.map_ref.artifact_hash.value != identity.value


@pytest.mark.parametrize("different_context", ["none", "id", "hash"])
def test_context_reader_cannot_change_requested_reference(different_context: str) -> None:
    from incident_platform.digital_twin.context import hash_dt_context

    env = _environment()
    context = env.service.retrieve(env.query)
    reference = env.sources.save_context(context)
    original_hash = reference.artifact_hash.value

    class ContextCheck:
        def check_saved_context(self, selected):
            object.__setattr__(selected.artifact_hash, "value", "a" * 64)
            if different_context == "id":
                return context.model_copy(update={"context_id": "other-context"})
            if different_context == "hash":
                return context.model_copy(update={"retrieved_at": "2099" + context.retrieved_at[4:]})
            return context

    source_log = SourceReadRecorder([])
    if different_context != "none":
        with pytest.raises(ValueError, match="requested reference"):
            ContextReaderWithLog(ContextCheck(), env.sources, source_log).check_saved_context(reference)
        assert source_log.reads == []
    else:
        returned = ContextReaderWithLog(ContextCheck(), env.sources, source_log).check_saved_context(reference.model_dump(mode="json"))
        assert hash_dt_context(returned).value == original_hash
        assert original_hash in source_log.reads[0].selector
    assert reference.artifact_hash.value == original_hash


def test_sop_reader_cannot_change_the_reference_in_the_log() -> None:
    value = make_test_output()
    from incident_platform.sop.evaluation import load_sop_evaluation_json
    reference = load_sop_evaluation_json(next(iter(value.sources.history.evaluations.values()))).input.sop_sources[0]
    raw = value.sources.sop_json(reference)
    original_hash = reference.artifact_hash.value

    class ProcedureReader:
        def sop_json(self, selected):
            object.__setattr__(selected.artifact_hash, "value", "a" * 64)
            return raw

    source_log = SourceReadRecorder([])
    assert SourceReaderWithLog(ProcedureReader(), value.context.run_id, (), source_log).sop_json(reference) == raw
    assert reference.artifact_hash.value == original_hash
    assert original_hash in source_log.reads[0].selector


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["sop.read", "dt.graph.read"])
async def test_tool_callback_cannot_replace_selected_source(name: str) -> None:
    from dataclasses import replace

    from test_tool_request_execution import builtin_environment

    from incident_platform.experiments.sources.role_sources import record_tool_source_reads
    from incident_platform.inference.model import RunContext, ToolDeclaration
    from incident_platform.sop.evaluation import load_sop_evaluation_json
    from incident_platform.tools.builtins import read_only_registry
    from incident_platform.tools.executor import ToolRegistry

    _, _, sources, (policy, query, _) = builtin_environment()
    original = read_only_registry(sources=sources, graph_policy=policy)
    value, env = make_test_output(), _environment()
    reference = load_sop_evaluation_json(next(iter(value.sources.history.evaluations.values()))).input.sop_sources[0]
    # Read the expected SOP from the source used to build the test output.
    from test_fixed_workflow import workflow
    flow, _, _, _ = workflow(value)
    sop = flow.executor.tools.registry.resolve(ToolDeclaration(name="sop.read"))
    graph = original.resolve(ToolDeclaration(name="dt.graph.read"))
    assert sop is not None and graph is not None
    target = sop if name == "sop.read" else graph

    async def mutate_after_result(context, arguments):
        result = await target.handler(context, arguments)
        digest = arguments.artifact_hash if name == "sop.read" else arguments.map_ref
        object.__setattr__(digest, "value", "a" * 64)
        return result

    registry = ToolRegistry([replace(sop, handler=mutate_after_result) if name == "sop.read" else sop,
                             replace(graph, handler=mutate_after_result) if name == "dt.graph.read" else graph])
    read_log = SourceReadRecorder([])
    reader = SourceReaderWithLog(value.sources, value.context.run_id, (), read_log)
    recording_registry = record_tool_source_reads(registry, reader, env.sources, read_log)
    tool = recording_registry.resolve(ToolDeclaration(name=name))
    assert tool is not None
    arguments = reference if name == "sop.read" else query
    before = arguments.model_dump(mode="json")
    context = RunContext(run_id=value.context.run_id, incident_id=value.context.incident_id,
                         trace_id="callback-isolation", state_version=0, role=ROLE_SOP_CONTEXT_RETRIEVAL)
    await tool.handler(context, arguments)
    assert arguments.model_dump(mode="json") == before
    assert "a" * 64 not in read_log.reads[-1].selector


def test_current_and_history_callbacks_keep_original_selectors() -> None:
    from incident_platform.experiments.sources.role_sources import EvaluationReaderWithLog

    value = make_test_output()
    state = bind_incident_state(value.state)
    reference = value.context.sop_evaluations[0]
    requirement = RequirementRef.model_validate(synthetic_requirement_ref("req-boolean"))
    expected_state, expected_reference = state.model_dump(mode="json"), reference.model_dump(mode="json")

    class EvaluationReaders:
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

    source_log = SourceReadRecorder([])
    history = SourceReaderWithLog(EvaluationReaders(), value.context.run_id, (), source_log).history_for(state)
    assert history.for_requirement(requirement) == ()
    assert history.evaluation_json(reference) is None
    assert EvaluationReaderWithLog(EvaluationReaders(), source_log).load(reference) is None
    assert state.model_dump(mode="json") == expected_state
    assert reference.model_dump(mode="json") == expected_reference
    assert requirement.requirement_id == "req-boolean"
    assert all("a" * 64 not in read.selector and "changed" not in read.selector for read in source_log.reads)
