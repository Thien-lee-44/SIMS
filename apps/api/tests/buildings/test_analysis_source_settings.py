import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from incident_platform.buildings.analysis.analysis_sources import SourceFile, load_analysis_sources
from incident_platform.buildings.analysis.request_context import building_tools_exhausted
from incident_platform.common.content_hash import hash_bytes


@pytest.mark.parametrize(("attempts", "rounds", "stopped"), [(1, 1, False), (0, 1, True), (1, 0, True)])
def test_source_tools_stop_at_either_budget(attempts, rounds, stopped):
    request = SimpleNamespace(allowed_tools=("source.dt.retrieve",), messages=(SimpleNamespace(
        content=json.dumps({"source_tool_budget": {"remaining_attempts": attempts, "remaining_rounds": rounds}}),
    ),))
    assert building_tools_exhausted(request) is stopped


def test_source_file_is_relative_to_profile_and_checks_changed_bytes(tmp_path: Path):
    root = tmp_path / "portable"
    root.mkdir()
    source = root / "procedure.json"
    source.write_bytes(b"checked source")
    selected = SourceFile(path="procedure.json", checksum=hash_bytes(b"checked source"))
    assert selected.read(root) == b"checked source"
    source.write_bytes(b"changed source")
    with pytest.raises(ValueError, match="checksum"):
        selected.read(root)


def test_profile_and_sources_are_bounded_before_parsing(tmp_path: Path):
    source = tmp_path / "large.json"
    with source.open("wb") as stream:
        stream.truncate(4 * 1024 * 1024 + 1)
    with pytest.raises(ValueError, match="too large"):
        load_analysis_sources(source)
    with pytest.raises(ValueError, match="too large"):
        SourceFile(path=source.name, checksum=hash_bytes(b"")).read(tmp_path)

@pytest.mark.asyncio
async def test_selected_report_cannot_come_from_another_incident():
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    from incident_platform.buildings.analysis.building_analysis import (
        BuildingAnalysisError,
        BuildingAnalysisService,
    )
    store = Mock()
    report = SimpleNamespace(record=SimpleNamespace(evidence_id="report_one"))
    store.evidence_many = AsyncMock(return_value=(report,))
    service = BuildingAnalysisService(store)
    state = SimpleNamespace(run_id="run_one", evidence_refs=(SimpleNamespace(evidence_id="report_one"),))
    assert await service._read_selected_report(state, "report_one") is report
    with pytest.raises(BuildingAnalysisError, match="saved for this incident"):
        await service._read_selected_report(state, "report_other")
    store.evidence_many.assert_awaited_once_with("run_one", ("report_one",))

def test_context_hook_keeps_each_report_and_trace_separate():
    from types import SimpleNamespace
    from unittest.mock import Mock

    from test_openai_responses_adapter import request

    from incident_platform.agents.role_ids import ROLE_PLANNING, ROLE_VERIFICATION
    from incident_platform.buildings.analysis.building_analysis import BuildingAnalysisInput
    from incident_platform.buildings.analysis.request_context import building_request_context
    from incident_platform.inference.model import Message

    basis = SimpleNamespace(run_id="run_one", incident_id="incident_one")
    def hook(report_id, trace_id, assessment=None):
        source = Mock()
        source.model_dump.return_value = {"building_id": "office"}
        building = Mock()
        building.model_dump.return_value = {"report_id": report_id}
        building.run = SimpleNamespace(run_id="building_one", source=source)
        building.report_received_at = "2026-01-01T00:00:00Z"
        building.read_at = "2026-01-01T00:00:01Z"
        building.through_simulation_second = 300
        building.source_state = "current"
        building.paths = building.latest = building.history = building.indicators = ()
        report = SimpleNamespace(record=SimpleNamespace(evidence_id=report_id))
        inputs = BuildingAnalysisInput("execution_"+report_id, trace_id, basis, report, building, source_assessment=assessment)
        return building_request_context(inputs, source_guide={"resources": [{"resource_id": "building_equipment", "design_values": [{"entity_id": "outlet", "attribute_id": "rated_airflow_kg_s", "attribute": {"status": "known", "value": 0.4}, "unit": "kg/s"}]}]})

    profile = SimpleNamespace(tool_limits=SimpleNamespace(max_attempts=8),
                              role_execution=SimpleNamespace(max_tool_rounds=3))
    history = SimpleNamespace(execution=SimpleNamespace(initial_basis=basis, profile=profile),
                              tool_attempts=0, tool_rounds=0)
    first = request()
    first = first.model_copy(update={"context": first.context.model_copy(update={
        "run_id": basis.run_id, "incident_id": basis.incident_id, "trace_id": "trace_a",
    })})
    second = first.model_copy(update={"context": first.context.model_copy(update={"trace_id": "trace_b"})})
    prepare_a, prepare_b = hook("report_a", "trace_a"), hook("report_b", "trace_b")
    for prepare, value, expected in [(prepare_a, first, "report_a"), (prepare_b, second, "report_b"), (prepare_a, first, "report_a")]:
        actual = prepare(history, value)
        first_user = next(json.loads(message.content) for message in actual.messages if message.role == "user")
        assert "Use proposals=[]" in first_user["assigned_response_role"]["proposal_guidance"]
        first_user = next(json.loads(message.content) for message in actual.messages if message.role == "user")
        assert first_user["assigned_response_role"]["role_id"] == value.context.role
        assert first_user["assigned_response_role"]["role_profile"] == value.prompt.instruction_set
        assert first_user["assigned_response_role"]["claim_checks_allowed"] == (value.context.role == "verification")
        saved = json.loads(actual.messages[-1].content)
        assert saved["saved_building_context"]["report_id"] == expected
        assert saved["response_identity"]["run_id"] == basis.run_id
        assert saved["response_identity"]["incident_id"] == basis.incident_id
        assert saved["response_identity"]["evidence_reference_run_id"] == basis.run_id
        assert saved["source_assessment"] == {"status": "unavailable", "reason": None, "result": None}
        assert saved["checked_source_guide"]["resources"][0]["design_values"][0]["attribute"]["value"] == 0.4
        assert "globally unique" in saved["output_contract"]["claim_identity"]
        assert "recorded times" in saved["analysis_task"]
        assert "separate unstated concern is not a prerequisite" in saved["analysis_task"]
        assert "mapped component" in saved["output_contract"]["action_specificity"]
        assert "only when the cited procedure permits" in saved["output_contract"]["action_specificity"]
        assert "does not authorize control changes" in saved["output_contract"]["action_specificity"]
        assert "Every clause" in saved["output_contract"]["proposed_action_support"]
        assert "cited applicable SOP step" in saved["output_contract"]["proposed_action_support"]
        from incident_platform.output.model import STATUS_FOR_RECOMMENDED_DECISION
        assert saved["output_contract"]["decision_status"] == dict(STATUS_FOR_RECOMMENDED_DECISION)
        assert "registered mandatory" in saved["output_contract"]["decision_requirements"]["request_information"]
    flat_basis = {
        "schema_id": "incident_state",
        "run_id": basis.run_id,
        "incident_id": basis.incident_id,
        "state_version": 1,
        "state_hash": {
            "value": "0" * 64,
            "hash_algorithm": "sha-256",
            "json_format": "rfc8785",
        },
    }
    context = first.context.model_copy(update={"role": ROLE_VERIFICATION, "state_version": 1})
    verification = first.model_copy(update={"context": context, "messages": (
        *first.messages,
        Message(role="user", content=json.dumps({"role_input": {"basis": flat_basis}})),
        Message(role="user", content=json.dumps({"acceptance_context": {"kind": "state", "state": flat_basis}})),
    )})
    claim = {
        "claim_id": "measured_temperature",
        "original": {
            "evidence_refs": [{"evidence_id": "temperature_report"}],
            "sop_refs": [],
            "digital_twin_refs": [],
        },
    }
    verifier_history = SimpleNamespace(
        **vars(history), acceptance=SimpleNamespace(source_material=json.dumps({
            "claims": json.dumps([claim]),
        })),
    )
    verifier_context = json.loads(prepare_a(verifier_history, verification).messages[-1].content)
    assert "latest" not in verifier_context["saved_building_context"]
    assert "history" not in verifier_context["saved_building_context"]
    assert verifier_context["saved_building_context"]["report_id"] == "report_a"
    assert verifier_context["report_measurement_times"] == []
    assert verifier_context["source_assessment"] == saved["source_assessment"]
    assert verifier_context["verification_reply"]["basis"] == flat_basis
    assert "Do not wrap" in verifier_context["verification_reply"]["instruction"]
    assert "at most once" in verifier_context["verification_reply"]["instruction"]
    assert "Do not copy full references" in verifier_context["verification_reply"]["instruction"]
    assert verifier_context["checked_claim_sources"] == {
        "measured_temperature": [{"source_id": "source_1", "evidence_id": "temperature_report"}],
    }
    assert "reply_coverage" not in verifier_context
    planning = first.model_copy(update={"context": first.context.model_copy(
        update={"role": ROLE_PLANNING},
    )})
    subsequent = json.loads(prepare_a(history, planning).messages[-1].content)
    assert "history" in subsequent["saved_building_context"]
    assert "not just in the role reasoning" in subsequent["reply_coverage"]["instruction"]
    coverage = subsequent["reply_coverage"]
    assert "equipment path in its own claim" in coverage["building_links"]
    assert "retrieve the matching relations resources" in coverage["building_links"]
    assert "only the exact two entities and relationship" in coverage["building_links"]
    assert "not establish a link from any sensor to the outlet" in coverage["building_links"]
    assert "supported association in its own claim with its own source" in coverage["building_links"]
    assert "the link was not checked" in coverage["building_links"]
    assert coverage["checked_procedure_available"] is False
    saved_step = {"evaluation": {"evaluation_id": "checked_review"},
                  "step_ref": {"step_id": "review_measurements"}}
    planning_with_step = planning.model_copy(update={"messages": (*planning.messages,
        Message(role="user", content=json.dumps({"payload_scope": {"sop_steps": [saved_step]}})),
    )})
    checked = prepare_a(history, planning_with_step)
    checked_view = json.loads(checked.messages[-1].content)["reply_coverage"]
    assert checked_view["checked_procedure_available"] is True
    assert "instead of checking the same procedure again" in checked_view["procedure_use"]
    assert "independent reference at that same time" in subsequent["reply_coverage"]["explain_changes"]
    assert "both differ from their independent references" in subsequent["reply_coverage"]["explain_changes"]
    assert "verification_reply" not in subsequent
    from incident_platform.buildings.analysis.source_readings import SourceAssessmentResult
    assessed = SourceAssessmentResult(source=None, reading_order=("measured_point_at_300",), reads=1,
                                      rooms_to_watch=(), recovered_reads=(), outside_model=False)
    transferred = json.loads(hook("report_a", "trace_a", assessed)(history, first).messages[-1].content)
    assert transferred["source_assessment"] == {
        "status": "available", "reason": None, "result": assessed.model_dump(mode="json"),
    }
    with pytest.raises(ValueError, match="another analysis"):
        prepare_a(history, second)
    wrong_run = first.model_copy(update={"context": first.context.model_copy(update={"run_id": "another_run"})})
    with pytest.raises(ValueError, match="another analysis"):
        prepare_a(history, wrong_run)

def test_model_record_files_are_private_and_never_overwritten(tmp_path: Path):
    import stat

    from incident_platform.buildings.analysis.recorded_adapter import (
        private_directory,
        write_private_record,
    )
    folder = tmp_path / "private"
    private_directory(folder)
    output = folder / "request.json"
    write_private_record(output, b"{}")
    assert stat.S_IMODE(output.stat().st_mode) == 0o600
    assert stat.S_IMODE(folder.stat().st_mode) == 0o700
    with pytest.raises(FileExistsError):
        write_private_record(output, b"changed")
    folder.chmod(0o755)
    with pytest.raises(ValueError, match="private recording"):
        private_directory(folder)
    folder.chmod(0o700)
    link = tmp_path / "linked"
    link.symlink_to(folder, target_is_directory=True)
    with pytest.raises(ValueError, match="private recording"):
        private_directory(link)


def test_saved_run_access_requires_this_workspace_and_matching_checksums(tmp_path):
    from incident_platform.buildings.simulation.demo_view import DemoSettings, check_saved_run_scope
    settings = DemoSettings("http://127.0.0.1:5000", "unused", tmp_path, 1)
    run = SimpleNamespace(run_id="saved_run", source=SimpleNamespace(building_id="office"),
                          model_checksum=hash_bytes(b"model"), signal_map_checksum=hash_bytes(b"signals"))
    with pytest.raises(ValueError, match="outside this demo workspace"):
        check_saved_run_scope(settings, run)
    (tmp_path / "runs").mkdir()
    marker = tmp_path / "runs/saved_run.json"
    saved = {"run_id": run.run_id, "building_id": "office",
             "model_checksum": run.model_checksum, "signal_map_checksum": run.signal_map_checksum}
    marker.write_text(json.dumps(saved))
    check_saved_run_scope(settings, run)
    marker.write_text(json.dumps({**saved, "model_checksum": hash_bytes(b"other model")}))
    with pytest.raises(ValueError, match="outside this demo workspace"):
        check_saved_run_scope(settings, run)


def test_analysis_paths_keep_physical_reference_in_report_room():
    from incident_platform.buildings.reports.reading_map import ReadingMap, ReadingPath
    def path(point, entity, room):
        return ReadingPath(point=point, entity_id=entity, room_id=room,
                           equipment_ids=(), relation_ids=())
    paths = (
        path("temperature_y", "temperature_sensor", "training_room"),
        path("airflow_y", "airflow_sensor", "training_room"),
        path("fan_u", "fan", "training_room"),
        path("fan_activate", "fan", "training_room"),
        path("office_temperature_y", "office_sensor", "office"),
    )
    readings = ReadingMap(paths, frozenset({"training_room", "office"}),
                          frozenset({"temperature_y", "airflow_y", "office_temperature_y"}))
    assert {p.point for p in readings.for_analysis_report(("temperature_sensor",)).paths} == {
        "temperature_y", "airflow_y",
    }


def test_model_reports_exclude_controls_other_rooms_and_later_reports():
    from types import SimpleNamespace

    from incident_platform.buildings.analysis.request_context import _scope_messages
    from incident_platform.inference.model import Message
    building = SimpleNamespace(observation_basis="recorded", indicators=(), read_at="2026-01-01T00:10:00Z")
    def record(name, entity="temperature_sensor", signal="temperature", received="2026-01-01T00:09:00Z"):
        return {"schema_id": "evidence_with_source", "evidence_id": name,
                "entity_refs": [entity], "received_at": received, "payload": {"signal": signal, "value": 298}}
    good = record("selected_report")
    reports = [good, record("command", signal="fan_setting"), record("override", signal="fan_override"),
               record("other_room", entity="office_sensor"), record("later", received="2026-01-01T00:11:00Z")]
    message = Message(role="user", content=json.dumps({
        "role_input": {"stored_evidence_records": reports},
        "verification_material": {"evidence": reports},
    }))
    saved = json.loads(_scope_messages((message,), frozenset({"temperature_sensor"}), building)[0].content)
    assert saved["role_input"]["stored_evidence_records"] == [good]
    assert saved["verification_material"]["evidence"] == [good]

def test_outlet_rating_uses_checked_source_without_expanding_scope():
    from types import SimpleNamespace

    from test_digital_twin_context import _environment
    from test_saved_digital_twin_map import _document, _entities

    from incident_platform.buildings.analysis.analysis_access import BuildingMapAccess
    from incident_platform.buildings.analysis.environment_setup import (
        building_equipment_query,
        building_source_guide,
    )
    from incident_platform.contracts.map_check_codes import UNTRUSTED_DT_PERMISSION
    from incident_platform.digital_twin.context import DtContextValidationError
    from incident_platform.digital_twin.context_service import ContextService

    document = _document()
    outlet = next(entity for entity in _entities(document) if entity["entity_id"] == "asset-1")
    outlet["attributes"]["rated_airflow_kg_s"] = {"status": "known", "value": 0.4}
    env = _environment(document)
    building = SimpleNamespace(map=env.building_map)
    readings = SimpleNamespace(paths=(
        SimpleNamespace(equipment_ids=()),
        SimpleNamespace(equipment_ids=("asset-1", "handler")),
    ))
    query = building_equipment_query(env.query, readings, building)
    assert query is not None
    guide = building_source_guide({"building_equipment": query}, building)
    from incident_platform.contracts.source_operations import SOP_CHECK_TOOL
    assert guide["procedure_check"]["resource_id"] == "building_procedure"
    assert guide["procedure_check"]["tool"] == SOP_CHECK_TOOL
    value = guide["resources"][0]["design_values"][0]
    assert value["entity_id"] == "asset-1"
    assert value["attribute"] == {"status": "known", "value": 0.4}
    assert value["unit"] == "kg/s"
    assert value["sources"] == [source.model_dump(mode="json") for source in next(entity for entity in env.building_map.entities if entity.entity_id == "asset-1").sources]
    policy = BuildingMapAccess((env.query, query), env.building_map)
    service = ContextService(sources=env.sources, policy=policy,
                             clock=lambda: "2026-10-24T03:00:10Z",
                             new_context_id=lambda: "outlet_context")
    result = service.retrieve(query)
    assert result.resolution_status == "resolved"
    assert [entity.entity_id for entity in result.entities] == ["asset-1"]
    assert result.entities[0].attributes["rated_airflow_kg_s"].value == 0.4
    assert result.relations == ()
    saved = env.sources.save_context(result)
    assert service.check_saved_context(saved) == result
    assert service.retrieve(env.query).location.status == "resolved"
    changed = query.model_copy(update={"target_entity_id": "room-1"})
    with pytest.raises(DtContextValidationError) as denied:
        service.retrieve(changed)
    assert {issue.code for issue in denied.value.violations} == {UNTRUSTED_DT_PERMISSION}
    readings.paths = (SimpleNamespace(equipment_ids=("asset-1",)),
                      SimpleNamespace(equipment_ids=("other_outlet",)))
    assert building_equipment_query(env.query, readings, building) is None

@pytest.mark.asyncio
async def test_source_refresh_keeps_both_selected_contexts_and_limits(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from test_digital_twin_context import _environment

    from incident_platform.buildings.analysis import refresh_sources
    from incident_platform.contracts.source_operations import READ_DIGITAL_TWIN
    from incident_platform.persistence.roles.role_tool_records import SourceToolObserved
    from incident_platform.tools.source_contracts import SourceToolDataKind, SourceToolObservation

    env = _environment()
    context = env.service.retrieve(env.query)
    def event(resource):
        return SimpleNamespace(observation=SourceToolObserved(
            kind="source_tool_observed", call_id="read_" + resource,
            action_id="action_" + resource, status="succeeded", handler_invoked=True,
            error_code=None, result=SourceToolObservation(
                schema_id=SourceToolDataKind.READ, resource_id=resource,
                operation=READ_DIGITAL_TWIN, artifact=context,
            ), events=(),
        ))
    history = SimpleNamespace(
        basis=env.query.state,
        execution=SimpleNamespace(execution_id="source_refresh_run",
            profile=SimpleNamespace(source_material_policy=SimpleNamespace(max_contexts=2, max_evaluations=1))),
        events=(event("room_location"), event("outlet_rating")),
        tool_committed=None, tool_reserved=None, tool_observed=None, acceptance=None,
    )
    monkeypatch.setattr(refresh_sources, "read_state_row", AsyncMock(return_value=env.sources.state))
    monkeypatch.setattr(refresh_sources, "state_from_row", lambda value: value)
    factory = AsyncMock(return_value=SimpleNamespace(
        queries={"room_location": env.query, "outlet_rating": env.query}, evaluations={},
    ))
    produced = {}
    async def read(connection, receipt_id, query):
        produced.setdefault(receipt_id, SimpleNamespace(receipt_id=receipt_id, artifact=context))
        return produced[receipt_id]
    sources = SimpleNamespace(observe_dt_on=AsyncMock(side_effect=read),
                              load_verified_view_on=AsyncMock())
    ids = await refresh_sources.refresh_building_sources(
        None, history, ("earlier_basis_read",), sources=sources, source_factory=factory,
    )
    assert len(ids) == 2 and "earlier_basis_read" not in ids
    assert len(factory.await_args.args[2]) == 2
    sources.load_verified_view_on.assert_awaited_once_with(None, ids, history.basis, position="current")
    assert await refresh_sources.refresh_building_sources(
        None, history, ids, sources=sources, source_factory=factory,
    ) == ids
    history.execution.profile.source_material_policy.max_contexts = 3
    history.tool_committed = SimpleNamespace(state_receipt_id=None)
    history.tool_reserved = SimpleNamespace(observation_receipt_id="original_current_read")
    history.tool_observed = event("room_location").observation
    continued = await refresh_sources.refresh_building_sources(
        None, history, ("original_current_read",), sources=sources, source_factory=factory,
    )
    assert "original_current_read" in continued and len(continued) == 3
    history.acceptance = SimpleNamespace(source_receipt_ids=continued)
    count = sources.observe_dt_on.await_count
    assert await refresh_sources.refresh_building_sources(
        None, history, (), sources=sources, source_factory=factory,
    ) == continued
    assert sources.observe_dt_on.await_count == count
    history.acceptance = None
    history.execution.profile.source_material_policy.max_contexts = 1
    before = sources.observe_dt_on.await_count
    with pytest.raises(ValueError, match="material limit"):
        await refresh_sources.refresh_building_sources(
            None, history, ids, sources=sources, source_factory=factory,
        )
    assert sources.observe_dt_on.await_count == before

def test_sop_catalogue_keeps_other_rooms_while_model_records_stay_scoped():
    from incident_platform.buildings.analysis.environment_setup import building_evidence_catalogue
    from incident_platform.buildings.analysis.request_context import _scope_messages
    from incident_platform.inference.model import Message

    records = tuple(SimpleNamespace(
        record=SimpleNamespace(schema_id="evidence_with_source", evidence_id=name),
        delivery=SimpleNamespace(run_id="building_run"),
    ) for name in ("training_report", "office_report"))
    assert [ref["evidence_id"] for ref in building_evidence_catalogue(records)] == [
        "training_report", "office_report",
    ]
    documents = [
        {"schema_id": "evidence_with_source", "evidence_id": name,
         "entity_refs": [entity], "received_at": "2026-01-01T00:09:00Z",
         "payload": {"signal": "temperature", "value": 298}}
        for name, entity in (("training_report", "training_sensor"),
                             ("office_report", "office_sensor"))
    ]
    scoped = _scope_messages(
        (Message(role="user", content=json.dumps({"role_input": {
            "stored_evidence_records": documents,
        }})),),
        frozenset({"office_sensor"}), SimpleNamespace(observation_basis="recorded", indicators=(), read_at="2026-01-01T00:10:00Z"),
    )
    assert json.loads(scoped[0].content)["role_input"]["stored_evidence_records"] == [documents[1]]
    with pytest.raises(ValueError, match="missing"):
        building_evidence_catalogue((records[0], None))

def test_selected_operator_question_is_kept_separate_from_sensor_controls():
    from incident_platform.buildings.analysis.request_context import _scope_messages
    from incident_platform.inference.model import Message

    building = SimpleNamespace(observation_basis="recorded", indicators=(),
        read_at="2026-01-01T00:10:00Z",
        paths=(SimpleNamespace(room_id="office"), SimpleNamespace(room_id="training")),
    )
    question = {
        "schema_id": "evidence_with_source", "evidence_id": "operator_question",
        "source_id": "operator_report", "modality": "field_report",
        "entity_refs": ["office", "training"], "received_at": "2026-01-01T00:09:00Z",
        "payload": {"text": "Compare the saved measurements in the two rooms."},
        "processing_steps": [{"operation": "read_operator_report", "producer": "building_viewer"}],
    }
    records = [question, {**question, "evidence_id": "another_question"},
               {**question, "entity_refs": ["unselected_room"]},
               {**question, "received_at": "2026-01-01T00:11:00Z"},
               {**question, "source_id": "simulation_control", "payload": {"signal": "fan_override", "value": 1}}]
    message = Message(role="user", content=json.dumps({"role_input": {
        "stored_evidence_records": records,
    }, "verification_material": {"evidence": records}}))
    saved = json.loads(_scope_messages(
        (message,), frozenset({"office_sensor", "training_sensor"}), building,
        selected_report_id="operator_question",
    )[0].content)
    assert saved["role_input"]["stored_evidence_records"] == [question]
    assert saved["verification_material"]["evidence"] == [question]
    without_selection = json.loads(_scope_messages(
        (message,), frozenset({"office_sensor"}), building,
    )[0].content)
    assert without_selection["role_input"]["stored_evidence_records"] == []

def test_supply_query_uses_report_path_without_a_scenario_label():
    from test_digital_twin_context import _environment

    from incident_platform.buildings.analysis.environment_setup import building_air_supply_query

    env = _environment()
    room_query = env.query.model_copy(update={"target_entity_id": "office"})
    context = SimpleNamespace(paths=(
        SimpleNamespace(entity_id="office_flow", room_id="office",
                        equipment_ids=("office_outlet", "shared_handler", "supply_fan")),
        SimpleNamespace(entity_id="training_flow", room_id="training",
                        equipment_ids=("training_outlet", "shared_handler", "supply_fan")),
        SimpleNamespace(entity_id="comparison_flow", room_id="comparison",
                        equipment_ids=("comparison_outlet", "other_handler", "other_fan")),
    ))
    query = building_air_supply_query(room_query, context)
    assert query.target_entity_id == "shared_handler"
    assert query.kind == "relations" and query.relation_types == ("depends_on",)
    assert query.max_depth == 1 and query.selected_attribute_ids == ()
    assert query.map_ref == room_query.map_ref and query.as_of == room_query.as_of
    unrelated = room_query.model_copy(update={"target_entity_id": "unreported_room"})
    assert building_air_supply_query(unrelated, context) is None

def test_room_filter_keeps_checked_artifact_references_unchanged():
    from incident_platform.buildings.analysis.request_context import _scope_messages
    from incident_platform.inference.model import Message

    reference = {"schema_id": "evidence_with_source", "run_id": "report_run",
                 "evidence_id": "other_room_report"}
    later_ref = {**reference, "evidence_id": "later_report"}
    unrelated_ref = {**reference, "evidence_id": "unrelated_report"}
    wrong_run_ref = {**reference, "run_id": "another_run"}
    evaluation = {"schema_id": "sop_evaluation", "evaluation_id": "saved_check",
                  "input": {"evidence_sources": [reference, later_ref]}}
    excluded_record = {
        **reference, "entity_refs": ["other_room_sensor"],
        "received_at": "2026-01-01T00:09:00Z",
        "payload": {"signal": "temperature", "value": 298.0},
    }
    later_record = {**excluded_record, **later_ref, "received_at": "2026-01-01T00:11:00Z"}
    unrelated_record = {**excluded_record, **unrelated_ref}
    document = {
        "source_material": {"evaluations": [evaluation]},
        "role_input": {
            "state": {"evidence_refs": [reference, later_ref, unrelated_ref, wrong_run_ref]},
            "stored_evidence_records": [excluded_record, later_record, unrelated_record],
        },
    }
    result = _scope_messages(
        (Message(role="user", content=json.dumps(document)),),
        frozenset({"selected_room_sensor"}),
        SimpleNamespace(observation_basis="recorded", indicators=(), read_at="2026-01-01T00:10:00Z"),
    )
    actual = json.loads(result[0].content)
    assert actual["source_material"]["evaluations"] == [evaluation]
    assert actual["role_input"]["state"]["evidence_refs"] == [reference]
    assert actual["role_input"]["stored_evidence_records"] == []


def test_multi_room_supply_queries_include_comparison_branch_only():
    from test_digital_twin_context import _environment

    from incident_platform.buildings.analysis.analysis_access import BuildingMapAccess
    from incident_platform.buildings.analysis.environment_setup import building_air_supply_queries

    env = _environment()
    room = env.query.model_copy(update={"target_entity_id": "office"})
    context = SimpleNamespace(paths=(
        SimpleNamespace(entity_id="office_flow", room_id="office", equipment_ids=("outlet_a", "shared")),
        SimpleNamespace(entity_id="other_flow", room_id="other", equipment_ids=("outlet_b", "shared")),
        SimpleNamespace(entity_id="compare_flow", room_id="compare", equipment_ids=("outlet_c", "separate")),
    ))
    queries = building_air_supply_queries(room, context)
    assert {q.target_entity_id for q in queries.values()} == {"shared", "separate"}
    assert len(queries) == len({q.query_id for q in queries.values()}) == 2
    assert all(q.map_ref == room.map_ref and q.as_of == room.as_of for q in queries.values())
    # An unregistered target cannot broaden the installed queries.
    from unittest.mock import Mock
    graph = Mock(entities=(), relations=())
    access = BuildingMapAccess(tuple(queries.values()), graph)
    unrelated = next(iter(queries.values())).model_copy(update={"target_entity_id": "unreported"})
    assert access.authorize(unrelated) is None


def test_report_times_use_original_frame_timestamp_not_equal_value_or_order():
    from incident_platform.buildings.analysis.request_context import report_measurement_times
    from incident_platform.buildings.reports.incident_context import TimedReading
    from incident_platform.inference.model import Message

    def measurement(second, timestamp):
        return TimedReading.model_validate({
            "simulation_second": second, "simulated_observed_at": timestamp, "received_at": timestamp,
            "reading": {"entity_id": "flow_sensor", "point": "flow_y", "kind": "airflow", "value": 0.2, "unit": "kg/s"},
        })
    before = measurement(300, "2026-01-01T00:05:00Z")
    after = measurement(600, "2026-01-01T00:10:00Z")
    report = {"schema_id": "evidence_with_source", "evidence_id": "report_later",
              "entity_refs": ["flow_sensor"], "observed_at": after.received_at,
              "payload": {"signal": "airflow", "value": 0.2, "unit": "kg/s"}}
    future = {**report, "evidence_id": "future", "observed_at": "2026-01-01T00:15:00Z"}
    message = Message(role="user", content=json.dumps({"role_input": {"stored_evidence_records": [report, future]}}))
    paths = (SimpleNamespace(point="flow_y", entity_id="flow_sensor", room_id="room"),)
    rows = report_measurement_times((message,), (after, before), paths)
    assert len(rows) == 1 and rows[0]["evidence_id"] == "report_later"
    assert rows[0]["simulation_second"] == 600 and rows[0]["room_id"] == "room"
    assert rows[0]["collected_at"] == after.received_at
    assert rows[0]["simulated_observed_at"] == after.simulated_observed_at
    assert rows[0]["display_time"]["collected"] == "01 Jan 2026 07:10:00 Hanoi time"
    assert set(rows[0]["display_time"]) == {"collected"}


def test_reply_lists_each_channel_including_one_without_report_times() -> None:
    from incident_platform.buildings.analysis.request_context import reply_channels
    from incident_platform.buildings.reports.reading_map import ReadingPath

    airflow = ReadingPath(
        room_id="office", entity_id="airflow_sensor", point="airflow",
        equipment_ids=(), relation_ids=(),
    )
    temperature = ReadingPath(
        room_id="office", entity_id="temperature_sensor", point="temperature",
        equipment_ids=(), relation_ids=(),
    )
    sample = {"room_id": "office", "entity_id": airflow.entity_id, "point": airflow.point}
    channels = reply_channels((temperature, airflow), [
        {**sample, "simulation_second": 600},
        {**sample, "simulation_second": 300},
        {**sample, "simulation_second": 600},
    ])
    assert channels == [
        {**sample, "report_times": [300, 600]},
        {"room_id": "office", "entity_id": temperature.entity_id,
         "point": temperature.point, "report_times": []},
    ]


def test_room_comparison_pairs_only_same_channel_unit_and_time():
    from incident_platform.buildings.analysis.request_context import report_comparison_groups
    from incident_platform.inference.model import Message

    record = {"evidence_id": "independent", "entity_refs": ["sensor_a"], "payload": {
        "measurement_role": "independent_operating_reference", "point": "point_a", "signal": "airflow",
        "unit": "kg/s", "readings": [{"simulation_second": 300, "value": 0.21}, {"simulation_second": 600, "value": 0.22}],
    }}
    wrong = {**record, "evidence_id": "wrong_unit", "payload": {**record["payload"], "unit": "L/s"}}
    message = Message(role="user", content=json.dumps({"role_input": {"stored_evidence_records": [record, wrong]}}))
    rows = [
        {"room_id": "room_a", "entity_id": "sensor_a", "point": "point_a", "quantity": "airflow",
         "unit": "kg/s", "simulation_second": 300, "value": 0.2, "evidence_id": "measured_a"},
        {"room_id": "room_b", "entity_id": "sensor_b", "point": "point_b", "quantity": "airflow",
         "unit": "kg/s", "simulation_second": 300, "value": 0.3, "evidence_id": "measured_b"},
    ]
    rows.append({**rows[0], "simulation_second": 600, "value": 0.22, "evidence_id": "measured_later"})
    grouped = report_comparison_groups((message,), rows)
    assert grouped[0]["samples"] == [{
        "simulation_second": 300, "evidence_id": "measured_a", "reported_value": 0.2,
        "operating_references": [{"evidence_id": "independent", "reference_value": 0.21, "reported_minus_reference": -0.01,
                                  "representation_error_bound": pytest.approx(5.72e-17, abs=1e-19)}],
    }, {
        "simulation_second": 600, "evidence_id": "measured_later", "reported_value": 0.22,
        "operating_references": [{"evidence_id": "independent", "reference_value": 0.22, "reported_minus_reference": 0.0,
                                  "representation_error_bound": pytest.approx(5.55e-17, abs=1e-19)}],
    }]
    assert grouped[1]["samples"][0]["operating_references"] == []
    assert all("value" not in sample for group in grouped for sample in group["samples"])
    assert grouped[0]["samples"][0]["reported_value"] == rows[0]["value"]
    assert grouped[0]["samples"][0]["operating_references"][0]["reference_value"] == record["payload"]["readings"][0]["value"]
    assert all(key not in json.dumps(grouped) for key in ("normal", "fault", "diagnosis", "expected"))


def test_request_evidence_ids_exclude_later_report_without_changing_saved_state():
    from incident_platform.buildings.analysis.request_context import _scope_messages
    from incident_platform.inference.model import Message

    records = [
        {"schema_id": "evidence_with_source", "evidence_id": name,
         "entity_refs": ["office_sensor"], "received_at": at,
         "payload": {"signal": "temperature", "value": 298}}
        for name, at in [("available_report", "2026-01-01T00:09:00Z"),
                         ("later_report", "2026-01-01T00:11:00Z")]
    ]
    original = {"role_input": {"stored_evidence_records": records,
        "state": {"evidence_refs": [{"run_id": "office_run", "evidence_id": record["evidence_id"]}
                                    for record in records]}}}
    message = Message(role="user", content=json.dumps(original))
    result = json.loads(_scope_messages(
        (message,), frozenset({"office_sensor"}), SimpleNamespace(observation_basis="recorded", indicators=(), read_at="2026-01-01T00:10:00Z"),
    )[0].content)
    assert result["role_input"]["state"]["evidence_refs"] == [original["role_input"]["state"]["evidence_refs"][0]]
    assert len(original["role_input"]["state"]["evidence_refs"]) == 2


def test_building_citation_filter_checks_physical_scope_and_read_time():
    from unittest.mock import Mock

    from incident_platform.buildings.analysis.request_context import building_evidence_filter
    from incident_platform.buildings.simulation.observations import ReadingKind

    reading = SimpleNamespace(reading=SimpleNamespace(kind=ReadingKind.TEMPERATURE,
        point="room_temperature_y", entity_id="office_sensor"), simulation_second=300,
        received_at="2026-01-01T00:09:00Z")
    building = SimpleNamespace(observation_basis="recorded", indicators=(), paths=(SimpleNamespace(point="room_temperature_y", entity_id="office_sensor"),),
        latest=(reading,), history=(), through_simulation_second=300, read_at="2026-01-01T00:10:00Z")
    check = building_evidence_filter(SimpleNamespace(building=building,
        report=SimpleNamespace(record=SimpleNamespace(evidence_id="selected_report"))))
    record = Mock()
    value = {"schema_id": "evidence_with_source", "evidence_id": "available_report",
             "entity_refs": ["office_sensor"], "received_at": "2026-01-01T00:09:00Z",
             "payload": {"signal": "temperature", "value": 298}}
    record.model_dump.return_value = value
    assert check(record)
    record.model_dump.return_value = {**value, "received_at": "2026-01-01T00:11:00Z"}
    assert not check(record)
    record.model_dump.return_value = {**value, "entity_refs": ["other_sensor"]}
    assert not check(record)


def test_procedure_citation_choices_keep_complete_registered_pairs():
    from incident_platform.buildings.analysis.request_context import procedure_citation_choices
    from incident_platform.inference.model import Message

    steps = [
        {"evaluation": {"evaluation_id": "checked_room_procedure"},
         "step_ref": {"step_id": "review_measurements"}},
        {"evaluation": {"evaluation_id": "checked_supply_procedure"},
         "step_ref": {"step_id": "check_available_sources"}},
    ]
    messages = (Message(role="user", content=json.dumps({"payload_scope": {"sop_steps": steps}})),)
    assert procedure_citation_choices(messages) == [
        {"evaluation_id": "checked_room_procedure", "step_id": "review_measurements"},
        {"evaluation_id": "checked_supply_procedure", "step_id": "check_available_sources"},
    ]


def test_source_scope_adds_shared_supply_rooms_without_controls_or_other_branches():
    from incident_platform.buildings.reports.reading_map import ReadingMap, ReadingPath

    def path(point, room, equipment=()):
        return ReadingPath(point=point, entity_id=point, room_id=room,
                           equipment_ids=equipment, relation_ids=())

    paths = (
        path("first_temperature", "first_room"),
        path("first_reference", "first_room"),
        path("first_airflow", "first_room", ("first_outlet", "shared_handler")),
        path("second_airflow", "second_room", ("second_outlet", "shared_handler")),
        path("second_temperature", "second_room"),
        path("other_airflow", "other_room", ("other_outlet", "other_handler")),
        path("fan_override", "first_room", ("shared_handler",)),
    )
    physical = frozenset(p.point for p in paths if p.point != "fan_override")
    scope = ReadingMap(paths, frozenset({"first_room", "second_room", "other_room"}),
                       physical).for_analysis_report(("first_temperature",))
    assert {p.point for p in scope.paths} == {
        "first_temperature", "first_reference", "first_airflow", "second_airflow", "second_temperature",
    }


def test_component_queries_locate_only_upstream_equipment_from_checked_measurement_paths():
    from test_digital_twin_context import _environment

    from incident_platform.buildings.analysis.environment_setup import building_component_queries

    base = _environment().query
    context = SimpleNamespace(paths=(
        SimpleNamespace(equipment_ids=("outlet_a", "handler", "fan")),
        SimpleNamespace(equipment_ids=("outlet_b", "handler", "fan")),
        SimpleNamespace(equipment_ids=()),
    ))
    queries = building_component_queries(base, context)
    assert {q.target_entity_id for q in queries.values()} == {"handler", "fan"}
    assert all(q.kind == "location" and q.relation_types == ("contains", "located_in") for q in queries.values())
    assert all(q.map_ref == base.map_ref and q.state == base.state and q.as_of == base.as_of for q in queries.values())
    assert len({q.query_id for q in queries.values()}) == len(queries)
