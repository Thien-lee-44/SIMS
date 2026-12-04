from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from incident_platform.buildings.analysis.building_analysis import (
    ANALYSIS_SERVICE_ID,
    AdaptiveBuildingAnalysis,
    BuildingAnalysisAttempt,
    BuildingAnalysisError,
    BuildingAnalysisInstallation,
    BuildingAnalysisService,
    FixedBuildingAnalysis,
)
from incident_platform.buildings.analysis.measurement_search import (
    MeasurementSearch,
    PossibleRun,
    ReadingChoice,
    SearchMethod,
    SearchSettings,
)
from incident_platform.buildings.analysis.source_readings import SourceReadingPlan
from incident_platform.buildings.design.scene import BuildingSource
from incident_platform.buildings.reports.incident_context import (
    ReportBuildingContext,
    SourceState,
    TimedReading,
)
from incident_platform.buildings.reports.reading_map import ReadingPath
from incident_platform.buildings.simulation.observations import (
    BuildingRun,
    PointReading,
    ReadingKind,
)
from incident_platform.buildings.simulation.signal_map import TEMPERATURE_UNIT
from incident_platform.common.content_hash import hash_bytes
from incident_platform.contracts.artifact_references import JSON_FORMAT_RFC8785, SHA256_ALGORITHM
from incident_platform.contracts.baselines import B1, B3, B4
from incident_platform.digital_twin.query_model import MapIdentity
from incident_platform.output.acceptance import ACCEPTANCE_FAILED
from incident_platform.output.final_decision import DecisionViolation


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("configuration", "build_runner", "start_method"),
    [(B3, FixedBuildingAnalysis, "start"), (B4, AdaptiveBuildingAnalysis, "create")],
)
async def test_runs_the_selected_workflow_after_checking_the_same_report(
    monkeypatch, configuration, build_runner, start_method,
):
    report, building = object(), object()
    basis = SimpleNamespace(run_id="office_run", incident_id="office_incident", state_version=0)
    problem = DecisionViolation(code="CHECK_FAILED", loc=(), message="The reply did not pass its checks.")
    call_order = []

    async def check_sources(current_report, current_building):
        assert (current_report, current_building) == (report, building)
        call_order.append("check_sources")

    async def start(*args):
        assert args[1:3] == (basis.run_id, basis.incident_id)
        call_order.append("start")
        return SimpleNamespace(execution=SimpleNamespace(
            initial_basis=basis, service_id=ANALYSIS_SERVICE_ID,
        ))

    async def run(execution_id):
        assert execution_id == inputs[0].execution_id
        call_order.append("run")
        header = SimpleNamespace(execution_id=execution_id, initial_basis=basis, trace_id=inputs[0].trace_id)
        acceptance = SimpleNamespace(
            observation=SimpleNamespace(output=None), outcome=ACCEPTANCE_FAILED, violations=(problem,),
        )
        completion = SimpleNamespace(acceptance=acceptance)
        history = SimpleNamespace(execution=header, completion=completion, basis=basis, admissions=(),
                                  provider_calls=0, events=(), stopped=True)
        if configuration == B3:
            return history
        history.completion = SimpleNamespace(completed=completion)
        return SimpleNamespace(run_status=SimpleNamespace(execution=header, history=history),
                               assessed=None, policy=None, disposition=ACCEPTANCE_FAILED)

    inputs = []
    backend = SimpleNamespace(**{start_method: start}, run=run)

    def make_runner(current_input):
        inputs.append(current_input)
        return backend

    other_configuration = B4 if configuration == B3 else B3
    other_runner = Mock()
    installation = BuildingAnalysisInstallation(check_sources, {
        configuration: build_runner(make_runner),
        other_configuration: other_runner,
    })
    service = BuildingAnalysisService(Mock(), installation)
    monkeypatch.setattr(service, "_read_current_report", AsyncMock(return_value=(basis, report, building)))

    result = await service.analyze_current(basis.incident_id, configuration)

    assert result.configuration == configuration
    assert result.problems == (problem.model_dump(mode="json"),)
    assert result.outcome == ACCEPTANCE_FAILED
    assert call_order == ["check_sources", "start", "run"]
    assert (inputs[0].basis, inputs[0].report, inputs[0].building) == (basis, report, building)
    other_runner.run.assert_not_called()


@pytest.mark.asyncio
async def test_rejects_a_configuration_that_the_app_did_not_install():
    check_sources = AsyncMock()
    service = BuildingAnalysisService(Mock(), BuildingAnalysisInstallation(check_sources, {}))
    with pytest.raises(BuildingAnalysisError, match="Choose a configuration installed"):
        await service.analyze_current("office_incident", B1)
    check_sources.assert_not_awaited()


@pytest.mark.parametrize("configurations", [(), (B3,), (B4,), (B3, B4)])
def test_demo_command_receives_configurations_from_its_setup(monkeypatch, configurations, tmp_path):
    monkeypatch.chdir(tmp_path)
    from sys import modules

    from incident_platform.buildings import __main__ as command
    from incident_platform.buildings.simulation import demo_view

    database_url = "postgresql+asyncpg://example/building_test"
    monkeypatch.setenv("BUILDING_TEST_DATABASE_URL", database_url)
    start = Mock()
    monkeypatch.setattr(demo_view, "serve_demo", start)
    options = [
        "serve-demo", "catalog.json", "work", "web",
        "--address", "http://127.0.0.1:5000", "--database-env", "BUILDING_TEST_DATABASE_URL",
        "--collect-every", "1",
    ]
    if configurations:
        installation = BuildingAnalysisInstallation(
            AsyncMock(), {configuration: Mock() for configuration in configurations},
        )
        build = Mock(return_value=installation)
        monkeypatch.setitem(modules, "building_test_setup", SimpleNamespace(build_analysis_installation=build))
        options.extend(["--analysis-setup", "building_test_setup"])
    else:
        installation = None
    assert command.main(options) == 0
    assert start.call_args.kwargs["installation"] is installation
    if configurations:
        build.assert_called_once_with(database_url=database_url)
        assert tuple(installation.runners) == configurations



@pytest.mark.asyncio
async def test_source_check_uses_the_saved_report_and_can_be_read_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    incident_id = "office_incident"
    report_id = "warm_office_report"
    room_id = "east_office"
    point_id = "east_thermometer_reading"
    entity_id = "east_thermometer"
    building_run_id = "office_simulation_run"
    source = "weak_cooling"
    checksum = hash_bytes(b"building")
    when = datetime(2026, 1, 1, tzinfo=UTC)
    noted = when.isoformat()
    basis = SimpleNamespace(run_id=incident_id, incident_id=incident_id, state_version=1)
    building = ReportBuildingContext(
        run=BuildingRun(
            run_id=building_run_id, source_id="office_simulation", origin=noted,
            source=BuildingSource(
                building_id=room_id, design_revision=1, building_hash=checksum,
                map_ref=MapIdentity(
                    map_id=room_id, map_revision="office_design", value=checksum,
                    hash_algorithm=SHA256_ALGORITHM, json_format=JSON_FORMAT_RFC8785,
                    hash_fields="building_map",
                ),
            ),
            signal_map_checksum=checksum, model_checksum=checksum,
            step_seconds=10, collect_every_seconds=1,
        ),
        report_received_at=noted, intake_received_at=noted,
        read_at=(when + timedelta(seconds=10)).isoformat(), through_simulation_second=0,
        source_state=SourceState.CURRENT, source_end=None,
        paths=(ReadingPath(
            point=point_id, entity_id=entity_id, room_id=room_id, equipment_ids=(),
            relation_ids=("reads_east_office",),
        ),),
        equipment_outside_rooms=(), latest=(),
        history=(TimedReading(
            simulation_second=0, simulated_observed_at=noted, received_at=noted,
            reading=PointReading(
                entity_id=entity_id, point=point_id, kind=ReadingKind.TEMPERATURE,
                unit=TEMPERATURE_UNIT, value=300.0,
            ),
        ),),
    )
    report = SimpleNamespace(
        record=SimpleNamespace(evidence_id=report_id, received_at=building.report_received_at),
        delivery=SimpleNamespace(sequence=1),
    )
    choice = ReadingChoice("office_temperature", 0, (point_id,), (299.0,))
    later = ReadingChoice("later_office_temperature", 10, (point_id,), (299.0,))
    search = MeasurementSearch(
        (choice, later),
        (
            PossibleRun(source, (300.0, 300.0), (frozenset({room_id}),)),
            PossibleRun("normal_cooling", (295.0, 295.0), (frozenset({"west_office"}),)),
        ),
        SearchSettings(1, 10, 0.35, 0.02, 0.001, first_read_name=choice.name),
    )
    checker = Mock()
    checker.find_source.return_value = source
    plan = SourceReadingPlan(
        search, SearchMethod.FIXED_ORDER, 0, building_run_id, report_id,
        checksum, checksum, {choice: None, later: 295.0}, checker,
        lambda _, points: points[0].value,
    )

    async def run(inputs):
        assert inputs.source_assessment is None or inputs.source_assessment.source == source
        return BuildingAnalysisAttempt(
            configuration=B3, execution_id=inputs.execution_id, incident_id=incident_id,
            trace_id=inputs.trace_id, started_from_state=basis.state_version,
            last_saved_state=basis.state_version, roles_started=0, model_calls=0,
            status="completed", outcome=None, answer=None, problems=(),
        )

    store = Mock()
    store.state_at = AsyncMock(return_value=SimpleNamespace(
        run_id=incident_id, evidence_refs=(SimpleNamespace(evidence_id=report_id),),
    ))
    store.evidence_many = AsyncMock(return_value=(report,))
    saved_checks = AsyncMock()
    load_plan = AsyncMock(return_value=plan)
    installation = BuildingAnalysisInstallation(AsyncMock(), {B3: SimpleNamespace(run=run)}, load_plan)
    service = BuildingAnalysisService(store, installation, saved_checks)
    monkeypatch.setattr(
        service, "_read_current_report", AsyncMock(return_value=(basis, report, building)),
    )
    monkeypatch.setattr(service._readings, "read_context", AsyncMock(
        return_value=building.model_dump(mode="json")
    ))

    result = await service.analyze_current(incident_id, B3)

    checked = result.source_assessment
    assert checked is not None
    assert (checked.source, checked.reading_order, checked.recovered_reads) == (
        source, (choice.name,), (choice.name,),
    )
    assert checked.reads == 1
    assert set(checked.rooms_to_watch) == {room_id, "west_office"}
    checker.find_source.assert_called_once_with((choice,), {choice: 300.0}, 0.35)
    saved = saved_checks.save.call_args.args[0]
    assert (saved.incident_id, saved.report_id, saved.building_run_id) == (
        incident_id, report_id, building_run_id,
    )
    saved_checks.read.return_value = saved
    assert await service._read_source_assessment(
        result.model_copy(update={"source_assessment": None}), basis,
    ) == result
    store.state_at.assert_awaited_once_with(basis)
    checker.find_source.assert_called_once()

    saved_checks.read.return_value = saved.model_copy(update={"report_id": "later_report"})
    with pytest.raises(BuildingAnalysisError, match="saved for this incident"):
        await service._read_source_assessment(result, basis)

    load_plan.return_value = replace(plan, returned_values={choice: 295.0})
    assert (await service.analyze_current(incident_id, B3)).source_assessment is None
    saved_checks.save.assert_awaited_once()
    checker.find_source.assert_called_once()



def test_unsupported_proposal_fails_without_changing_saved_response():
    from incident_platform.agents.role_ids import ROLE_PLANNING
    from incident_platform.buildings.analysis.building_analysis import _fixed_attempt
    from incident_platform.state.change_error_codes import UNSUPPORTED_TRANSITION_RULES
    from incident_platform.state.transition import OPEN_INCIDENT_CHANGE_RULE

    basis = SimpleNamespace(incident_id="incident", state_version=2)
    proposal = SimpleNamespace(delta=SimpleNamespace(change_rule="uninstalled_rule"))
    response = SimpleNamespace(proposals=(proposal,))
    reservation = SimpleNamespace(request=SimpleNamespace(context=SimpleNamespace(role=ROLE_PLANNING)))
    history = SimpleNamespace(
        completion=None, reservation=reservation, consumption=None, response=lambda: response,
        execution=SimpleNamespace(execution_id="execution", initial_basis=basis, trace_id="trace"),
        basis=basis, admissions=(object(),), provider_calls=1, events=(),
    )
    attempt = _fixed_attempt(history)
    assert attempt.status == "failed" and attempt.answer is None
    assert attempt.problems[0]["code"] == UNSUPPORTED_TRANSITION_RULES
    assert attempt.problems[0]["loc"] == ("proposals", 0, "delta", "change_rule")
    assert proposal.delta.change_rule == "uninstalled_rule"
    proposal.delta.change_rule = OPEN_INCIDENT_CHANGE_RULE
    assert _fixed_attempt(history).problems == ()
    proposal.delta.change_rule = "uninstalled_rule"
    history.consumption = object()
    assert _fixed_attempt(history).problems == ()


@pytest.mark.asyncio
async def test_rejected_state_change_reports_saved_execution_instead_of_unhandled_error():
    from incident_platform.contracts.errors import ContractViolation
    from incident_platform.state.change_error_codes import UNSUPPORTED_TRANSITION_RULES
    from incident_platform.state.transition import StateTransitionError

    basis = SimpleNamespace(run_id="run", incident_id="incident", state_version=2)
    inputs = SimpleNamespace(basis=basis, execution_id="execution")
    error = StateTransitionError((ContractViolation(
        UNSUPPORTED_TRANSITION_RULES, ("change_rule",), "Unsupported transition rule."
    ),))
    runner = SimpleNamespace(run=AsyncMock(side_effect=error))
    service = BuildingAnalysisService(Mock(), None)
    with pytest.raises(BuildingAnalysisError) as raised:
        await service._run_analysis(inputs, B3, runner, None)
    assert raised.value.execution_id == "execution"
    assert raised.value.__cause__ is error

def test_failed_source_tool_is_reported_without_changing_its_saved_event():
    from incident_platform.buildings.analysis.building_analysis import _fixed_attempt
    from incident_platform.persistence.roles.role_tool_records import SourceToolObserved

    observed = SourceToolObserved(
        kind="source_tool_observed", call_id="source_call", action_id="source_action",
        status="error", handler_invoked=True, error_code="OPERATION_ERROR",
        result=None, events=(),
    )
    basis = SimpleNamespace(incident_id="incident", state_version=2)
    history = SimpleNamespace(
        completion=None, reservation=None, consumption=None,
        execution=SimpleNamespace(execution_id="execution", initial_basis=basis, trace_id="trace"),
        basis=basis, admissions=(object(),), provider_calls=3,
        events=(SimpleNamespace(observation=observed),),
    )
    attempt = _fixed_attempt(history)
    assert attempt.status == "failed" and attempt.model_calls == 3
    assert attempt.problems[0]["code"] == "OPERATION_ERROR"
    assert attempt.problems[0]["loc"] == ("source_tool", "source_action")
    assert history.events[0].observation is observed
    history.events = (SimpleNamespace(observation=object()),)
    assert _fixed_attempt(history).status == "started"

def test_empty_planning_payload_remains_readable_as_failed():
    from incident_platform.agents.source_role_response import CommonRoleResponse
    from incident_platform.persistence.errors import SAVED_PLANNING_INPUT_REQUIRED
    from incident_platform.persistence.roles.five_role_records import FiveRoleCallReserved
    from incident_platform.state.binding import bind_incident_state
    from test_digital_twin_context import _environment

    basis = bind_incident_state(_environment().sources.state)
    response = CommonRoleResponse.model_validate({
        "schema_id": "role_reply_with_source_ids", "role_id": "planning",
        "role_profile": "fixed_roles_with_source_tools", "basis": basis.model_dump(),
        "reason": "The available sources do not support a proposed action.",
        "proposals": [], "payload": None, "claim_checks": [],
    })
    reservation = FiveRoleCallReserved.model_construct(
        request=SimpleNamespace(context=SimpleNamespace(role="planning")),
    )
    history = SimpleNamespace(completion=None, reservation=reservation,
        response=lambda: response, consumption=object())
    from incident_platform.buildings.analysis.building_analysis import _saved_payload_problems
    problems = _saved_payload_problems(history)
    assert problems == ({
        "code": SAVED_PLANNING_INPUT_REQUIRED, "loc": ("payload",),
        "message": "The saved planning response has no structured final result.",
    },)
    assert response.payload is None


@pytest.mark.parametrize("raw, code", [
    ('{"payload":{"assessment":{"claims":[{"statement":"unclosed"}]}}', "INVALID_JSON"),
    ('{"role_id":"planning","role_id":"planning"}', "DUPLICATE_JSON_KEY"),
])
def test_invalid_planning_json_remains_readable_as_failed(raw, code):
    from incident_platform.agents.source_role_response import load_source_role_response
    from incident_platform.buildings.analysis.building_analysis import _saved_payload_problems

    history = SimpleNamespace(
        completion=None,
        reservation=SimpleNamespace(request=SimpleNamespace(context=SimpleNamespace(role="planning"))),
        response=lambda: load_source_role_response(raw),
    )
    assert _saved_payload_problems(history) == ({
        "code": code, "loc": ("response",),
        "message": "The saved model response is not valid JSON.",
    },)


@pytest.mark.parametrize("role", ["situation_assessment", "evidence_checking", "sop_context_retrieval"])
@pytest.mark.parametrize("raw, code", [
    ('{"unclosed":', "INVALID_JSON"),
    ('{"role_id":"situation_assessment"}', "MODEL_ROLE_RESPONSE_INVALID"),
])
def test_invalid_early_role_response_is_failed_instead_of_started(role, raw, code):
    from incident_platform.agents.source_role_response import load_source_role_response
    from incident_platform.buildings.analysis.building_analysis import _fixed_attempt

    basis = SimpleNamespace(incident_id="incident", state_version=2)
    history = SimpleNamespace(
        completion=None, consumption=None,
        reservation=SimpleNamespace(request=SimpleNamespace(context=SimpleNamespace(role=role))),
        response=lambda: load_source_role_response(raw),
        execution=SimpleNamespace(execution_id="execution", initial_basis=basis, trace_id="trace"),
        basis=basis, admissions=(object(),), provider_calls=1,
        events=(SimpleNamespace(observation=object()),),
    )
    attempt = _fixed_attempt(history)
    assert attempt.status == "failed"
    assert attempt.model_response is None and attempt.answer is None
    assert attempt.problems[0]["code"] == code


def test_wrong_role_reply_is_failed_but_unfinished_call_remains_started():
    from incident_platform.buildings.analysis.building_analysis import _saved_payload_problems
    from incident_platform.persistence.errors import ROLE_HISTORY_INVALID, PersistenceError

    def wrong_role():
        raise PersistenceError(ROLE_HISTORY_INVALID, "Wrong response role.")
    history = SimpleNamespace(
        completion=None, reservation=object(), response=wrong_role,
        result=SimpleNamespace(result=SimpleNamespace(status="completed", tool_requests=())),
    )
    assert _saved_payload_problems(history)[0]["code"] == "MODEL_ROLE_RESPONSE_INVALID"
    history.result = None
    assert _saved_payload_problems(history) == ()


@pytest.mark.parametrize("status, code, provider_code", [
    ("rejected", "INVALID_ADAPTER_RESPONSE", "incomplete_max_output_tokens"),
    ("timeout", "CALL_TIMEOUT", None),
    ("error", "PROVIDER_ERROR", None),
])
def test_unsuccessful_model_call_is_failed_without_changing_saved_result(status, code, provider_code):
    from incident_platform.buildings.analysis.building_analysis import _fixed_attempt
    from incident_platform.persistence.roles.role_tool_records import ToolCallObserved

    result = SimpleNamespace(
        context=SimpleNamespace(role="situation_assessment"), status=status, call_id="model_call",
        error=SimpleNamespace(code=code, provider_code=provider_code),
    )
    observed = ToolCallObserved.model_construct(kind="call_observed", result=result, events=())
    basis = SimpleNamespace(incident_id="incident", state_version=2)
    history = SimpleNamespace(
        completion=None, reservation=None, consumption=None,
        execution=SimpleNamespace(execution_id="execution", initial_basis=basis, trace_id="trace"),
        basis=basis, admissions=(object(),), provider_calls=1,
        events=(SimpleNamespace(observation=observed),),
    )
    attempt = _fixed_attempt(history)
    assert attempt.status == "failed" and attempt.answer is None
    assert attempt.problems[0]["code"] == code
    assert attempt.problems[0]["provider_code"] == provider_code
    assert observed.result is result
    history.events = (SimpleNamespace(observation=object()),)
    assert _fixed_attempt(history).status == "started"


def test_saved_planning_citation_error_is_reported_without_changing_response(monkeypatch):
    from incident_platform.agents.source_role_response import CommonRoleResponse
    from incident_platform.buildings.analysis import building_analysis
    from incident_platform.persistence.roles.five_role_records import FiveRoleCallReserved

    payload = object()
    response = CommonRoleResponse.model_construct(payload=payload)
    reservation = FiveRoleCallReserved.model_construct(
        request=SimpleNamespace(context=SimpleNamespace(role="planning")), payload_scope=object(),
    )
    history = SimpleNamespace(completion=None, reservation=reservation, response=lambda: response)
    def unavailable_citation(actual, scope):
        assert actual is payload and scope is reservation.payload_scope
        raise ValueError("semantic payload selects an unavailable source identity")
    monkeypatch.setattr(building_analysis, "bind_semantic_payload", unavailable_citation)
    problems = building_analysis._saved_payload_problems(history)
    assert problems[0]["code"] == "MODEL_ROLE_RESPONSE_INVALID"
    assert problems[0]["loc"] == ("payload",)
    assert response.payload is payload
