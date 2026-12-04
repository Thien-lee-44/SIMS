"""Keep saved incident lists inside the signed-in demo workspace."""

import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from incident_platform.buildings.simulation.demo_catalog import load_demo_catalog
from incident_platform.buildings.simulation.demo_view import (
    DemoSettings,
    create_demo_view,
)
from incident_platform.common.content_hash import hash_bytes

pytestmark = pytest.mark.asyncio

_CATALOG = Path(__file__).resolve().parents[2] / "simulation/building_catalog.json"
_ADDRESS = "http://127.0.0.1:8088"
_HEADERS = {"Authorization": "Bearer viewer_key", "Origin": _ADDRESS}
_ROUTE = "/simulation/incidents"


class SavedAnalyses:
    def __init__(self, rows):
        self.rows = rows
        self.requests = []

    async def recent_incidents(self, allowed, profiles, **query):
        self.requests.append((allowed, profiles, query))
        return self.rows


def app_with_records(tmp_path):
    catalog = load_demo_catalog(_CATALOG)
    profile = str(catalog.list_profiles()[0]["id"])
    run = SimpleNamespace(
        run_id="saved_building", source=SimpleNamespace(building_id=profile),
        model_checksum=hash_bytes(b"model"), signal_map_checksum=hash_bytes(b"signals"),
    )
    (tmp_path / "runs").mkdir()
    marker = tmp_path / "runs/saved_building.json"
    marker.write_text(json.dumps({
        "run_id": run.run_id, "building_id": profile,
        "model_checksum": run.model_checksum, "signal_map_checksum": run.signal_map_checksum,
    }))
    app = create_demo_view(catalog, DemoSettings(_ADDRESS, "unused", tmp_path, 10),
                           tmp_path, 8088, "viewer_key")
    records = SavedAnalyses((
        ("saved_incident", run, "2026-01-01T00:00:00+00:00", 2),
        ("earlier_incident", run, "2025-12-31T00:00:00+00:00", 0),
    ))
    app.state.building_analysis = records
    return app, records, run, marker


async def test_list_checks_access_before_reading_records(tmp_path):
    app, records, _, _ = app_with_records(tmp_path)
    async with httpx.AsyncClient(base_url=_ADDRESS,
                                transport=httpx.ASGITransport(app, client=("127.0.0.1", 5000))) as client:
        assert (await client.get(_ROUTE)).status_code == 403
        assert (await client.get(_ROUTE, headers={**_HEADERS, "Authorization": "Bearer wrong_key"})).status_code == 403
        assert not records.requests
        assert (await client.get(_ROUTE + "?limit=51", headers=_HEADERS)).status_code == 422
        assert not records.requests


async def test_list_pages_and_filters_with_checked_workspace_runs(tmp_path):
    app, records, run, _ = app_with_records(tmp_path)
    async with httpx.AsyncClient(base_url=_ADDRESS,
                                transport=httpx.ASGITransport(app, client=("127.0.0.1", 5000))) as client:
        response = await client.get(_ROUTE, headers=_HEADERS, params={
            "limit": 1, "offset": 2, "search": " saved ", "building_id": run.source.building_id,
            "analysed_only": True,
        })
    assert response.status_code == 200
    body = response.json()
    assert body["has_more"] and body["offset"] == 2
    assert body["items"] == [{
        "incident_id": "saved_incident", "building_id": run.source.building_id,
        "building_run_id": run.run_id, "latest_report_at": "2026-01-01T00:00:00+00:00", "attempt_count": 2,
    }]
    assert records.requests == [(("saved_building",), (run.source.building_id,),
                                 {"limit": 2, "offset": 2, "search": "saved", "analysed_only": True, "related_run_id": "", "incident_id": ""})]


@pytest.mark.parametrize("change", ["checksum", "missing"])
async def test_list_rejects_a_run_from_another_workspace(tmp_path, change):
    app, records, _, marker = app_with_records(tmp_path)
    records.rows = records.rows[:1]
    if change == "missing":
        marker.unlink()
    else:
        content = json.loads(marker.read_text())
        content["model_checksum"] = hash_bytes(b"another model")
        marker.write_text(json.dumps(content))
    async with httpx.AsyncClient(base_url=_ADDRESS,
                                transport=httpx.ASGITransport(app, client=("127.0.0.1", 5000))) as client:
        response = await client.get(_ROUTE, headers=_HEADERS)
    assert response.status_code == 409
    assert "items" not in response.json()


async def test_unknown_building_passes_no_allowed_profiles(tmp_path):
    app, records, _, _ = app_with_records(tmp_path)
    records.rows = ()
    async with httpx.AsyncClient(base_url=_ADDRESS,
                                transport=httpx.ASGITransport(app, client=("127.0.0.1", 5000))) as client:
        response = await client.get(_ROUTE, params={"building_id": "other_building"}, headers=_HEADERS)
    assert response.status_code == 200 and response.json()["items"] == []
    assert records.requests[0][1] == ()


async def test_session_confirmation_does_not_require_or_read_records():
    from fastapi import FastAPI
    from incident_platform.operator_read import OperatorRecords, create_operator_router

    app = FastAPI()
    app.include_router(create_operator_router(OperatorRecords(None, None), "viewer_key",
                                               authority="127.0.0.1:8088"))
    async with httpx.AsyncClient(base_url=_ADDRESS,
                                transport=httpx.ASGITransport(app, client=("127.0.0.1", 5000))) as client:
        assert (await client.get("/internal/operator/session")).status_code == 403
        response = await client.get("/internal/operator/session", headers=_HEADERS)
        assert response.status_code == 200 and response.json() == {"authenticated": True}
        assert response.headers["cache-control"] == "no-store"
        assert (await client.get("/internal/operator/session",
                                 headers={**_HEADERS, "Host": "other.example"})).status_code == 403


@pytest.mark.parametrize("resource", ["analysis/saved_incident", "analysis/saved_incident/saved_execution"])
async def test_unreadable_saved_analysis_reports_conflict_without_returning_data(tmp_path, resource):
    from pydantic import ValidationError

    app, records, run, _ = app_with_records(tmp_path)

    async def read_run(_incident_id):
        return run

    async def invalid_analysis(*_args):
        raise ValidationError.from_exception_data(
            "SavedRun", [{"type": "missing", "loc": ("profile",), "input": {}}],
        )

    records.read_building_run = read_run
    records.attempts = invalid_analysis
    records.attempt = invalid_analysis
    async with httpx.AsyncClient(base_url=_ADDRESS,
                                transport=httpx.ASGITransport(app, client=("127.0.0.1", 5000))) as client:
        response = await client.get("/simulation/" + resource, headers=_HEADERS)
    assert response.status_code == 409
    assert "could not be validated" in response.json()["detail"]
    assert "attempts" not in response.json()


async def test_exact_navigation_keeps_run_and_incident_inside_workspace_scope(tmp_path):
    app, records, run, _ = app_with_records(tmp_path)
    async with httpx.AsyncClient(base_url=_ADDRESS,
                                transport=httpx.ASGITransport(app, client=("127.0.0.1", 5000))) as client:
        response = await client.get(_ROUTE, headers=_HEADERS, params={
            "run_id": "saved_building", "incident_id": "saved_incident", "analysed_only": True,
        })
    assert response.status_code == 200
    allowed, profiles, query = records.requests[0]
    assert allowed == ("saved_building",) and run.source.building_id in profiles
    assert query["related_run_id"] == "saved_building"
    assert query["incident_id"] == "saved_incident"


@pytest.mark.parametrize("configured", [False, True])
async def test_optional_benchmark_capability_keeps_access_guard(tmp_path, configured):
    from fastapi import FastAPI
    from incident_platform.operator_read import OperatorRecords, create_operator_router
    app = FastAPI()
    app.include_router(create_operator_router(OperatorRecords(None, tmp_path / "reviews.ndjson" if configured else None),
                                               "viewer_key", authority="127.0.0.1:8088"))
    async with httpx.AsyncClient(base_url=_ADDRESS,
                                transport=httpx.ASGITransport(app, client=("127.0.0.1", 5000))) as client:
        assert (await client.get("/internal/operator/capabilities")).status_code == 403
        response = await client.get("/internal/operator/capabilities", headers=_HEADERS)
        assert response.json() == {"benchmark_results": configured, "logs": False}
        assert response.headers["cache-control"] == "no-store"


async def test_exact_log_link_passes_identity_and_scope_without_aliasing():
    from fastapi import FastAPI
    from incident_platform.operator_read import OperatorRecords, create_operator_router
    class Reader:
        async def read_json_lines(self, **query):
            self.query = query
            return ()
    reader = Reader()
    app = FastAPI()
    app.include_router(create_operator_router(OperatorRecords(reader, None), "viewer_key", authority="127.0.0.1:8088"))
    async with httpx.AsyncClient(base_url=_ADDRESS,
                                transport=httpx.ASGITransport(app, client=("127.0.0.1", 5000))) as client:
        response = await client.get("/internal/operator/logs", headers=_HEADERS, params={
            "event_id": "chosen_event", "run_id": "building_run", "incident_id": "separate_incident",
        })
    assert response.status_code == 200
    assert reader.query["event_id"] == "chosen_event"
    assert reader.query["run_id"] == "building_run"
    assert reader.query["incident_id"] == "separate_incident"


async def test_read_only_archive_requires_explicit_folder_and_matching_run_marker(tmp_path):
    from incident_platform.buildings.simulation.demo_view import check_saved_run_scope
    _app, _records, run, marker = app_with_records(tmp_path)
    archive = tmp_path / "archive"
    (archive / "runs").mkdir(parents=True)
    marker.rename(archive / "runs" / marker.name)
    settings = DemoSettings(_ADDRESS, "unused", tmp_path, 10, saved_work_folders=(archive,))
    with pytest.raises(ValueError):
        check_saved_run_scope(settings, run)
    assert check_saved_run_scope(settings, run, include_archives=True) == archive
    with pytest.raises(ValueError):
        check_saved_run_scope(DemoSettings(_ADDRESS, "unused", tmp_path, 10), run, include_archives=True)
    archived = archive / "runs" / marker.name
    original = json.loads(archived.read_text())
    archived.write_text(json.dumps({**original, "signal_map_checksum": hash_bytes(b"wrong map")}))
    with pytest.raises(ValueError):
        check_saved_run_scope(settings, run, include_archives=True)


async def test_exact_archive_analysis_is_readable_but_cannot_start_analysis(tmp_path):
    app, records, run, marker = app_with_records(tmp_path)
    archive = tmp_path / "archive"
    (archive / "runs").mkdir(parents=True)
    marker.rename(archive / "runs" / marker.name)
    app = create_demo_view(load_demo_catalog(_CATALOG),
        DemoSettings(_ADDRESS, "unused", tmp_path, 10, saved_work_folders=(archive,)), tmp_path, 8088, "viewer_key")
    async def read_run(_incident_id):
        return run
    async def attempt(incident_id, execution_id):
        return SimpleNamespace(model_dump=lambda **_: {"incident_id": incident_id, "execution_id": execution_id})
    records.read_building_run = read_run
    records.attempt = attempt
    app.state.building_analysis = records
    async with httpx.AsyncClient(base_url=_ADDRESS, transport=httpx.ASGITransport(app, client=("127.0.0.1", 5000))) as client:
        route = "/simulation/analysis/saved_incident/saved_execution"
        assert (await client.get(route)).status_code == 403
        response = await client.get(route, headers=_HEADERS)
        assert response.status_code == 200
        assert response.json() == {"incident_id": "saved_incident", "execution_id": "saved_execution"}
        assert (await client.post("/simulation/analyze", headers=_HEADERS,
            json={"incident_id": "saved_incident", "configuration": "B3"})).status_code == 404
