"""Run the declared paired schedule and continue unfinished slots without selecting replies."""

from __future__ import annotations

import importlib.metadata
import platform
import sys
import time
import uuid
from collections import defaultdict
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import BinaryIO, Self

from .common import (
    JsonObject,
    Redactor,
    append_jsonl,
    json_hash,
    load_json,
    project_hash,
    read_jsonl,
    recover_incomplete_tail,
    sha256_file,
    utc_now,
    write_gzip_json,
    write_json,
    write_jsonl,
)
from .engine import Context, ModelClient, run_case
from .provider import ChatProvider
from .resources import ResourceSample, folder_bytes
from .responses_provider import ResponsesProvider
from .settings import ProviderSettings, load_provider, settings_hash
from .spending import SpendBook
from .study_selection import build_study_schedule, selected_cases

FINISHED_STATUSES = {"completed", "invalid_decision", "api_error", "time_limit", "tool_limit"}


def runtime_info() -> JsonObject:
    import psutil

    packages: dict[str, str | None] = {}
    for name in (
        "numpy",
        "matplotlib",
        "rdflib",
        "onnxruntime",
        "tokenizers",
        "pydantic",
        "rfc8785",
        "psutil",
    ):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "python": platform.python_version(),
        "system": platform.system(),
        "os_release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "packages": packages,
        "logical_cpus": psutil.cpu_count(),
        "physical_cpus": psutil.cpu_count(logical=False),
        "system_memory_bytes": psutil.virtual_memory().total,
    }


def select_smoke(cases: list[JsonObject], limit: int) -> list[JsonObject]:
    cells: dict[str, dict[int, list[JsonObject]]] = defaultdict(lambda: defaultdict(list))
    for case in sorted(cases, key=lambda c: c["case_id"]):
        cells[case["group"]][int(case.get("room_count", 0))].append(case)
    if limit < len(cells) or limit > len(cases) or limit % len(cells):
        raise ValueError(
            "Smoke size must be a multiple of six between 6 and the calibration case count"
        )
    chosen: list[JsonObject] = []
    while len(chosen) < limit:
        for scale in sorted({scale for group in cells.values() for scale in group}):
            for group in sorted(cells):
                if cells[group][scale] and len(chosen) < limit:
                    chosen.append(cells[group][scale].pop(0))
    return chosen


def _fingerprint(root: Path, config: JsonObject, provider: ProviderSettings) -> str:
    return json_hash(
        {"settings": settings_hash(config, provider, project_hash(root)), "runtime": runtime_info()}
    )


def save_data_check(root: Path) -> JsonObject:
    from .dataset import validate_data

    result = validate_data(root)
    record = {"checked_at": utc_now(), "source_hash": project_hash(root), **result}
    write_json(root / ".state" / "data_check.json", record)
    return record


def prepare(root: Path) -> JsonObject:
    from .contexts import prepare_contexts

    started = time.monotonic()
    before = folder_bytes(root / "cache")
    with ResourceSample() as resource:
        result = prepare_contexts(root, root / "cache")
    if result.get("ok") is False:
        raise ValueError("Context preparation failed; inspect the preparation details")
    record = {
        "ok": True,
        "prepared_at": utc_now(),
        "wall_seconds": time.monotonic() - started,
        "source_hash": project_hash(root),
        "details": result,
        **resource.measured(),
        "cache_bytes_before": before,
        "cache_bytes_after": folder_bytes(root / "cache"),
        "incremental_update_seconds": None,
    }
    write_json(root / ".state" / "context_check.json", record)
    return record


def doctor(root: Path) -> JsonObject:
    info = runtime_info()
    issues = []
    provider = None
    try:
        provider = load_provider(root, require_key=False)
    except (ValueError, OSError) as exc:
        issues.append(str(exc))
    if sys.version_info[:2] != (3, 12):
        issues.append("This dependency lock and native SIMS source are checked with Python 3.12")
    missing = [name for name, version in info["packages"].items() if version is None]
    if missing:
        issues.append("Install dependencies from requirements.lock: " + ", ".join(missing))
    for rel in (
        "data/inputs/cases.jsonl",
        "data/inputs/sops.json",
        "data/answers/answers.jsonl",
        "configs/protocol.json",
    ):
        if not (root / rel).is_file():
            issues.append("Required package file not found: " + rel)
    return {
        "ok": not issues,
        "issues": issues,
        "runtime": info,
        "provider": provider.public() if provider else None,
        "api_key_set": bool(provider and provider.api_key),
        "api_calls": 0,
        "next_step": "prepare, validate, then check-api after setting API_KEY",
    }


def check_api(root: Path, config: JsonObject) -> JsonObject:
    state_dir = root / ".state"
    state_dir.mkdir(parents=True, exist_ok=True)
    with RunLock(state_dir):
        return _check_api_locked(root, config)


def _check_api_locked(root: Path, config: JsonObject) -> JsonObject:
    provider = load_provider(root, require_key=True)
    if provider.api_format != "responses":
        raise ValueError("Model API calls require the Responses provider and spending profile")
    budget = SpendBook(root, provider.api_key, provider)
    attempts: list[JsonObject] = []
    existing = root / ".state/api_check.json"
    if existing.is_file():
        previous: JsonObject = load_json(existing)
        if previous.get("ok") and previous.get("fingerprint") == _fingerprint(
            root, config, provider
        ):
            return previous
    budget.reserve("provider-check", provider.retries + 1)
    client = ResponsesProvider(
        provider, config["generation"], attempts.append, budget, "provider-check"
    )
    # The connection check uses one logical request, with the declared transient retries.
    completion = client.complete(
        [
            {"role": "system", "content": "Return a JSON object only."},
            {"role": "user", "content": 'Return exactly {"status":"ok"}.'},
        ],
        uuid.uuid4().hex,
    )
    from .common import parse_json

    response = parse_json(completion.text)
    if response != {"status": "ok"}:
        raise ValueError("The API did not return the requested JSON object")
    if not completion.model:
        raise ValueError(
            "The API did not report its model identity; the controlled comparison cannot start"
        )
    record = {
        "ok": True,
        "checked_at": utc_now(),
        "fingerprint": _fingerprint(root, config, provider),
        "requested_model": provider.model,
        "reported_model": completion.model,
        "immutable_provider_revision": None,
        "usage": completion.usage,
        "attempts": attempts,
        "engine_mode": "model_api",
    }
    write_json(root / ".state" / "api_check.json", record)
    budget.finish("provider-check")
    return record


def _ready(
    root: Path, config: JsonObject, provider: ProviderSettings, require_smoke: bool
) -> JsonObject:
    source_hash = project_hash(root)
    fingerprint = _fingerprint(root, config, provider)
    for filename in ("data_check.json", "context_check.json"):
        path = root / ".state" / filename
        if not path.is_file():
            raise ValueError(
                f"Run {'validate' if filename.startswith('data') else 'prepare'} before calling models"
            )
        record = load_json(path)
        if not record.get("ok") or record.get("source_hash") != source_hash:
            raise ValueError(
                "Package data or code changed; repeat prepare and validate before starting"
            )
    api_path = root / ".state" / "api_check.json"
    if not api_path.is_file():
        raise ValueError("Run check-api before starting a comparison")
    api: JsonObject = load_json(api_path)
    if (
        not api.get("ok")
        or api.get("fingerprint") != fingerprint
        or api.get("engine_mode") != "model_api"
    ):
        raise ValueError("Model, code, data or settings changed; repeat check-api")
    if require_smoke and config.get("readiness", {}).get("require_calibration", True):
        path = root / ".state" / "smoke_check.json"
        if not path.is_file():
            raise ValueError("Run smoke before the held-out evaluation")
        smoke = load_json(path)
        if not smoke.get("ok") or smoke.get("fingerprint") != fingerprint:
            raise ValueError(
                "The calibration flow check is missing or no longer matches these settings"
            )
    return api


def _estimated_cost(usage: JsonObject, pricing: JsonObject, model: str) -> float | None:
    if not usage.get("available") or pricing.get("model") != model:
        return None
    incoming, outgoing = usage.get("input_tokens"), usage.get("output_tokens")
    if incoming is None or outgoing is None:
        return None
    cached = min(usage.get("cached_input_tokens") or 0, incoming)
    return float(
        (
            (incoming - cached) * pricing["input_per_million"]
            + cached * pricing["cached_input_per_million"]
            + outgoing * pricing["output_per_million"]
        )
        / 1_000_000
    )


class RunLock:
    def __init__(self, run_dir: Path) -> None:
        self.path = run_dir / ".running.lock"
        self.stream: BinaryIO | None = None

    def __enter__(self) -> Self:
        import fcntl

        self.stream = self.path.open("a+b")
        try:
            fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self.stream.close()
            raise ValueError("Another process holds this experiment folder's run lock") from exc
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        import fcntl

        if self.stream is not None:
            fcntl.flock(self.stream.fileno(), fcntl.LOCK_UN)
            self.stream.close()


def run_study(
    root: Path,
    config: JsonObject,
    run_dir: Path,
    split: str = "evaluation",
    smoke_limit: int = 24,
    resume: bool = False,
    client_factory: Callable[..., ModelClient] | None = None,
    context_factory: Callable[..., Context] | None = None,
    engine_mode: str = "model_api",
    progress: Callable[[str], None] = print,
) -> JsonObject:
    run_dir.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        locked_directories: set[Path] = set()
        if engine_mode == "model_api":
            state_dir = root / ".state"
            state_dir.mkdir(parents=True, exist_ok=True)
            locks.enter_context(RunLock(state_dir))
            locked_directories.add(state_dir.resolve())
        if run_dir.resolve() not in locked_directories:
            locks.enter_context(RunLock(run_dir))
        return _run_study_locked(
            root,
            config,
            run_dir,
            split,
            smoke_limit,
            resume,
            client_factory,
            context_factory,
            engine_mode,
            progress,
        )


def _run_study_locked(
    root: Path,
    config: JsonObject,
    run_dir: Path,
    split: str,
    smoke_limit: int,
    resume: bool,
    client_factory: Callable[..., ModelClient] | None,
    context_factory: Callable[..., Context] | None,
    engine_mode: str,
    progress: Callable[[str], None],
) -> JsonObject:
    from .contexts import create_context
    from .dataset import load_building, load_cases, load_sops, validate_data

    if engine_mode != "model_api" and (
        client_factory is None or engine_mode != "integration_check"
    ):
        raise ValueError("Only controlled program checks may use an injected test transport")
    provider = load_provider(root, require_key=engine_mode == "model_api")
    if engine_mode == "model_api" and provider.api_format != "responses":
        raise ValueError("Model API calls require the Responses provider and spending profile")
    fingerprint = _fingerprint(root, config, provider)
    api = (
        _ready(root, config, provider, require_smoke=split == "evaluation")
        if engine_mode == "model_api"
        else {"reported_model": "test-model"}
    )
    cases = load_cases(root, split)
    selection = None
    if split == "evaluation":
        cases, selection = selected_cases(root, config, cases)
    spend_book = (
        SpendBook(root, provider.api_key, provider)
        if engine_mode == "model_api" and provider.api_format == "responses"
        else None
    )
    if split == "calibration":
        cases = select_smoke(cases, smoke_limit)
    case_by_id = {c["case_id"]: c for c in cases}
    if not cases:
        raise ValueError("The selected split has no cases")
    repeats = int(config["repeats"]) if split == "evaluation" else 1
    schedule_config = dict(config, repeats=repeats)
    schedule = build_study_schedule(cases, schedule_config, selection)
    run_dir.mkdir(parents=True, exist_ok=True)
    run_file = run_dir / "run.json"
    if resume:
        if not run_file.is_file():
            raise ValueError("The output folder has no run.json to resume")
        run = load_json(run_file)
        if run.get("selection_manifest") != selection:
            raise ValueError("Refusing resume: selection manifest differs")
        if run.get("fingerprint") != fingerprint or run.get("engine_mode") != engine_mode:
            raise ValueError(
                "Refusing resume: the provider, runtime, code, data or settings differ"
            )
        if not (run_dir / "schedule.jsonl").exists():
            if any(
                (run_dir / name).exists()
                for name in ("records.jsonl", "attempts.jsonl", "decisions.jsonl")
            ):
                raise ValueError(
                    "A started run is missing its schedule; keep the folder for inspection"
                )
            write_jsonl(run_dir / "schedule.jsonl", schedule)
            run.setdefault("recovery_events", []).append(
                {
                    "time": utc_now(),
                    "action": "Rebuilt the fixed schedule before the first started slot",
                }
            )
        if read_jsonl(run_dir / "schedule.jsonl") != schedule:
            raise ValueError("Refusing resume: the planned schedule differs")
        if run.get("status") == "finished":
            return {
                "ok": True,
                "message": "Run already finished; no model calls made",
                "run_dir": str(run_dir),
                "run": run,
            }
        if not run.get("comparison_valid", True):
            raise ValueError(
                "This run has model or source drift. Keep it and start a separate comparison."
            )
        for name in ("records.jsonl", "attempts.jsonl", "decisions.jsonl"):
            restored = recover_incomplete_tail(run_dir / name)
            if restored:
                run.setdefault("recovery_events", []).append({"time": utc_now(), **restored})
        old_budget = run["config"]["limits"].get("estimated_cost_limit_usd")
        new_budget = config["limits"].get("estimated_cost_limit_usd")
        if old_budget != new_budget:
            run.setdefault("spending_limit_changes", []).append(
                {"time": utc_now(), "old_usd": old_budget, "new_usd": new_budget}
            )
            run["config"]["limits"]["estimated_cost_limit_usd"] = new_budget
    else:
        if run_file.exists() or any(path.name != ".running.lock" for path in run_dir.iterdir()):
            raise ValueError("Use an empty output folder, or resume an existing run")
        data_check = validate_data(root)
        if not data_check["ok"]:
            raise ValueError("Data validation failed before the run")
        run = {
            "run_id": uuid.uuid4().hex,
            "created_at": utc_now(),
            "engine_mode": engine_mode,
            "split": split,
            "smoke_limit": smoke_limit if split == "calibration" else None,
            "status": "in_progress",
            "comparison_valid": True,
            "model_drift_detected": False,
            "source_hash": project_hash(root),
            "data_hash": data_check["data_hash"],
            "answer_file_sha256": sha256_file(root / "data/answers/answers.jsonl"),
            "fingerprint": fingerprint,
            "config": config,
            "runtime": runtime_info(),
            "provider": provider.public(),
            "reported_model_at_start": api.get("reported_model"),
            "immutable_provider_revision": None,
            "planned_count": len(schedule),
            "case_count": len(cases),
            "effective_repeats": repeats,
            "comparison_scope": "context_module_with_common_reasoning_loop",
            "context_cache_bytes_at_start": folder_bytes(root / "cache"),
        }
        run["selection_manifest"] = selection
        run["selection_set"] = config.get("selection", {}).get("set")
        preparation = root / ".state" / "context_check.json"
        if preparation.is_file():
            run["context_preparation"] = load_json(preparation)
        write_json(run_file, run)
        write_jsonl(run_dir / "schedule.jsonl", schedule)
    redactor = Redactor((provider.api_key,))
    saved_records = read_jsonl(run_dir / "records.jsonl")
    latest = {(r["case_id"], r["method"], r["repeat"]): r for r in saved_records}
    executions: dict[str, int] = defaultdict(int)
    for record in saved_records:
        if record["status"] == "in_progress":
            executions[record["slot_id"]] += 1
    attempts_by_slot: dict[str, list[JsonObject]] = defaultdict(list)
    for attempt_record in read_jsonl(run_dir / "attempts.jsonl"):
        attempts_by_slot[attempt_record["slot_id"]].append(attempt_record)
    finished = {key for key, record in latest.items() if record["status"] in FINISHED_STATUSES}
    sops = load_sops(root)
    consecutive_errors = 0
    stopped_reason = None
    context_builder = context_factory or create_context
    reserved_cases = set()
    try:
        for position, slot in enumerate(schedule):
            key = (slot["case_id"], slot["method"], slot["repeat"])
            if key in finished:
                continue
            if spend_book is not None and slot["case_id"] not in reserved_cases:
                unfinished = sum(
                    (row["case_id"], row["method"], row["repeat"]) not in finished
                    for row in schedule
                    if row["case_id"] == slot["case_id"]
                )
                spend_book.reserve(
                    slot["case_id"],
                    unfinished * config["limits"]["max_model_calls"] * (provider.retries + 1),
                )
                reserved_cases.add(slot["case_id"])
            known_cost = sum(
                r.get("known_estimated_cost_usd") or r.get("estimated_cost_usd") or 0
                for r in latest.values()
            )
            budget = config["limits"].get("estimated_cost_limit_usd")
            if budget is not None and known_cost >= budget:
                stopped_reason = "The saved usage estimate has reached the spending stop; increase only estimated_cost_limit_usd before resume"
                break
            run["status"] = "in_progress"
            write_json(run_file, redactor.value(run))
            append_jsonl(
                run_dir / "records.jsonl",
                {**slot, "run_id": run["run_id"], "status": "in_progress", "started_at": utc_now()},
            )
            executions[slot["slot_id"]] += 1
            case = case_by_id[slot["case_id"]]

            def event(value: JsonObject, current_slot: JsonObject = slot) -> None:
                value = redactor.value({**current_slot, "run_id": run["run_id"], **value})
                if value.get("type") == "model_request":
                    messages = value.pop("messages")
                    digest = json_hash(messages)
                    relative = Path("messages") / (digest + ".json.gz")
                    destination = run_dir / relative
                    if not destination.exists():
                        write_gzip_json(destination, messages)
                    value["messages_file"] = relative.as_posix()
                    value["messages_hash"] = digest
                append_jsonl(run_dir / "decisions.jsonl", value)

            def attempt(value: JsonObject, current_slot: JsonObject = slot) -> None:
                item = redactor.value({**current_slot, "run_id": run["run_id"], **value})
                attempts_by_slot[current_slot["slot_id"]].append(item)
                append_jsonl(run_dir / "attempts.jsonl", item)

            if client_factory:
                client = client_factory(provider, config["generation"], attempt)
            elif spend_book is not None:
                client = ResponsesProvider(
                    provider, config["generation"], attempt, spend_book, slot["case_id"]
                )
            else:
                client = ChatProvider(provider, config["generation"], attempt)
            started = time.monotonic()
            with ResourceSample() as resource:
                setup_cpu_started = time.process_time()
                building = load_building(root, case, 0)
                context = context_builder(
                    slot["method"], building, case, root / "cache", config["context"]
                )
                setup_seconds = time.monotonic() - started
                setup_cpu = time.process_time() - setup_cpu_started
                try:
                    record = run_case(
                        case,
                        building,
                        sops,
                        slot["method"],
                        slot["repeat"],
                        config,
                        context,
                        client,
                        event,
                        api.get("reported_model"),
                        started,
                    )
                finally:
                    close = getattr(context, "close", None)
                    if close is not None:
                        close()
            record.update(resource.measured())
            context_stats = record.get("context_stats", {})
            child_complete = context_stats.get("child_cpu_complete", True)
            record["process_cpu_seconds"] = (
                resource.parent_cpu + context_stats.get("child_cpu_seconds", 0.0)
                if child_complete
                else None
            )
            record["context_setup_cpu_seconds"] = setup_cpu
            record["index_seconds"] = context_stats.get("index_seconds")
            record["index_cpu_seconds"] = context_stats.get("index_cpu_seconds")
            changes = case.get("context_overrides", {})
            record["context_rebuild_seconds"] = (
                setup_seconds
                if any(changes.get(name) for name in ("add_relations", "remove_relation_ids"))
                else None
            )
            record["incremental_update_seconds"] = None
            record.update(
                run_id=run["run_id"],
                slot_id=slot["slot_id"],
                finished_at=utc_now(),
                context_setup_seconds=setup_seconds,
                room_count=building.get("room_count"),
                engine_mode=engine_mode,
                context_input_hash=json_hash(building),
            )
            all_attempts = attempts_by_slot[slot["slot_id"]]
            record["attempt_count"] = len(all_attempts)
            record["interrupted_execution_count"] = executions[slot["slot_id"]] - 1
            unknown_attempt = any(not a.get("usage", {}).get("available") for a in all_attempts)
            if record["interrupted_execution_count"] or unknown_attempt:
                # Saved attempts remain available; a lost in-flight response cannot be priced as zero.
                record["usage"]["available"] = False
                record["usage"]["input_tokens"] = None
                record["usage"]["output_tokens"] = None
                record["usage"]["unavailable_reason"] = (
                    "At least one transport attempt or interrupted execution has unknown usage; saved attempts retain known totals"
                )
                for field in ("input_tokens", "output_tokens"):
                    record["usage"]["known_" + field] = sum(
                        a.get("usage", {}).get(field) or 0 for a in all_attempts
                    )
            record["estimated_cost_usd"] = _estimated_cost(
                record["usage"], (config.get("pricing") or {}), provider.model
            )
            known_usage = {
                "available": True,
                "input_tokens": record["usage"]["known_input_tokens"],
                "output_tokens": record["usage"]["known_output_tokens"],
                "cached_input_tokens": sum(
                    a.get("usage", {}).get("cached_input_tokens") or 0 for a in all_attempts
                ),
            }
            record["known_estimated_cost_usd"] = _estimated_cost(
                known_usage, (config.get("pricing") or {}), provider.model
            )
            append_jsonl(run_dir / "records.jsonl", redactor.value(record))
            finished.add(key)
            latest[key] = record
            if spend_book is not None and all(
                (row["case_id"], row["method"], row["repeat"]) in finished
                for row in schedule
                if row["case_id"] == slot["case_id"]
            ):
                spend_book.finish(slot["case_id"])
            if record.get("model_drift_detected"):
                run["comparison_valid"] = False
                run["model_drift_detected"] = True
                stopped_reason = "The reported model changed"
                break
            consecutive_errors = consecutive_errors + 1 if record["status"] == "api_error" else 0
            progress(
                f"[{len(finished)}/{len(schedule)}] {slot['case_id']} | {slot['method']} | repeat {slot['repeat'] + 1} | {record['status']}"
            )
            if record.get("error_kind") == "authentication":
                stopped_reason = (
                    "Model API rejected authentication; set the matching key before resume"
                )
                break
            if consecutive_errors >= config["limits"]["stop_after_consecutive_api_errors"]:
                stopped_reason = "Consecutive API failures reached the configured stop limit"
                break
        if project_hash(root) != run["source_hash"]:
            run["comparison_valid"] = False
            stopped_reason = "Code or data changed while running"
        run.update(
            status="finished"
            if len(finished) == len(schedule) and stopped_reason is None
            else "paused",
            updated_at=utc_now(),
            finished_count=len(finished),
            stopped_reason=stopped_reason,
            known_estimated_cost_usd=sum(
                r.get("known_estimated_cost_usd") or r.get("estimated_cost_usd") or 0
                for r in latest.values()
            ),
            usage_complete_records=sum(
                r.get("usage", {}).get("available") is True for r in latest.values()
            ),
            context_cache_bytes_at_end=folder_bytes(root / "cache"),
        )
        write_json(run_file, redactor.value(run))
    except (KeyboardInterrupt, Exception) as exc:
        # Keep a resumable record for a program/transport failure; do not reinterpret it as a model answer.
        run.update(
            status="paused",
            updated_at=utc_now(),
            stopped_reason=type(exc).__name__,
            finished_count=len(finished),
        )
        write_json(run_file, redactor.value(run))
        raise
    if split == "calibration" and engine_mode == "model_api":
        completed = [r for r in latest.values() if r["status"] in FINISHED_STATUSES]
        methods_with_decisions = {
            r["method"] for r in completed if isinstance(r.get("decision"), dict)
        }
        okay = (
            run["status"] == "finished"
            and run["comparison_valid"]
            and set(config["methods"]) <= methods_with_decisions
            and all(r["status"] != "api_error" for r in completed)
        )
        write_json(
            root / ".state" / "smoke_check.json",
            {
                "ok": okay,
                "fingerprint": fingerprint,
                "checked_at": utc_now(),
                "run_id": run["run_id"],
                "note": "Checks transport and decision format, not success against hidden labels",
            },
        )
    return {"ok": run["status"] == "finished", "run_dir": str(run_dir), "run": run}


def estimate(root: Path, run_dir: Path) -> JsonObject:
    from .dataset import load_cases

    run = load_json(run_dir / "run.json")
    if run.get("split") != "calibration" or run.get("engine_mode") != "model_api":
        raise ValueError("Estimate requires a calibration run with real model API usage")
    records = [r for r in read_jsonl(run_dir / "records.jsonl") if r["status"] in FINISHED_STATUSES]
    by_method: dict[str, list[JsonObject]] = defaultdict(list)
    for record in records:
        by_method[record["method"]].append(record)
    case_count = len(load_cases(root, "evaluation"))
    rows = []
    for method in run["config"]["methods"]:
        values = by_method[method]
        measured = [
            r["estimated_cost_usd"] for r in values if r.get("estimated_cost_usd") is not None
        ]
        count = case_count * run["config"]["repeats"]
        rows.append(
            {
                "method": method,
                "calibration_records": len(values),
                "planned_records": count,
                "estimated_model_calls": round(
                    sum(r["model_calls"] for r in values) / len(values) * count
                )
                if values
                else None,
                "estimated_cost_usd": sum(measured) / len(measured) * count
                if measured and len(measured) == len(values)
                else None,
                "estimated_wall_seconds": sum(r["wall_seconds"] for r in values)
                / len(values)
                * count
                if values
                else None,
            }
        )
    result = {
        "kind": "calibration_based_estimate",
        "rows": rows,
        "not_a_provider_bill": True,
        "planned_count": sum(r["planned_records"] for r in rows),
        "source_run_id": run["run_id"],
    }
    write_json(run_dir / "cost_estimate.json", result)
    return result
