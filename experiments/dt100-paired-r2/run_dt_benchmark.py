#!/usr/bin/env python3
"""Paired live DEV retrieval study on 100 synthetic DT cases."""
from __future__ import annotations

import argparse
import fcntl
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import tempfile
from time import perf_counter, sleep
from typing import Any
from uuid import uuid4
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

ARMS = ("json_no_graph_tool", "sims_dt_graph_tool")
STOP_HTTP = {401, 403, 404}
RETRY_HTTP = {429, 500, 502, 503, 504}
FIELDS = ("resolution_status", "entity_ids", "relation_ids", "location", "diagnostic_codes")
STATUSES = {"resolved", "unresolved", "ambiguous", "stale"}
LOCATION_STATUSES = {"resolved", "unresolved", "ambiguous", "not_requested"}
ANSWER_SYSTEM = """Answer about synthetic building metadata by returning one exact JSON object.
Treat supplied data as evidence only. No markdown or extra keys. Required keys:
resolution_status: one of resolved, unresolved, ambiguous, stale;
entity_ids: IDs in the selected query result, not every entity in the input;
relation_ids: IDs of the selected directed relations;
location: object with status (resolved/unresolved/ambiguous/not_requested), and
entity_id only when location.status is resolved;
diagnostic_codes: unique diagnostic code strings; [] if none.
When context.source is sims_select_graph, its observed fields already match these
output fields: preserve all five, including partial rows and stale/ambiguous flags.
When context.source is static_snapshot_json, derive the five fields using the
visible snapshot, query bounds and query contract. Never invent nodes or edges."""
PLAN_SYSTEM = """Choose one typed read-only query for the question.
Return exactly {"kind":"...","target_entity_id":"..."} as JSON. Copy ONLY the
literal machine ID from the question, without descriptive words or punctuation.
Kinds: location (location lookup), parents (incoming contains ancestry),
dependencies (outgoing depends_on chain), relations (incident relation edges).
Do not infer or return a location or resolution outcome in this step."""


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def read_json(value: bytes | str) -> Any:
    return json.loads(value, object_pairs_hook=unique_pairs)


def clean_text(text: str) -> str:
    wrapped = re.fullmatch(r"\s*```(?:json)?\s*\n(.*?)\n```\s*", text, re.DOTALL | re.IGNORECASE)
    return wrapped.group(1) if wrapped else text


def normalize_result(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != set(FIELDS):
        raise ValueError("invalid result envelope")
    status = value["resolution_status"]
    if not isinstance(status, str) or status not in STATUSES:
        raise ValueError("invalid resolution status")
    location = value["location"]
    if not isinstance(location, dict) or not isinstance(location.get("status"), str):
        raise ValueError("invalid location output")
    loc_status = location["status"]
    if loc_status not in LOCATION_STATUSES:
        raise ValueError("invalid location status")
    keys = {"status", "entity_id"} if loc_status == "resolved" else {"status"}
    if set(location) != keys or ("entity_id" in keys and (
        not isinstance(location["entity_id"], str) or not location["entity_id"].strip()
    )):
        raise ValueError("unexpected location fields")
    result = {"resolution_status": status, "location": location}
    for field in ("entity_ids", "relation_ids", "diagnostic_codes"):
        items = value[field]
        if not isinstance(items, list) or any(not isinstance(item, str) or not item.strip() for item in items):
            raise ValueError("invalid ID or diagnostic list")
        if len(items) != len(set(items)):
            raise ValueError("duplicate ID or diagnostic")
        result[field] = sorted(items)
    return result


def parse_selection(text: str) -> tuple[str, str]:
    value = read_json(clean_text(text))
    if not isinstance(value, dict) or set(value) != {"kind", "target_entity_id"}:
        raise ValueError("invalid query envelope")
    kind, target = value["kind"], value["target_entity_id"]
    if kind not in ("location", "parents", "dependencies", "relations") or not isinstance(target, str):
        raise ValueError("invalid query selector")
    return kind, target


def overlap(predicted: list[str], expected: list[str]) -> dict[str, Any]:
    pred, gold = set(predicted), set(expected)
    return {"tp": len(pred & gold), "fp": len(pred - gold), "fn": len(gold - pred),
            "missing": sorted(gold - pred), "extra": sorted(pred - gold)}


def metrics(predicted: dict[str, Any] | None, expected: dict[str, Any]) -> dict[str, Any]:
    p = predicted or {}
    return {
        "exact_match": predicted == expected,
        "status_match": p.get("resolution_status") == expected["resolution_status"],
        "location_match": p.get("location") == expected["location"],
        "diagnostics_match": p.get("diagnostic_codes") == expected["diagnostic_codes"],
        "entities": overlap(p.get("entity_ids", []), expected["entity_ids"]),
        "relations": overlap(p.get("relation_ids", []), expected["relation_ids"]),
    }


def micro_f1(rows: list[dict[str, Any]], fields: tuple[str, ...]) -> float | None:
    counts = [row[field] for row in rows for field in fields]
    tp, fp, fn = (sum(item[k] for item in counts) for k in ("tp", "fp", "fn"))
    denominator = 2 * tp + fp + fn
    return 2 * tp / denominator if denominator else None


def nullable_token(value: Any) -> int | None:
    return value if type(value) is int and value >= 0 else None


class RefuseRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def endpoint_for(args: argparse.Namespace) -> str:
    if args.protocol == "gemini":
        if args.endpoint or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,149}", args.model):
            raise ValueError("Gemini requires a model ID without models/ and does not accept --endpoint")
        return f"https://generativelanguage.googleapis.com/v1beta/models/{args.model}:generateContent"
    raw = args.endpoint or ""
    url = urlsplit(raw)
    loopback = url.hostname in {"localhost", "127.0.0.1", "::1"}
    if (
        not (url.scheme == "https" or (url.scheme == "http" and loopback))
        or not url.hostname or url.username or url.password or url.query or url.fragment
        or not url.path.endswith("/chat/completions")
    ):
        raise ValueError("OpenAI-compatible endpoint must be HTTPS or HTTP loopback, and end in /chat/completions")
    return raw


class ModelClient:
    def __init__(self, args: argparse.Namespace, endpoint: str, key: str, out: Path, session_id: str, prior: list[dict]) -> None:
        self.args, self.endpoint, self.key, self.out = args, endpoint, key, out
        self.opener = build_opener(RefuseRedirect())
        self.session_id = session_id
        self.count = max((row["request_number"] for row in prior), default=0)
        self.stop_reason: str | None = None
        versions = [row["reported_model"] for row in prior if row.get("reported_model")]
        self.reported_models = set(versions)
        self.model_version_replies = len(versions)
        self.last_dispatch: float | None = None

    def call(self, case: str, arm: str, stage: str, system: str, user: dict[str, Any]) -> tuple[str | None, str]:
        for attempt in range(self.args.transient_retries + 1):
            text, status, http = self._call_once(case, arm, stage, system, user, attempt)
            if http not in RETRY_HTTP or attempt == self.args.transient_retries:
                if http == 429:
                    self.stop_reason = "paused_quota_after_retries"
                return text, status
            delay = 6 * (attempt + 1)
            print(f"{case} {arm} {stage}: HTTP {http}; retry in {delay}s", flush=True)
            sleep(delay)
        raise AssertionError("retry loop did not return")

    def _call_once(
        self, case: str, arm: str, stage: str, system: str, user: dict[str, Any], attempt: int,
    ) -> tuple[str | None, str, int | None]:
        args = self.args
        prompt = json_bytes(user).decode()
        headers = {"Content-Type": "application/json"}
        if args.protocol == "gemini":
            headers["x-goog-api-key"] = self.key
            body: dict[str, Any] = {
                "systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"maxOutputTokens": args.max_output_tokens, "responseMimeType": "application/json"},
            }
        else:
            if self.key:
                headers["Authorization"] = f"Bearer {self.key}"
            body = {
                "model": args.model, "stream": False, args.chat_token_field: args.max_output_tokens,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            }
        if self.last_dispatch is not None:
            wait = args.pace_seconds - (perf_counter() - self.last_dispatch)
            if wait > 0:
                sleep(wait)
        self.last_dispatch = perf_counter()
        self.count += 1
        request_number = self.count
        request_body = json_bytes(body)
        request = Request(self.endpoint, data=request_body, headers=headers, method="POST")
        elapsed = perf_counter()
        receipt: dict[str, Any] = {
            "case_id": case, "arm": arm, "stage": stage, "retry_index": attempt, "http_status": None,
            "request_number": request_number, "session_id": self.session_id,
            "requested_at": datetime.now(timezone.utc).isoformat(),
            "request_sha256": sha256(request_body).hexdigest(), "reported_model": None,
            "usage": {"input": None, "output": None, "total": None},
        }
        status, text = "transport_error", None
        try:
            with self.opener.open(request, timeout=args.timeout) as response:
                receipt["http_status"] = response.status
                raw = response.read(2_000_001)
            if len(raw) > 2_000_000:
                status = "response_too_large"
                return None, status, receipt["http_status"]
            raw_name = f"response-{self.session_id}-{request_number:04d}.json"
            (self.out / raw_name).write_bytes(raw)
            receipt.update(raw_response=raw_name, raw_sha256=sha256(raw).hexdigest())
            decoded = read_json(raw)
            if args.protocol == "gemini":
                model, usage = decoded.get("modelVersion"), decoded.get("usageMetadata") or {}
                identity, fields = decoded.get("responseId"), ("promptTokenCount", "candidatesTokenCount", "totalTokenCount")
            else:
                model, usage = decoded.get("model"), decoded.get("usage") or {}
                identity, fields = decoded.get("id"), ("prompt_tokens", "completion_tokens", "total_tokens")
            if isinstance(model, str):
                self.reported_models.add(model)
                self.model_version_replies += 1
                receipt["reported_model"] = model
            receipt["response_id"] = identity if isinstance(identity, str) else None
            receipt["usage"] = dict(zip(("input", "output", "total"), (nullable_token(usage.get(f)) for f in fields)))
            if args.protocol == "gemini":
                result = decoded["candidates"][0]
                finish = result.get("finishReason")
                text = "".join(part.get("text", "") for part in result["content"]["parts"] if not part.get("thought"))
                complete = finish in (None, "STOP")
            else:
                result = decoded["choices"][0]
                finish = result.get("finish_reason")
                text = result["message"].get("content")
                complete = finish in (None, "stop")
            receipt["finish_reason"] = finish
            if not complete or not isinstance(text, str) or not text.strip():
                status = "incomplete_provider_answer"
                return None, status, receipt["http_status"]
            status = "model_text_received"
            return text, status, receipt["http_status"]
        except HTTPError as error:
            receipt["http_status"] = error.code
            if error.code in STOP_HTTP:
                self.stop_reason = "paused_unusable_endpoint_or_auth"
            error.close()
            status = "http_error"
            return None, status, receipt["http_status"]
        except (URLError, TimeoutError, ConnectionError):
            return None, status, receipt["http_status"]
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            status = "invalid_provider_response"
            return None, status, receipt["http_status"]
        finally:
            receipt["status"] = status
            receipt["client_elapsed_ms"] = round((perf_counter() - elapsed) * 1000, 2)
            with (self.out / "requests.jsonl").open("ab") as stream:
                stream.write(json.dumps(receipt, ensure_ascii=False).encode() + b"\n")


QUERY_CONTRACT = (
    "Filter graph to the permitted source data and requested edge kinds. Return only the nodes and edges "
    "actually selected from the target within max_depth/max_nodes. The visible starting ID counts as one node. Traverse breadth first and order neighbors by neighbor ID, then relation ID. Keep stored edge direction. Follow contains from child to parent "
    "for parents, depends_on from source to target, and either direction for relations. For location, look at "
    "located_in from item to place and incoming contains ancestors, ordering traversal deterministically by IDs. "
    "Do not treat an absent requested attribute as known: MISSING_ATTRIBUTE when absent, UNKNOWN_ATTRIBUTE "
    "when explicitly unknown. MISSING_TARGET when target absent; MISSING_LOCATION when a complete location "
    "search has no authored candidate. PARTIAL_RESULT when max_nodes cuts eligible in-depth nodes. "
    "DEPTH_INSUFFICIENT when location search cuts the necessary ancestry or location proof. "
    "SCOPE_INCOMPLETE if scope_complete is false; partial/incomplete location proof stays unresolved. "
    "AMBIGUOUS_LOCATION when the most-specific candidates are incomparable in complete scope. "
    "Compare query_as_of to snapshot_data_as_of and max_snapshot_age_ms. Add STALE_SOURCE if age exceeds "
    "maximum, SOURCE_FROM_FUTURE if age is negative. Preserve retrieved rows/location even when stale. "
    "Status precedence: stale for STALE_SOURCE, ambiguous for AMBIGUOUS_LOCATION, unresolved if any "
    "other diagnostic, otherwise resolved. For non-location queries location is not_requested."
)


def answer_case(client: ModelClient, case: Any, arm: str) -> dict[str, Any]:
    expected = normalize_result(case.expected)
    common = {"question": case.question, "output_fields": FIELDS}
    graph_trace: dict[str, Any] = {}
    if arm == ARMS[1]:
        text, status = client.call(case.case_id, arm, "typed_query", PLAN_SYSTEM, {"question": case.question})
        if text is None:
            return {"status": status, "stage": "typed_query"}
        try:
            selected = parse_selection(text)
        except (ValueError, TypeError):
            return {"status": "invalid_model_query", "stage": "typed_query", **metrics(None, expected)}
        if selected != (case.query_kind, case.target_entity_id):
            return {"status": "query_outside_case_scope", "selected": selected, **metrics(None, expected)}
        try:
            observed = normalize_result(case.execute_graph())
        except Exception as error:
            return {"status": "native_query_error", "error_type": type(error).__name__}
        graph_trace = {"executed_selector": selected, "native_result": observed,
                       "native_exact_match": observed == expected}
        context = {"source": "sims_select_graph", "observed": observed}
    else:
        context = {"source": "static_snapshot_json", "query_contract": QUERY_CONTRACT, **case.json_data}

    text, status = client.call(case.case_id, arm, "answer", ANSWER_SYSTEM, {**common, "context": context})
    if text is None:
        return {"status": status, "stage": "answer", **graph_trace}
    try:
        predicted = normalize_result(read_json(clean_text(text)))
    except (ValueError, TypeError):
        return {"status": "invalid_model_answer", **graph_trace, **metrics(None, expected)}
    return {"status": "scored", "predicted": predicted, **graph_trace, **metrics(predicted, expected)}


def summarize(all_cases: list[Any], observed: dict[str, dict[str, Any]]) -> dict[str, Any]:
    rows = []
    for case in all_cases:
        result = observed.get(case.case_id, {})
        arms = {arm: result.get(arm, {"status": "not_attempted"}) for arm in ARMS}
        pair_scored = all("exact_match" in arm_result for arm_result in arms.values())
        rows.append({
            "case_id": case.case_id, "query_kind": case.query_kind,
            "fixture_class": case.group,
            "expected": normalize_result(case.expected), "pair_scored": pair_scored, "arms": arms,
        })
    paired = [row for row in rows if row["pair_scored"]]
    by_arm = {}
    for arm in ARMS:
        observations = [row["arms"][arm] for row in paired]
        exact = sum(item["exact_match"] for item in observations)
        split = {}
        for group in sorted({row["fixture_class"] for row in rows}):
            cases = [row["arms"][arm] for row in paired if row["fixture_class"] == group]
            split[group] = {"scored": len(cases), "exact": sum(item["exact_match"] for item in cases)}
        locations = [row["arms"][arm] for row in paired if row["query_kind"] == "location"]
        by_arm[arm] = {
            "statuses_all_cases": dict(Counter(row["arms"][arm]["status"] for row in rows)),
            "exact_matches_paired": exact,
            "exact_match_rate_paired": exact / len(paired) if paired else None,
            "status_matches_paired": sum(item["status_match"] for item in observations),
            "location_exact_paired": sum(item["location_match"] for item in locations),
            "location_pairs_scored": len(locations),
            "entity_relation_row_micro_f1": micro_f1(observations, ("entities", "relations")),
            "relation_row_micro_f1": micro_f1(observations, ("relations",)),
            "by_fixture_class": split,
        }
    outcomes = {"only_graph_correct": 0, "only_json_correct": 0, "both_correct": 0, "both_wrong": 0}
    for row in paired:
        left, right = (row["arms"][arm]["exact_match"] for arm in ARMS)
        outcome = "both_correct" if left and right else ("only_json_correct" if left else ("only_graph_correct" if right else "both_wrong"))
        outcomes[outcome] += 1
    graph = [row["arms"][ARMS[1]] for row in rows]
    return {
        "scope": "synthetic_dev_dt_retrieval_only_not_native_B1_B4",
        "planned_pairs": len(rows), "scored_pairs": len(paired), "unscored_pairs": len(rows) - len(paired),
        "planned_fixture_classes": dict(Counter(row["fixture_class"] for row in rows)),
        "native_dt_diagnostics": {
            "queries_returned": sum("native_exact_match" in result for result in graph),
            "exact_given_native_returned": sum(result.get("native_exact_match") is True for result in graph),
            "wrong_selector": sum(result["status"] in {"query_outside_case_scope", "invalid_model_query"} for result in graph),
        },
        "by_arm": by_arm, "pair_outcomes": outcomes, "rows": rows,
    }


def read_journal(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [read_json(line) for line in path.read_bytes().splitlines() if line.strip()]


def append_journal(path: Path, row: dict) -> None:
    with path.open("ab") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False).encode() + b"\n")


def completed(arms: dict[str, Any]) -> bool:
    return all("exact_match" in arms.get(arm, {}) for arm in ARMS)


def get_key(args: argparse.Namespace, parser: argparse.ArgumentParser) -> str | None:
    if args.no_key:
        return ""
    if args.key_env:
        key = os.environ.get(args.key_env, "")
    else:
        from windows_key_dialog import KeyDialogError, prompt_windows_key
        try:
            key = prompt_windows_key()
        except KeyDialogError as error:
            print(str(error))
            return None
    if not key or any(not 33 <= ord(c) <= 126 for c in key):
        parser.error("invalid or missing key; no request sent")
    return key


def execute(
    args: argparse.Namespace, parser: argparse.ArgumentParser, endpoint: str, all_cases: list,
    design: dict, out: Path,
) -> int:
    manifest_path = out / "manifest.json"
    calls_path = out / "requests.jsonl"
    arms_path = out / "arm-observations.jsonl"
    session_id = uuid4().hex[:12]
    with (out / ".run.lock").open("ab") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("another benchmark process already owns this run")
        if args.resume:
            retained = read_json(manifest_path.read_bytes())
            if retained.get("design") != design:
                parser.error("resume refuses changed cases, code, model, endpoint or inference settings")
        elif manifest_path.exists():
            parser.error("new run must use a fresh directory")
        else:
            retained = {"design": design, "sessions": []}

        results: dict[str, dict[str, Any]] = {}
        case_ids = {case.case_id for case in all_cases}
        for event in read_journal(arms_path):
            if event["case_id"] not in case_ids or event["arm"] not in ARMS:
                parser.error("invalid stored case or arm")
            results.setdefault(event["case_id"], {})[event["arm"]] = event["result"]
        pending = [(index, case) for index, case in enumerate(all_cases)
                   if not completed(results.get(case.case_id, {}))]
        if not pending:
            print(f"All {len(all_cases)} pairs already scored: {out / 'score.json'}")
            return 0
        if args.batch_size is not None:
            pending = pending[:args.batch_size]
        print(f"Run folder: {out}")
        print(f"Suite: {len(all_cases)} pairs. This session: {len(pending)} pending pairs, "
              f"up to {3 * len(pending)} initial requests. {args.model} via {endpoint}", flush=True)
        key = get_key(args, parser)
        if key is None:
            return 2
        session = {"session_id": session_id, "started_at": datetime.now(timezone.utc).isoformat(),
                   "retry_transient": args.transient_retries, "pace_seconds": args.pace_seconds}
        retained["sessions"].append(session)
        retained["status"] = "running"
        manifest_path.write_bytes(json_bytes(retained))
        client = ModelClient(args, endpoint, key, out, session_id, read_journal(calls_path))
        status = "finished"
        try:
            for index, case in pending:
                arms = ARMS if index % 2 == 0 else ARMS[::-1]
                current = results.setdefault(case.case_id, {})
                for arm in arms:
                    if "exact_match" in current.get(arm, {}):
                        continue
                    result = answer_case(client, case, arm)
                    append_journal(arms_path, {"case_id": case.case_id, "arm": arm,
                                              "session_id": session_id, "result": result})
                    current[arm] = result
                    print(f"[{index+1}/{len(all_cases)}] {case.case_id} {arm}: {result['status']}", flush=True)
                    if client.stop_reason:
                        break
                if client.stop_reason:
                    status = client.stop_reason
                    break
        except KeyboardInterrupt:
            status = "cancelled"
        except Exception:
            status = "failed"
            raise
        finally:
            report = summarize(all_cases, results)
            if status == "finished" and report["scored_pairs"] < len(all_cases):
                status = "incomplete"
            versions = sorted(client.reported_models)
            report.update(requested_model=args.model, reported_models=versions,
                          replies_reporting_model_version=client.model_version_replies,
                          provider_model_drift_detected=len(versions) > 1,
                          run_status=status, request_attempts=client.count,
                          resumed_sessions=len(retained["sessions"]),
                          design_sha256=sha256(json_bytes(design)).hexdigest(),
                          research_interpretation=("exploratory_on_one_synthetic_snapshot"
                                                   if len(versions) <= 1 else "not_comparable_model_drift"))
            score_path = out / "score.json"
            temporary = out / f".score-{session_id}.tmp"
            temporary.write_bytes(json_bytes(report))
            temporary.replace(score_path)
            session.update(finished_at=datetime.now(timezone.utc).isoformat(), status=status)
            retained.update(status=status, total_request_attempts=client.count)
            manifest_path.write_bytes(json_bytes(retained))
            print(f"Scored pairs: {report['scored_pairs']}/{report['planned_pairs']}; report: {score_path}", flush=True)
        return 0 if status == "finished" and not report["provider_model_drift_detected"] else 2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--protocol", choices=("gemini", "openai-chat"), default="gemini")
    parser.add_argument("--model", required=True)
    parser.add_argument("--endpoint")
    parser.add_argument("--chat-token-field", choices=("max_tokens", "max_completion_tokens"), default="max_tokens")
    args_key = parser.add_mutually_exclusive_group()
    args_key.add_argument("--key-env")
    args_key.add_argument("--no-key", action="store_true", help="only for a loopback OpenAI-compatible endpoint")
    parser.add_argument("--out-parent", type=Path, default=Path.home())
    parser.add_argument("--resume", type=Path, help="same run, preserving successful/scored arms")
    parser.add_argument("--batch-size", type=int, help="optional number of pending pairs this session; default all")
    parser.add_argument("--max-output-tokens", type=int, default=4096)
    parser.add_argument("--transient-retries", type=int, default=2)
    parser.add_argument("--pace-seconds", type=float, default=2.0)
    parser.add_argument("--timeout", type=int, default=90)
    args = parser.parse_args()
    if not args.live:
        parser.error("--live is required; no request sent")
    if (
        not args.model.strip() or not 1 <= args.max_output_tokens <= 8192 or not 1 <= args.timeout <= 600
        or not 0 <= args.transient_retries <= 4 or not 0 <= args.pace_seconds <= 60
        or (args.batch_size is not None and args.batch_size < 1)
    ):
        parser.error("invalid model or request limits")
    try:
        endpoint = endpoint_for(args)
    except ValueError as error:
        parser.error(str(error))
    if args.no_key and (args.protocol != "openai-chat" or urlsplit(endpoint).hostname not in {"localhost", "127.0.0.1", "::1"}):
        parser.error("--no-key is limited to local OpenAI-compatible endpoints")

    from dt_cases import load_cases
    all_cases, scope_manifest = load_cases(args.repo)
    if len(all_cases) != 100 or len({case.case_id for case in all_cases}) != 100:
        raise ValueError("the suite must contain exactly 100 distinct cases")
    for case in all_cases:
        normalize_result(case.expected)
    script = Path(__file__)
    project_src = args.repo / "apps/api/src/incident_platform/digital_twin"
    design = {
        "scope": "paired_live_DT_retrieval_100", "arm_order": "alternating_by_case",
        "endpoint": endpoint, "model": args.model, "protocol": args.protocol,
        "max_output_tokens": args.max_output_tokens, "timeout_seconds": args.timeout,
        "chat_token_field": args.chat_token_field if args.protocol == "openai-chat" else None,
        "dataset": scope_manifest,
        "cases_sha256": sha256(json_bytes([{
            "id": c.case_id, "question": c.question, "scope": c.json_data, "kind": c.query_kind,
            "target_id": c.target_entity_id, "reference": c.expected,
        } for c in all_cases])).hexdigest(),
        "bench_files_sha256": {n: sha256(script.with_name(n).read_bytes()).hexdigest()
                               for n in (script.name, "dt_cases.py", "expanded_cases.py")},
        "native_files_sha256": {n: sha256((project_src / n).read_bytes()).hexdigest()
                                for n in ("query.py", "query_model.py", "loader.py")},
    }
    if args.resume:
        out = args.resume.resolve(strict=True)
        if not out.is_dir() or not (out / "manifest.json").is_file():
            parser.error("--resume must point to an existing benchmark run")
    else:
        args.out_parent.mkdir(parents=True, exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix="sims-dt100-live-", dir=args.out_parent))
    return execute(args, parser, endpoint, all_cases, design, out)


if __name__ == "__main__":
    raise SystemExit(main())
