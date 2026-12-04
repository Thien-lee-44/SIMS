"""Check the interactive benchmark inputs and review saved traces offline."""

from __future__ import annotations

import argparse
from collections import defaultdict
from enum import StrEnum
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import sys
from uuid import uuid4

type Json = None | bool | int | float | str | list[Json] | dict[str, Json]
type JsonObject = dict[str, Json]

PACKAGE_ROOT = Path(__file__).resolve().parent
PROFILE_ROOT = PACKAGE_ROOT / "profiles"
PROFILE_CATALOG = PACKAGE_ROOT / "profiles.json"
WORKFLOWS = frozenset({"B1", "B2", "B3"})


class Command(StrEnum):
    CHECK = "check"
    SCRIPTED_RUN = "scripted-run"
    SCORE = "score"
    BLIND = "blind"


def object_fields(value: object) -> JsonObject:
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def object_list(value: object) -> list[JsonObject]:
    if not isinstance(value, list):
        raise ValueError("Expected a JSON list")
    return [object_fields(item) for item in value]


def read_object(path: Path) -> JsonObject:
    return object_fields(json.loads(path.read_bytes()))


def folder_file(root: Path, name: str) -> Path:
    path = (root / name).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError("Source file is outside the profile folder")
    return path


def check_profile(name: str, metadata: JsonObject) -> JsonObject:
    profile = (PROFILE_ROOT / name).resolve(strict=True)
    if profile.parent != PROFILE_ROOT:
        raise ValueError("Profile is outside the profile folder")
    study_path = folder_file(profile, "study.json")
    raw_study = study_path.read_bytes()
    if sha256(raw_study).hexdigest() != metadata["study_sha256"]:
        raise ValueError("Profile study settings changed")
    study = object_fields(json.loads(raw_study))
    files = object_fields(study["source_files"])
    for path, digest in files.items():
        if sha256(folder_file(profile, path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Source checksum differs: {path}")
    if (
        files.get("interaction_study/workflow.py") != metadata["workflow_sha256"]
        or files.get("RUBRIC.md") != metadata["rubric_sha256"]
    ):
        raise ValueError("Workflow source or rubric does not match the profile")

    schedule = object_list(study["schedule"])
    cases: dict[str, list[JsonObject]] = defaultdict(list)
    for row in schedule:
        filename = row["world_file"]
        if not isinstance(filename, str) or files.get(filename) != row["world_sha256"]:
            raise ValueError("Case source is not bound to its checked file")
        case_key = row["case_key"]
        if not isinstance(case_key, str) or not case_key:
            raise ValueError("Case key must be nonempty text")
        cases[case_key].append(row)
    if len(schedule) != study["runs"] or len(cases) != study["cases"]:
        raise ValueError("Case or run count differs")
    for group in cases.values():
        shared_fields = ("world_file", "world_sha256", "worker", "split", "phase", "pilot")
        if (
            {row["arm"] for row in group} != WORKFLOWS
            or [row["position_in_triplet"] for row in group] != list(range(1, len(WORKFLOWS) + 1))
            or any(len({row.get(field) for row in group}) != 1 for field in shared_fields)
        ):
            raise ValueError("Matched workflows differ in source, order or assignment")
    return study


def scripted_run(profile: Path, study: JsonObject) -> JsonObject:
    sys.path.insert(0, str(profile))
    contracts = import_module("interaction_study.contracts")
    environment = import_module("interaction_study.expanded_environment")
    runner = import_module("interaction_study.runner")

    class FixedReplies:
        def __init__(self, arm: StrEnum) -> None:
            self.arm = arm

        def generate(self, request: bytes) -> bytes:
            frame = object_fields(json.loads(request))
            actions: list[JsonObject] = []
            if frame["turn"] == 1:
                actions = [{"tool": "read_latest", "arguments": {"channel": "primary"}}]
            return contracts.write_json(
                {
                    "memory": contracts.empty_memory(self.arm),
                    "actions": actions,
                    "operator_summary": "Fixed reply for the offline software check.",
                }
            )

    world_file = str(object_list(study["schedule"])[0]["world_file"])
    world_path = folder_file(profile, world_file)
    reports: list[JsonObject] = []
    for arm in contracts.Arm:
        trace = runner.run_episode(
            environment.ExpandedEnvironment(read_object(world_path)), FixedReplies(arm), arm
        )
        if (
            trace["status"] != "completed"
            or trace["llm_result"]
            or trace["model_calls"] != study["model_turn_limit"]
            or len(trace["tool_events"]) != 1
        ):
            raise ValueError("Fixed replies did not complete the checked interaction")
        reports.append({
            "workflow": arm.value,
            "reply_count": trace["model_calls"],
            "tool_receipt_count": len(trace["tool_events"]),
        })
    return {"mode": "scripted_offline", "checks": reports}


def blind_packet(trace: JsonObject) -> JsonObject:
    turns = object_list(trace["turns"])
    first_request = object_fields(turns[0]["request"]) if turns else {}
    completed = trace["status"] == "completed"
    summaries = trace.get("operator_summaries", [])
    if not isinstance(summaries, list) or any(not isinstance(text, str) for text in summaries):
        raise ValueError("Operator summaries must be a text list")
    decisions = []
    for turn in turns:
        events = object_list(turn.get("tool_events", []))
        decisions.append(
            {
                "turn": turn["turn"],
                "decision_second": turn["decision_second"],
                "known_before_decision": turn["known_before_decision"],
                "tool_events": [
                    {
                        key: event[key]
                        for key in (
                            "action", "result", "decision_second", "known_before_decision",
                            "started_second", "received_second", "operator_summary",
                        )
                    }
                    for event in events
                ],
            }
        )
    return {
        "review_id": "review-" + uuid4().hex,
        "status": trace["status"],
        "source_at_start": first_request.get("public_environment"),
        "decisions": decisions,
        "operator_summaries": summaries,
        "final_summary": summaries[-1] if completed and summaries else None,
    }


def write_private_output(path: Path, document: JsonObject) -> None:
    target = path.resolve()
    repository = next(
        (parent for parent in PACKAGE_ROOT.parents if (parent / ".git").exists()),
        PACKAGE_ROOT,
    )
    if target.is_relative_to(repository):
        raise ValueError("Save review and score output outside the benchmark repository")
    with target.open("x", encoding="utf-8") as stream:
        json.dump(document, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def main() -> None:
    profiles = read_object(PROFILE_CATALOG)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", type=Command, choices=tuple(Command), default=Command.CHECK)
    parser.add_argument("--profile", choices=tuple(profiles))
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--expected-answer", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == Command.CHECK:
        chosen = (args.profile,) if args.profile is not None else tuple(profiles)
        for name in chosen:
            study = check_profile(name, object_fields(profiles[name]))
            print(f"{name}: {study['cases']} matched cases, {study['runs']} planned runs, all source checks passed")
        return
    if args.command == Command.SCRIPTED_RUN:
        if args.profile is None:
            parser.error("scripted-run requires --profile")
        study = check_profile(args.profile, object_fields(profiles[args.profile]))
        print(json.dumps(scripted_run(PROFILE_ROOT / args.profile, study), indent=2))
        return
    if args.trace is None or args.output is None:
        parser.error("score and blind require --trace and --output")
    trace = read_object(args.trace)
    if args.command == Command.BLIND:
        write_private_output(args.output, blind_packet(trace))
        return
    if args.profile is None or args.expected_answer is None:
        parser.error("score requires --profile and --expected-answer")
    check_profile(args.profile, object_fields(profiles[args.profile]))
    sys.path.insert(0, str(PROFILE_ROOT / args.profile))
    evaluator = import_module("interaction_study.expanded_evaluation")
    result = evaluator.evaluate(trace, read_object(args.expected_answer))
    write_private_output(args.output, object_fields(result))


if __name__ == "__main__":
    main()
