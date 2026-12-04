"""Offline-only entry point: inspect a manifest or run the scripted controls."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from .contracts import Arm, object_list, object_map, text_value, write_json
from .core_adapter import load_cases
from .evaluation import score_record
from .manifest import build_manifest
from .runner import run_episode
from .scripted import ScriptedClient


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Offline interaction controls; no provider transport"
    )
    parser.add_argument("command", choices=("check", "scripted-run"))
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    manifest = build_manifest(root)
    raw_manifest = write_json(manifest)
    digest = hashlib.sha256(raw_manifest).hexdigest()
    if args.command == "check":
        print(write_json({"manifest_sha256": digest, "manifest": manifest}).decode())
        return
    if args.output is None:
        parser.error("scripted-run requires a new --output directory")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "manifest.json").write_bytes(raw_manifest)
    (output / "manifest.sha256").write_text(digest + "\n")
    cases = {case.variant: case for case in load_cases(root)}
    rows = []
    for raw in object_list(manifest["episodes"]):
        row = object_map(raw)
        variant = row["variant"]
        if type(variant) is not int:
            raise ValueError("Invalid manifest variant")
        case = cases[variant]
        record = run_episode(case.environment(), ScriptedClient(), Arm(text_value(row["arm"])))
        episode_id = text_value(row["episode_id"])
        (output / f"{episode_id}.trace.json").write_bytes(write_json(record))
        score = score_record(case.environment, case.oracle, record)
        (output / f"{episode_id}.private-evaluation.json").write_bytes(write_json(score))
        rows.append(
            {
                **row,
                "status": record["status"],
                "scripted_contract_pass": score["scripted_contract_pass"],
                "scripted_calls": record["model_calls"],
                "scenario_second": record["scenario_second"],
            }
        )
    summary = {
        "mode": "scripted_offline",
        "real_model_calls": 0,
        "api_cost_usd": 0,
        "manifest_sha256": digest,
        "episodes": rows,
    }
    (output / "summary.json").write_bytes(write_json(summary))
    print(write_json(summary).decode())


if __name__ == "__main__":
    main()
