"""Check, run or score the recorded SIMS B1, B2 and B3 comparison."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import sys
from collections.abc import Sequence

ROOT = Path(__file__).resolve().parent
HARNESS = ROOT / "harness/sims-b123-benchmark"
NATIVE_SOURCE_ENV = "SIMS_B123_NATIVE_SOURCE_ROOT"
NATIVE_SNAPSHOT = ROOT / "source/native"


def parse_command(arguments: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-source", type=Path,
                        default=os.environ.get(NATIVE_SOURCE_ENV, NATIVE_SNAPSHOT),
                        help="Directory containing the exact incident_platform package")
    choices = parser.add_subparsers(dest="command", required=True)
    choices.add_parser("preflight", help="Check the saved plan, files and import source offline")
    scorer = choices.add_parser("score", help="Score saved runs offline into a new directory")
    scorer.add_argument("--results-dir", type=Path, required=True)
    scorer.add_argument("--output-dir", type=Path, required=True)
    runner = choices.add_parser("run", help="Send real model requests with a required spending limit")
    runner.add_argument("--output-dir", type=Path, required=True)
    runner.add_argument("--budget-usd", type=float, required=True)
    return parser.parse_args(arguments)


def main() -> int:
    args = parse_command()
    sys.dont_write_bytecode = True
    os.environ[NATIVE_SOURCE_ENV] = str(Path(args.native_source).resolve())
    sys.path.insert(0, str(HARNESS))

    if args.command == "preflight":
        from study_inputs import preflight
        result = preflight(ROOT)
    elif args.command == "score":
        from score_study import score
        result = score(ROOT, args.results_dir.resolve(), args.output_dir.resolve())
    else:
        from run_study import run
        result = asyncio.run(run(ROOT, args.output_dir.resolve(), args.budget_usd))
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return 1 if result.get("stop_reason") else 0


if __name__ == "__main__":
    raise SystemExit(main())
