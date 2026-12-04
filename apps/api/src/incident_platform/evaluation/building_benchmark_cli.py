"""Validate paired settings or score saved trials; never run a simulator or provider."""
import argparse
from pathlib import Path

from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.evaluation.building_benchmark import (
    BuildingComparison,
    EvaluationTruth,
    TrialObservations,
    check_comparison,
    score_trials,
)
from incident_platform.evaluation.paired_run_stats import MAX_ARTIFACT_BYTES


def read_record(path: Path) -> object:
    with path.open("rb") as stream:
        raw = stream.read(MAX_ARTIFACT_BYTES + 1)
    if len(raw) > MAX_ARTIFACT_BYTES:
        raise ValueError("benchmark input exceeds the artifact byte limit")
    return strict_json_loads(raw)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pairs = commands.add_parser("validate-pair")
    pairs.add_argument("--input", type=Path, required=True)
    scoring = commands.add_parser("score")
    scoring.add_argument("--observations", type=Path, required=True)
    scoring.add_argument("--truth", type=Path, required=True)
    for command in (pairs, scoring):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "validate-pair":
        result = check_comparison(BuildingComparison.model_validate(read_record(args.input)))
    else:
        result = score_trials(
            TrialObservations.model_validate(read_record(args.observations)),
            EvaluationTruth.model_validate(read_record(args.truth)),
        )
    with args.output.open("xb") as stream:
        stream.write(write_stable_json(result))


if __name__ == "__main__":
    main()
