"""Explicit offline arithmetic artifact command; no inference or source-authority admission."""

import argparse
from pathlib import Path

from incident_platform.evaluation.paired_dev import (
    MAX_ARTIFACT_BYTES,
    analyze_paired_dev,
    load_paired_input,
    serialize_paired_analysis,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with args.input.open("rb") as source:
        data = load_paired_input(source.read(MAX_ARTIFACT_BYTES + 1))
    report = serialize_paired_analysis(analyze_paired_dev(data))
    # No replacement or insertion into an existing immutable run archive.
    with args.output.open("x", encoding="utf-8", newline="\n") as target:
        target.write(report)


if __name__ == "__main__":
    main()
