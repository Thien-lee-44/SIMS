"""Run native raw/State source replay for the selected DEV30 cases (no inference)."""

import argparse
import asyncio
from collections import Counter
from pathlib import Path

from incident_platform.contracts.raw_evidence import RawSourceError
from incident_platform.experiments.dev30_catalog import (
    DEV30_SOURCE_PROFILE_SHA256,
    load_dev30_catalog,
)
from incident_platform.sop.development_replay import (
    install_development_replay,
    replay_compatibility_case,
)
from incident_platform.sop.development_report import CaseCompatibility


async def replay_dev30(root: Path) -> tuple[CaseCompatibility, ...]:
    """Run the official SOP/DT replay for exactly the selected variants, in order."""
    cases = load_dev30_catalog(root)
    installed, catalog = install_development_replay(root)
    if installed.original_profile_sha256 != DEV30_SOURCE_PROFILE_SHA256:
        raise RawSourceError("DEV30_PROFILE_MISMATCH", "profile changed during replay installation")
    indices = {
        (case.scenario_id, case.scenario_version): index
        for index, case in enumerate(installed.document.cases)
    }
    rows: list[CaseCompatibility] = []
    for case in cases:
        index = indices[(case.scenario_id, case.scenario_version)]
        rows.append(
            await replay_compatibility_case(installed, catalog, index, case.evidence_variant)
        )
    return tuple(rows)


def write_diagnostics(output: Path, rows: tuple[CaseCompatibility, ...]) -> None:
    """Write a non-authoritative, human-readable source diagnostic, not a run record."""
    parity = Counter(row.parity for row in rows)
    available = [row.raw.evaluation for row in rows if row.raw.evaluation is not None]
    applicability: Counter[str] = Counter(
        step.applicability for value in available for step in value.steps
    )
    facts = Counter(
        fact.reason_code
        for value in available
        for step in value.steps
        for fact in step.requirements
    )
    with output.open("x", encoding="utf-8", newline="\n") as handle:
        print(
            "DEV30 source compatibility only; no B1/B2/B3/B4 agent or model execution.",
            file=handle,
        )
        print(f"Source profile SHA-256: {DEV30_SOURCE_PROFILE_SHA256}", file=handle)
        print(f"Cases: {len(rows)}", file=handle)
        for status in ("equal_findings", "different_findings", "unavailable"):
            print(f"{status}: {parity[status]}", file=handle)
        print(
            f"SOP step observations: {sum(applicability.values())} "
            f"({len(available)}/{len(rows)} available raw evaluations)",
            file=handle,
        )
        for status in ("applicable", "not_applicable", "unknown"):
            print(f"  {status}: {applicability[status]}", file=handle)
        print(f"Unavailable fact observations by reason (of {sum(facts.values())}):", file=handle)
        for reason, observed in sorted(facts.items()):
            if reason != "KNOWN_VALUE":
                print(f"  {reason}: {observed}", file=handle)
        print(
            "scenario_id\tscenario_version\tevidence_variant\tparity\traw_failure\tstate_failure"
            "\traw_sop_steps\tapplicable\tnot_applicable\tunknown",
            file=handle,
        )
        for row in rows:
            value = row.raw.evaluation
            if value is None:
                step_counts = ("n/a",) * 4
            else:
                counts = Counter(step.applicability for step in value.steps)
                step_counts = (
                    str(len(value.steps)), str(counts["applicable"]),
                    str(counts["not_applicable"]), str(counts["unknown"]),
                )
            fields = (
                row.scenario_id, row.scenario_version, row.variant, row.parity,
                row.raw.failure_code or "-", row.state.failure_code or "-", *step_counts,
            )
            print(*fields, sep="\t", file=handle)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New text file outside the repo")
    args = parser.parse_args()
    try:
        root = args.repo.resolve(strict=True)
        output = args.output.parent.resolve(strict=True) / args.output.name
        if output.is_relative_to(root):
            parser.error("--output must be outside the repository")
        if output.exists() or output.is_symlink():
            parser.error("--output must not already exist")
        rows = asyncio.run(replay_dev30(root))
        write_diagnostics(output, rows)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"DEV30 source replay failed: {exc}\n")
    if any(row.parity != "equal_findings" for row in rows):
        parser.exit(1, f"Source parity incomplete; retained: {output}\n")
    print(f"DEV30 source replay: {len(rows)}/{len(rows)} matched; {output}")


if __name__ == "__main__":
    main()
