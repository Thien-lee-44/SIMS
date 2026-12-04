"""Check the sources the selected cases use for each input type."""

import argparse
import asyncio
from collections import Counter
from pathlib import Path

from incident_platform.contracts.procedure_applicability import (
    SOP_APPLICABILITY_UNKNOWN,
    SOP_APPLIES,
    SOP_DOES_NOT_APPLY,
)
from incident_platform.contracts.procedure_check_codes import KNOWN_VALUE
from incident_platform.contracts.raw_evidence import CASE_SOURCE_PROFILE_CHANGED, RawSourceError
from incident_platform.experiments.sources.case_catalog import comparison_cases_for_sources
from incident_platform.experiments.sources.source_check import (
    check_case_source_reads,
    install_case_replay,
)
from incident_platform.sop.source_check_report import CaseCompatibility


async def compare_case_sources(root: Path) -> tuple[str, tuple[CaseCompatibility, ...]]:
    """Check the selected cases in order and return the source file hash."""
    installed, catalog = install_case_replay(root)
    if installed.original_profile_sha256 != installed.selection.profile.sha256:
        raise RawSourceError(CASE_SOURCE_PROFILE_CHANGED, "profile changed during replay installation")
    cases = comparison_cases_for_sources(installed)
    indices = {
        (case.scenario_id, case.scenario_input_id): index
        for index, case in enumerate(installed.document.cases)
    }
    rows: list[CaseCompatibility] = []
    for case in cases:
        index = indices[(case.scenario_id, case.scenario_input_id)]
        rows.append(
            await check_case_source_reads(installed, catalog, index, case.evidence_variant)
        )
    return installed.original_profile_sha256, tuple(rows)


def write_source_check_report(
    output: Path, profile_sha256: str, rows: tuple[CaseCompatibility, ...],
) -> None:
    """Save the source check as a text report."""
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
            "Check saved case reports and source links without calling a model.",
            file=handle,
        )
        print(f"Source profile checksum: {profile_sha256}", file=handle)
        print(f"Cases: {len(rows)}", file=handle)
        for status in ("equal_findings", "different_findings", "unavailable"):
            print(f"{status}: {parity[status]}", file=handle)
        print(
            f"SOP step observations: {sum(applicability.values())} "
            f"({len(available)}/{len(rows)} available raw evaluations)",
            file=handle,
        )
        for status in (SOP_APPLIES, SOP_DOES_NOT_APPLY, SOP_APPLICABILITY_UNKNOWN):
            print(f"  {status}: {applicability[status]}", file=handle)
        print(f"Unavailable fact observations by reason (of {sum(facts.values())}):", file=handle)
        for reason, observed in sorted(facts.items()):
            if reason != KNOWN_VALUE:
                print(f"  {reason}: {observed}", file=handle)
        print(
            "scenario_id\tscenario_input_id\tevidence_variant\tparity\traw_failure\tstate_failure"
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
                    str(len(value.steps)), str(counts[SOP_APPLIES]),
                    str(counts[SOP_DOES_NOT_APPLY]), str(counts[SOP_APPLICABILITY_UNKNOWN]),
                )
            fields = (
                row.scenario_id, row.scenario_input_id, row.variant, row.parity,
                row.raw.failure_code or "-", row.state.failure_code or "-", *step_counts,
            )
            print(*fields, sep="\t", file=handle)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New text file outside the repo")
    args = parser.parse_args(argv)
    try:
        root = args.repo.resolve(strict=True)
        output = args.output.parent.resolve(strict=True) / args.output.name
        if output.is_relative_to(root):
            parser.error("--output must be outside the repository")
        if output.exists() or output.is_symlink():
            parser.error("--output must not already exist")
        profile_sha256, rows = asyncio.run(compare_case_sources(root))
        write_source_check_report(output, profile_sha256, rows)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Could not check case sources: {exc}\n")
    if any(row.parity != "equal_findings" for row in rows):
        parser.exit(1, f"Some source checks did not match. See {output}.\n")
    print(f"Case sources checked: {len(rows)}/{len(rows)} matched; {output}")


if __name__ == "__main__":
    main()
