"""Check comparison inputs and report on saved runs."""

import argparse
import asyncio
import json
from dataclasses import replace
from pathlib import Path
from typing import Final, TextIO

from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.evaluation.case_answers import (
    ANSWER_AUTHOR_ID,
    SAVED_CASE_REVIEWS,
    ReviewedExpectedResults,
    SavedCaseReviewSource,
    load_reviewed_expected_results,
)
from incident_platform.evaluation.saved_run_coverage import observed_campaign_report
from incident_platform.experiments.inputs.build_plan import (
    read_campaign_scope,
    read_observed_plans,
    validate_observed_plans,
)
from incident_platform.experiments.inputs.case_matrix import CampaignMatrix, campaign_matrix
from incident_platform.experiments.inputs.digital_twin_conditions import (
    DIGITAL_TWIN_CONDITIONS,
    DIGITAL_TWIN_OFF,
    DIGITAL_TWIN_ON,
)
from incident_platform.experiments.inputs.settings import (
    ObservedNativeConfig,
    ObservedNativePlan,
)
from incident_platform.experiments.storage.archive import (
    InspectedObservedArchive,
    load_saved_run,
)
from incident_platform.scenario.model import ScenarioDefinition


def _scoped_observed_matrix(
    matrix: CampaignMatrix, by_condition: dict[str, ObservedNativePlan],
) -> CampaignMatrix:
    """Use the B4 check cases from the selected sources when the suite asks for them."""
    if read_campaign_scope(by_condition[DIGITAL_TWIN_ON].configs[0].suite_id) != "b4_case_check":
        return matrix
    cases = tuple(case for case in matrix.cases if case.in_b4_check)
    return replace(matrix, cases=cases)


def _report_b4_check_scope(report: dict[str, object], matrix: CampaignMatrix) -> None:
    report["campaign_scope"] = "b4_case_check"
    report["selected_case_count"] = len(matrix.cases)
    report["planned_original_cells"] = len(matrix.cells)
    report["planned_b4_paired_cases"] = len(matrix.cases) * len(matrix.repetitions)


def _observed_plans_for_matrix(
    root: Path, matrix: CampaignMatrix, plans: tuple[ObservedNativePlan, ...],
) -> dict[str, ObservedNativePlan]:
    validate_observed_plans(root, plans)
    by_condition: dict[str, ObservedNativePlan] = {plan.configs[0].dt_condition: plan for plan in plans}
    scoped = _scoped_observed_matrix(matrix, by_condition)
    if {(condition, config.scenario.scenario_instance_id, config.repetition_index, config.configuration)
        for condition, plan in by_condition.items() for config in plan.configs} != {
        (cell.condition, *cell.key) for cell in scoped.cells
    }:
        raise ValueError("observed plan repetitions differ from requested campaign matrix")
    return by_condition


async def inspect_observed_campaign(
    root: Path, matrix: CampaignMatrix, plans: tuple[ObservedNativePlan, ...], *,
    archives: dict[str, Path], runtime_config: Path | None,
    authority_directory: Path | None, bundle_directory: Path | None,
    reviewed_answers: ReviewedExpectedResults | None,
) -> dict[str, object]:
    """Inspect explicitly selected original checkpoints; never guess a latest file."""
    by_condition = _observed_plans_for_matrix(root, matrix, plans)
    if not set(archives) <= set(DIGITAL_TWIN_CONDITIONS):
        raise ValueError("Unknown Digital Twin condition.")
    if archives and (runtime_config is None or authority_directory is None or bundle_directory is None):
        raise ValueError("Set the runtime file and the permission and bundle folders to check saved runs.")
    scoped = _scoped_observed_matrix(matrix, by_condition)
    cases = {case.case_id: case for case in scoped.cases}

    def source(config: ObservedNativeConfig) -> ScenarioDefinition:
        return cases[config.scenario.scenario_instance_id].scenario

    inspected: dict[str, InspectedObservedArchive] = {}
    for condition, path in archives.items():
        if not path.is_dir():
            raise ValueError("The saved run folder does not exist.")
        assert runtime_config is not None and authority_directory is not None and bundle_directory is not None
        # Checking saved runs uses the database to verify sources and skips model setup.
        from incident_platform.experiments.runs.set_up_case import (
            install_observed_campaign,
        )
        installation = await install_observed_campaign(
            plan=by_condition[condition], repository_root=root,
            authority_directory=authority_directory, bundle_directory=bundle_directory,
            runtime_config=runtime_config, inspection_only=True,
        )
        try:
            inspected[condition] = await load_saved_run(
                path, expected_plan=by_condition[condition], source=source,
                check_run_artifacts=installation.check_run_artifacts,
            )
        finally:
            await installation.close()
    result = observed_campaign_report(scoped, plans=by_condition, inspected=inspected, reviewed_answers=reviewed_answers)
    if scoped is not matrix:
        _report_b4_check_scope(result, scoped)
    result["original_archive_paths"] = {condition: str(path) for condition, path in archives.items()}
    return result


def write_matrix(matrix: CampaignMatrix, handle: TextIO) -> None:
    """Print the cases and settings for the planned runs."""
    print("# Planned comparison runs", file=handle)
    print("model_key\tdt_condition\tcase_id\tfamily\tevidence_variant\trepetition\tbaseline", file=handle)
    for cell in matrix.cells:
        print(cell.model_key, cell.condition, cell.case.case_id, cell.case.family,
              cell.case.evidence_variant, cell.repetition_index, cell.configuration,
              sep="\t", file=handle)


CASE_REVIEW_REQUEST_REJECTED: Final = "rejected"


def main(argv: list[str] | None = None) -> None:
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "preflight", "inspect", "export", "score"))
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--repetition", required=True, type=int, action="append")
    parser.add_argument("--native-plans", type=Path)
    parser.add_argument("--observed-on-archive", type=Path)
    parser.add_argument("--observed-off-archive", type=Path)
    parser.add_argument("--runtime-config", type=Path)
    parser.add_argument("--authority-directory", type=Path)
    parser.add_argument("--bundle-directory", type=Path)
    parser.add_argument("--output", type=Path, help="New report file outside the repository")
    args = parser.parse_args(argv)
    try:
        root = args.repo.resolve(strict=True)
        output = None
        if args.output is not None:
            output = args.output.parent.resolve(strict=True) / args.output.name
            if output.is_relative_to(root) or output.exists() or output.is_symlink():
                raise ValueError("Choose a new report file outside the repository.")
        matrix = campaign_matrix(root, model_key=args.model_key, repetitions=tuple(args.repetition))
        if args.command == "plan":
            if output is None:
                write_matrix(matrix, sys.stdout)
            else:
                with output.open("x", encoding="utf-8") as handle:
                    write_matrix(matrix, handle)
            return
        report: dict[str, object]
        if args.native_plans is None:
            raise ValueError("provide the original plan files for both Digital Twin conditions")
        observed_plans = read_observed_plans(args.native_plans)
        if args.command == "preflight":
            checked = _observed_plans_for_matrix(root, matrix, observed_plans)
            report = {
                "scope": "comparison-plan-check",
                "planned_original_cells": sum(len(plan.configs) for plan in observed_plans),
                "model_key": matrix.model_key,
                "runtime_admission": None,
                "runtime_admission_reason": "Set up model access, storage and the run service before starting.",
                "conditions": [{"condition": plan.configs[0].dt_condition,
                                "model": plan.configs[0].common_factors.model.model_dump(mode="json"),
                                "source_profile_sha256": plan.configs[0].common_factors.source_profile_sha256}
                               for plan in observed_plans],
            }
            scoped = _scoped_observed_matrix(matrix, checked)
            if scoped is not matrix:
                _report_b4_check_scope(report, scoped)
        else:
            if args.command == "score" and not SAVED_CASE_REVIEWS:
                print(json.dumps({
                    "status": CASE_REVIEW_REQUEST_REJECTED,
                    "code": "ANSWER_REVIEWS_MISSING",
                    "message": "Scoring needs two independent reviews of the current answers.",
                }))
                raise SystemExit(1)
            reviewed_answers = None
            if SAVED_CASE_REVIEWS:
                reviewed_answers = load_reviewed_expected_results(
                    root, review_source=SavedCaseReviewSource(root),
                    review_ids=tuple(row[0] for row in SAVED_CASE_REVIEWS),
                    content_author_ids=frozenset({ANSWER_AUTHOR_ID}),
                )
            report = asyncio.run(inspect_observed_campaign(
                root, matrix, observed_plans,
                archives={condition: path for condition, path in (
                    (DIGITAL_TWIN_ON, args.observed_on_archive), (DIGITAL_TWIN_OFF, args.observed_off_archive)) if path is not None},
                runtime_config=args.runtime_config, authority_directory=args.authority_directory,
                bundle_directory=args.bundle_directory, reviewed_answers=reviewed_answers,
            ))
        rendered = json.dumps(report, ensure_ascii=False, sort_keys=True, allow_nan=False)
        if output is None:
            print(rendered)
        else:
            with output.open("x", encoding="utf-8") as handle:
                print(rendered, file=handle)
    except (ArtifactRejectedError, OSError, ValueError, TypeError, KeyError) as error:
        print(json.dumps({"status": CASE_REVIEW_REQUEST_REJECTED, "exception_kind": type(error).__name__}))
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
