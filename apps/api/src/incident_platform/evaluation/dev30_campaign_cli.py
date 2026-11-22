"""One DEV30 diagnostic entrypoint for full matrix, source preflight and archive views.

Diagnostics are not frozen runtime contracts. Native8 inspection uses the builtin
original-owner verifier in inspection-only mode; it never dispatches a model.
"""

import argparse
import asyncio
import json
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from typing import TextIO

from pydantic import TypeAdapter

from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.contracts.raw_evidence import RawSourceError
from incident_platform.evaluation.b3_failure_analysis import B3AttemptInspection
from incident_platform.evaluation.campaign_coverage import (
    inspect_native_b4_campaign_archive,
    inspect_native_campaign_archive,
    native_metric_coverage,
)
from incident_platform.evaluation.dev30_gold import (
    RETAINED_GOLD3_REVIEWS,
    Dev30GoldSelection,
    RetainedGold3ReviewSource,
    load_dev30_gold,
)
from incident_platform.evaluation.dev30_observed_coverage import observed_campaign_report
from incident_platform.evaluation.dev30_scoring import (
    NativeDecisionDiagnostic,
    score_dev30_b4_attempt,
    score_dev30_common_attempt,
    score_dev30_output,
)
from incident_platform.experiments.benchmark_config import ExperimentConfigV6
from incident_platform.experiments.dev30_campaign import (
    CONDITIONS,
    Dev30CampaignMatrix,
    NativeConditionBatch,
    campaign_matrix,
    read_native_batches,
    validate_native_batches,
)
from incident_platform.experiments.dev30_source_binding import bind_dev30_sources
from incident_platform.experiments.observed_native_archive import (
    InspectedObservedArchive,
    inspect_observed_archive,
)
from incident_platform.experiments.observed_native_plan import (
    DEV30_B4_PILOT_CASES,
    dev30_campaign_scope,
    read_observed_plans,
    validate_observed_plans,
)
from incident_platform.experiments.observed_native_records import (
    ObservedNativeConfig,
    ObservedNativePlan,
)
from incident_platform.scenario.model import ScenarioDefinition


def _diagnostic_json(value: NativeDecisionDiagnostic) -> object:
    return TypeAdapter(NativeDecisionDiagnostic).dump_python(value, mode="json")


def _scoped_observed_matrix(
    matrix: Dev30CampaignMatrix, by_condition: dict[str, ObservedNativePlan],
) -> Dev30CampaignMatrix:
    """Select only the fixed catalog entries named by an independently verified suite."""
    if dev30_campaign_scope(by_condition["on"].configs[0].suite_id) != "dev30-b4-pilot-r1":
        return matrix
    cases = tuple(case for case in matrix.cases if case.case_id in DEV30_B4_PILOT_CASES)
    if {case.case_id for case in cases} != DEV30_B4_PILOT_CASES or len(cases) != len(DEV30_B4_PILOT_CASES):
        raise ValueError("frozen B4 pilot cases are missing from the requested catalog")
    return replace(matrix, cases=cases)


def _pilot_report_scope(report: dict[str, object], matrix: Dev30CampaignMatrix) -> None:
    report["campaign_scope"] = "dev30-b4-pilot-r1"
    report["selected_case_count"] = len(matrix.cases)
    report["planned_original_cells"] = len(matrix.cells)
    report["planned_b4_paired_cases"] = len(matrix.cases) * len(matrix.repetitions)


def _observed_plans_for_matrix(
    root: Path, matrix: Dev30CampaignMatrix, plans: tuple[ObservedNativePlan, ...],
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
    root: Path, matrix: Dev30CampaignMatrix, plans: tuple[ObservedNativePlan, ...], *,
    archives: dict[str, Path], runtime_config: Path | None,
    authority_directory: Path | None, bundle_directory: Path | None,
    gold: Dev30GoldSelection,
) -> dict[str, object]:
    """Inspect explicitly selected original checkpoints; never guess a latest file."""
    by_condition = _observed_plans_for_matrix(root, matrix, plans)
    if not set(archives) <= set(CONDITIONS):
        raise ValueError("unknown observed archive condition")
    if archives and (runtime_config is None or authority_directory is None or bundle_directory is None):
        raise ValueError("original archive inspection requires explicit builtin runtime/authority/bundle installation")
    scoped = _scoped_observed_matrix(matrix, by_condition)
    cases = {case.case_id: case for case in scoped.cases}

    def source(config: ObservedNativeConfig) -> ScenarioDefinition:
        return cases[config.scenario.scenario_instance_id].scenario

    inspected: dict[str, InspectedObservedArchive] = {}
    for condition, path in archives.items():
        if not path.is_dir():
            raise ValueError("explicit original checkpoint archive does not exist")
        assert runtime_config is not None and authority_directory is not None and bundle_directory is not None
        # The lazy builtin path is never installed for missing archives and has an
        # explicit contract forbidding provider credential/adapter setup in this
        # mode. Existing canonical DB access remains required for owned proofs.
        from incident_platform.experiments.observed_runtime_installation import (
            install_observed_campaign,
        )
        installation = await install_observed_campaign(
            plan=by_condition[condition], repository_root=root,
            authority_directory=authority_directory, bundle_directory=bundle_directory,
            runtime_config=runtime_config, b4_admission=None, inspection_only=True,
        )
        try:
            inspected[condition] = await inspect_observed_archive(
                path, expected_plan=by_condition[condition], source=source,
                verify_owned_artifacts=installation.verify_owned_artifacts,
            )
        finally:
            await installation.close()
    result = observed_campaign_report(scoped, plans=by_condition, inspected=inspected, gold=gold)
    if scoped is not matrix:
        _pilot_report_scope(result, scoped)
    result["original_archive_paths"] = {condition: str(path) for condition, path in archives.items()}
    return result


def write_matrix(matrix: Dev30CampaignMatrix, handle: TextIO) -> None:
    """Human-readable candidate inventory; never an ExperimentConfig or freeze receipt."""
    print("# DEV diagnostic matrix; not frozen configs, execution approval or EVAL", file=handle)
    print("model_key\tdt_condition\tcase_id\tfamily\tevidence_variant\trepetition\tbaseline", file=handle)
    for cell in matrix.cells:
        print(cell.model_key, cell.condition, cell.case.case_id, cell.case.family,
              cell.case.evidence_variant, cell.repetition_index, cell.configuration,
              sep="\t", file=handle)


def source_preflight(root: Path, matrix: Dev30CampaignMatrix) -> dict[str, object]:
    """Probe legacy config6/7 source compatibility, without ingestion or provider setup.

    Observed8 preflight has its own exact plan validation and does not invoke this
    intentionally rejecting legacy receipt-family guard.
    """
    sources = []
    for condition in CONDITIONS:
        for case in matrix.cases:
            bound = bind_dev30_sources(root, case.case_id, condition)
            try:
                bound.require_native_source_compatibility()
            except RawSourceError as error:
                # This is an explicit incompatibility, not an execution failure.
                code = error.code
            else:
                code = None
            sources.append({
                "dt_condition": condition, "case_id": case.case_id,
                "source_profile_sha256": bound.source_profile_sha256,
                "sop": bound.sop.model_dump(mode="json"), "selected_step_ids": list(bound.step_ids),
                "dt_query_count": len(bound.available_queries),
                "native_source_admission": code is None, "blocker": code,
            })
    return {
        "scope": "legacy-config6-config7-source-compatibility-not-execution",
        "model_key": matrix.model_key, "planned_original_cells": len(matrix.cells),
        "planned_per_dt_condition": len(matrix.cells) // 2,
        "repetition_indices": list(matrix.repetitions),
        "repeat_reliability": None,
        "repeat_reliability_reason": "no executed repeated outcomes or approved campaign reliability analysis",
        "sources": sources,
        "live_ready": False,
        "remaining_gates": [
            "legacy config6/config7 cannot consume source2/output4; select the exact observed8 successor lane",
            "new campaign provider/effective-settings/budget and source-profile approval",
            "B1-B3 DEV execution and failure analysis before B4 policy approval/dispatch",
            "native task oracle and approved metric adapters where unavailable",
        ],
    }


async def inspect_campaign(
    matrix: Dev30CampaignMatrix, batches: tuple[NativeConditionBatch, ...],
    archives: Path, b4_runs: tuple[tuple[str, str, str], ...],
    *, gold: Dev30GoldSelection | None = None,
) -> dict[str, object]:
    """Join original verified observations outside immutable native archives."""
    selected = validate_native_batches(matrix, batches)
    planned: dict[tuple[str, str], list[str]] = {}
    allowed = {(batch.condition, config.config_id) for batch in batches for config in batch.b4}
    for condition, config_id, run_id in b4_runs:
        key = condition, config_id
        if key not in allowed or run_id in planned.get(key, []):
            raise ValueError("B4 attempt selection is outside the independent plan or repeats")
        planned.setdefault(key, []).append(run_id)
    cases = {case.case_id: case for case in matrix.cases}
    rows: dict[tuple[str, str, int, str], dict[str, object]] = {}
    manifests: list[dict[str, object]] = []
    for condition in CONDITIONS:
        batch = selected[condition]
        path = archives / ("dt-" + condition) / "common"
        if path.exists():
            def source(config: ExperimentConfigV6) -> ScenarioDefinition:
                return cases[config.scenario.scenario_instance_id].scenario

            view = await inspect_native_campaign_archive(path, expected_plan=batch.common, source=source)
            manifests.append({"condition": condition, "family": "manifest5",
                              "path": str(path), "sha256": view.manifest_sha256,
                              "original_total_usage": view.manifest_total_attempt_usage.model_dump(mode="json")})
            for cell in view.cells:
                config = cell.accounting.config
                key = (condition, config.scenario.scenario_instance_id,
                       config.repetition_index, config.configuration)
                rows[key] = {
                    "config_id": config.config_id, "status": cell.accounting.status,
                    "resolved_run_id": cell.accounting.resolved_run_id,
                    "reservation": (cell.accounting.reservation.model_dump(mode="json")
                                    if cell.accounting.reservation is not None else None),
                    "attempts": [{"original_record": attempt.original.record.model_dump(mode="json"),
                                  "artifacts": [asdict(ref) for ref in attempt.references],
                                  "b3_stages": (TypeAdapter(B3AttemptInspection).dump_python(
                                      attempt.b3_stages, mode="json",
                                  ) if attempt.b3_stages else None),
                                  "stage_unavailable_reason": attempt.stage_unavailable_reason}
                                 for attempt in cell.attempts],
                }
                if gold is not None:
                    diagnostics = [
                        _diagnostic_json(score_dev30_common_attempt(attempt.original, gold))
                        for attempt in cell.attempts
                    ]
                    if cell.accounting.reservation is not None:
                        reservation = cell.accounting.reservation
                        diagnostics.append(_diagnostic_json(score_dev30_output(
                            gold, case_id=config.scenario.scenario_instance_id,
                            scenario_version=config.scenario.scenario_version,
                            run_id=reservation.run_id, incident_id=None, execution_status="pending",
                            retry_of_run_id=reservation.retry_of_run_id, expected_basis=None,
                            candidate=None, accepted_output=None, acceptance_outcome=None,
                        )))
                    rows[key]["decision_diagnostics"] = diagnostics
        for config in batch.b4:
            path = archives / ("dt-" + condition) / "b4" / config.config_id
            if not path.exists():
                continue
            run_ids = planned.get((condition, config.config_id))
            if not run_ids:
                raise ValueError("existing B4 archive requires independently supplied planned run IDs")
            case = cases[config.reference_b3.scenario.scenario_instance_id]
            b4 = inspect_native_b4_campaign_archive(
                path, expected_config=config, expected_source=case.scenario,
                planned_run_ids=tuple(run_ids),
            )
            manifests.append({"condition": condition, "family": "manifest7",
                              "path": str(path), "sha256": b4.manifest_sha256})
            key = (condition, case.case_id, config.reference_b3.repetition_index, "B4")
            rows[key] = {
                "config_id": config.config_id,
                "status": "original_b4_inventory" if b4.attempts else "missing_or_unexecuted",
                "planned_run_ids": list(b4.planned_run_ids),
                "missing_run_ids": list(b4.missing_or_unexecuted),
                "attempts": [{"original_record": attempt.original.model_dump(mode="json"),
                              "artifacts": [asdict(ref) for ref in attempt.references],
                              "b4_stages": None, "stage_unavailable_reason": attempt.stage_unavailable_reason}
                             for attempt in b4.attempts],
            }
            if gold is not None:
                rows[key]["decision_diagnostics"] = [
                    _diagnostic_json(score_dev30_b4_attempt(attempt, config, gold))
                    for attempt in b4.attempts
                ] + [
                    _diagnostic_json(score_dev30_output(
                        gold, case_id=case.case_id, scenario_version=case.scenario_version,
                        run_id=run_id, incident_id=None, execution_status="missing_or_unexecuted",
                        retry_of_run_id=None, expected_basis=None,
                        candidate=None, accepted_output=None, acceptance_outcome=None,
                    )) for run_id in b4.missing_or_unexecuted
                ]
    complete = []
    for cell in matrix.cells:
        key = (cell.condition, *cell.key)
        config = selected[cell.condition].configurations()[cell.key]
        original = rows.get(key, {"config_id": config.config_id,
                                  "status": "missing_or_unexecuted", "attempts": []})
        if gold is not None and not original.get("decision_diagnostics"):
            original["decision_diagnostics"] = [_diagnostic_json(score_dev30_output(
                gold, case_id=cell.case.case_id, scenario_version=cell.case.scenario_version,
                run_id=None, incident_id=None, execution_status="missing_or_unexecuted",
                retry_of_run_id=None, expected_basis=None, candidate=None,
                accepted_output=None, acceptance_outcome=None,
            ))]
        complete.append({"model_key": cell.model_key, "dt_condition": cell.condition,
                         "case_id": cell.case.case_id, "family": cell.case.family,
                         "evidence_variant": cell.case.evidence_variant,
                         "repetition_index": cell.repetition_index,
                         "configuration": cell.configuration, **original})
    paired_inventory = []
    indexed_rows = {(cell.condition, *cell.key): row
                    for cell, row in zip(matrix.cells, complete, strict=True)}
    for cell in matrix.cells:
        if cell.condition != "on":
            continue
        paired_inventory.append({
            "case_id": cell.case.case_id, "repetition_index": cell.repetition_index,
            "configuration": cell.configuration,
            "on_config_id": indexed_rows[("on", *cell.key)]["config_id"],
            "off_config_id": indexed_rows[("off", *cell.key)]["config_id"],
            "on_status": indexed_rows[("on", *cell.key)]["status"],
            "off_status": indexed_rows[("off", *cell.key)]["status"],
            "quality_effect": None,
            "quality_effect_reason": "pilot class agreement is not native full-task correctness",
        })
    return {
        "scope": "structural-original-observations-only; not an approved score/release artifact",
        "planned_original_cells": len(matrix.cells), "cells": complete, "manifests": manifests,
        "cell_status_counts": dict(Counter(str(row["status"]) for row in complete)),
        "metric_coverage": [asdict(item) for item in native_metric_coverage()],
        "dt_paired_inventory": paired_inventory,
        "gold_review_scope": gold.review_scope if gold is not None else None,
        "native_dev30_source_adoption": None,
        "native_dev30_source_adoption_reason": "source-v2 consumer contract not yet adopted",
        "task_scores": None,
        "task_scores_reason": "no approved native output3 task oracle",
        "paired_effects": None,
        "paired_effects_reason": "no native quality scores or DEV30 statistical adaptation",
        "reliability": None,
        "reliability_reason": "no approved campaign repeated-outcome analysis",
    }


def main(argv: list[str] | None = None) -> None:
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "preflight", "inspect", "export", "score"))
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--repetition", required=True, type=int, action="append")
    parser.add_argument("--native-plans", type=Path)
    parser.add_argument("--native-family", choices=("legacy", "observed8"), default="legacy")
    parser.add_argument("--archives", type=Path)
    parser.add_argument("--observed-on-archive", type=Path)
    parser.add_argument("--observed-off-archive", type=Path)
    parser.add_argument("--runtime-config", type=Path)
    parser.add_argument("--authority-directory", type=Path)
    parser.add_argument("--bundle-directory", type=Path)
    parser.add_argument("--b4-run", nargs=3, action="append", default=[],
                        metavar=("DT_CONDITION", "CONFIG_ID", "RUN_ID"))
    parser.add_argument("--output", type=Path, help="New diagnostic file outside repository")
    args = parser.parse_args(argv)
    try:
        root = args.repo.resolve(strict=True)
        output = None
        if args.output is not None:
            output = args.output.parent.resolve(strict=True) / args.output.name
            if output.is_relative_to(root) or output.exists() or output.is_symlink():
                raise ValueError("diagnostic output must be new and outside the repository")
        matrix = campaign_matrix(root, model_key=args.model_key, repetitions=tuple(args.repetition))
        if args.command == "plan":
            if output is None:
                write_matrix(matrix, sys.stdout)
            else:
                with output.open("x", encoding="utf-8") as handle:
                    write_matrix(matrix, handle)
            return
        report: dict[str, object]
        if args.native_family == "observed8":
            if args.native_plans is None:
                raise ValueError("observed inspection/preflight requires independently frozen plan8 files")
            if args.archives is not None or args.b4_run:
                raise ValueError("observed8 uses explicit condition checkpoint paths, not legacy archive selectors")
            observed_plans = read_observed_plans(args.native_plans)
            if args.command == "preflight":
                checked = _observed_plans_for_matrix(root, matrix, observed_plans)
                report = {
                    "scope": "independent-observed8-plan-validation-only",
                    "planned_original_cells": sum(len(plan.configs) for plan in observed_plans),
                    "native_family": "config8/run8/manifest8/output4",
                    "model_key": matrix.model_key,
                    "runtime_admission": None,
                    "runtime_admission_reason": "provider, storage and owned execution have not been installed",
                    "conditions": [{"condition": plan.configs[0].dt_condition,
                                    "model": plan.configs[0].common_factors.model.model_dump(mode="json"),
                                    "source_profile_sha256": plan.configs[0].common_factors.source_profile_sha256}
                                   for plan in observed_plans],
                }
                scoped = _scoped_observed_matrix(matrix, checked)
                if scoped is not matrix:
                    _pilot_report_scope(report, scoped)
            else:
                # inspect_observed_campaign independently validates the complete
                # matrix before installing any owner. Do not repeat that expensive
                # source validation here.
                gold = load_dev30_gold(root, review_source=RetainedGold3ReviewSource(root),
                    review_ids=tuple(row[0] for row in RETAINED_GOLD3_REVIEWS),
                    content_author_ids=frozenset({"automated-dev8-gold-author"}))
                report = asyncio.run(inspect_observed_campaign(
                    root, matrix, observed_plans,
                    archives={condition: path for condition, path in (
                        ("on", args.observed_on_archive), ("off", args.observed_off_archive)) if path is not None},
                    runtime_config=args.runtime_config, authority_directory=args.authority_directory,
                    bundle_directory=args.bundle_directory, gold=gold,
                ))
        else:
            if args.observed_on_archive is not None or args.observed_off_archive is not None:
                raise ValueError("observed checkpoint paths require explicit observed8 family")
            batches = read_native_batches(args.native_plans) if args.native_plans else None
            if batches is not None:
                validate_native_batches(matrix, batches)
            if args.command == "preflight":
                report = source_preflight(root, matrix)
                report["native_plans_supplied"] = batches is not None
            else:
                if batches is None or args.archives is None:
                    raise ValueError("inspect/export require independent native plans and archive directory")
                gold = load_dev30_gold(
                    root, review_source=RetainedGold3ReviewSource(root),
                    review_ids=tuple(row[0] for row in RETAINED_GOLD3_REVIEWS),
                    content_author_ids=frozenset({"automated-dev8-gold-author"}),
                ) if args.command == "score" else None
                report = asyncio.run(inspect_campaign(
                    matrix, batches, args.archives,
                    tuple((row[0], row[1], row[2]) for row in args.b4_run),
                    gold=gold,
                ))
        rendered = json.dumps(report, ensure_ascii=False, sort_keys=True, allow_nan=False)
        if output is None:
            print(rendered)
        else:
            with output.open("x", encoding="utf-8") as handle:
                print(rendered, file=handle)
        if args.command == "preflight" and args.native_family == "legacy":
            raise SystemExit(2)  # Current source-v2 integration is explicitly unadmitted.
    except (ArtifactRejectedError, OSError, ValueError, TypeError, KeyError) as error:
        print(json.dumps({"status": "rejected", "exception_kind": type(error).__name__}))
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
