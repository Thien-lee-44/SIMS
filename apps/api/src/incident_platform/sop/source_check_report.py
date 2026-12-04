"""Read source check reports and compare their findings with the approved SOP."""

from collections.abc import Mapping
from typing import Annotated, Literal, Self

from pydantic import Field, StrictInt, model_validator

from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.errors import NOT_AN_OBJECT
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.procedure_applicability import (
    SOP_APPLICABILITY_UNKNOWN,
    SOP_APPLIES,
    SOP_DOES_NOT_APPLY,
)
from incident_platform.contracts.raw_evidence import (
    PROFILE_SOURCE_MISMATCH,
    Digest,
    RawRecord,
    RawSourceError,
    raw_documents_equal,
)
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.scenario.model import EvidenceVariant
from incident_platform.scenario.scheduler import REPLAY_COMPLETED, ReplayStatus, SubmissionStatus
from incident_platform.sop.location_definition import load_case_source_procedure
from incident_platform.sop.location_models import RawCaseSopEvaluation, StateCaseSopEvaluation
from incident_platform.sop.source_profile import (
    CaseSourceProfile,
    InstalledCaseSources,
)


class EvidenceDeliveryStatus(RawRecord):
    event_id: StableId
    status: SubmissionStatus


class SourceCheckResult(RawRecord):
    representation: Literal["raw", "state"]
    run_id: StableId
    ingestion_status: ReplayStatus
    outcomes: tuple[EvidenceDeliveryStatus, ...]
    evidence_record_hashes: tuple[Digest, ...]
    evaluation: RawCaseSopEvaluation | StateCaseSopEvaluation | None
    failure_code: str | None

    @model_validator(mode="after")
    def _check_evaluation(self) -> Self:
        if (self.evaluation is None) != (self.failure_code is not None):
            raise ValueError("An evaluation or a failure code is required.")
        if self.evaluation is not None and (
            isinstance(self.evaluation, RawCaseSopEvaluation) != (self.representation == "raw")
        ):
            raise ValueError("The evaluation format differs from the reported format.")
        if self.evaluation is not None:
            if self.ingestion_status != REPLAY_COMPLETED:
                raise ValueError("failed ingestion cannot claim a completed source assessment")
            actual_run = (
                self.evaluation.selection.scope.selection.run_id
                if isinstance(self.evaluation, RawCaseSopEvaluation)
                else self.evaluation.selection.state.run_id
            )
            if self.run_id != actual_run:
                raise ValueError("assessment belongs to another ingestion run")
            if (
                isinstance(self.evaluation, RawCaseSopEvaluation)
                and tuple(
                    e.record_sha256 for e in self.evaluation.selection.scope.evidence
                )
                != self.evidence_record_hashes
            ):
                raise ValueError("raw normalized evidence digests differ from source scope")
        return self


def finding_signature(value: SourceCheckResult) -> bytes | None:
    if value.evaluation is None:
        return None
    # JSON scalar types matter: true must not compare equal to numeric 1.
    return write_stable_json(
        [
            (
                s.step_id,
                s.applicability,
                [(f.requirement_id, f.status, f.value, f.reason_code) for f in s.requirements],
            )
            for s in value.evaluation.steps
        ]
    )


class CaseCompatibility(RawRecord):
    scenario_id: StableId
    scenario_input_id: StableId
    variant: EvidenceVariant
    raw: SourceCheckResult
    state: SourceCheckResult
    parity: Literal["equal_findings", "different_findings", "unavailable"]


class CaseSourceReport(RawRecord):
    schema_id: Literal["case_source_check_report"]
    purpose: Literal["compare_case_sources"]
    original_profile_sha256: Digest
    profile: CaseSourceProfile
    planned_cases: Annotated[StrictInt, Field(gt=0)]
    model_execution: Literal["not_requested"]
    rows: Annotated[tuple[CaseCompatibility, ...], Field(min_length=1)]
    applicability_counts: dict[str, Annotated[StrictInt, Field(ge=0)]]

    @model_validator(mode="after")
    def _check_case_results(self) -> Self:
        from incident_platform.scenario.variants import EVIDENCE_VARIANTS

        expected = {
            (c.scenario_id, c.scenario_input_id, v)
            for c in self.profile.cases
            for v in EVIDENCE_VARIANTS
        }
        actual = {(r.scenario_id, r.scenario_input_id, r.variant) for r in self.rows}
        if actual != expected or len(actual) != len(self.rows) or self.planned_cases != len(expected):
            raise ValueError("Report each planned case and condition exactly once.")
        counts = {SOP_APPLIES: 0, SOP_APPLICABILITY_UNKNOWN: 0, SOP_DOES_NOT_APPLY: 0}
        cases = {(c.scenario_id, c.scenario_input_id): c for c in self.profile.cases}
        inventories: dict[tuple[str, str], tuple[tuple[str, ...], ...]] = {}
        for row in self.rows:
            if row.raw.representation != "raw" or row.state.representation != "state":
                raise ValueError("case representation slots disagree")
            expected_parity = "unavailable"
            if row.raw.evaluation is not None and row.state.evaluation is not None:
                expected_parity = (
                    "equal_findings"
                    if finding_signature(row.raw) == finding_signature(row.state)
                    and row.raw.evidence_record_hashes == row.state.evidence_record_hashes
                    else "different_findings"
                )
            if row.parity != expected_parity:
                raise ValueError("parity label differs from actual included findings")
            case = cases[(row.scenario_id, row.scenario_input_id)]
            for result in (row.raw, row.state):
                if result.evaluation is not None:
                    evaluation = result.evaluation
                    if tuple(step.step_id for step in evaluation.steps) != case.step_ids:
                        raise ValueError(
                            "The evaluated steps differ from the steps saved for this case."
                        )
                    inventory = tuple(
                        tuple(f.requirement_id for f in step.requirements)
                        for step in evaluation.steps
                    )
                    if any(len(ids) != len(set(ids)) for ids in inventory):
                        raise ValueError("evaluated requirement identities must be unique per step")
                    key = (case.scenario_id, case.scenario_input_id)
                    if inventories.setdefault(key, inventory) != inventory:
                        raise ValueError(
                            "requirement inventory differs across the same source case"
                        )
                    selection = evaluation.selection
                    if (
                        selection.step_ids != case.step_ids
                        or not raw_documents_equal(selection.sop, case.sop)
                        or tuple(c.query for c in selection.contexts)
                        != tuple(q.query for q in case.location_queries)
                    ):
                        raise ValueError("The check used different sources than the ones saved for this case.")
            if row.raw.evaluation is not None:
                for step in row.raw.evaluation.steps:
                    counts[step.applicability] += 1
        if counts != self.applicability_counts:
            raise ValueError("counts differ from actual raw findings")
        return self


def load_case_source_report(raw: str | bytes) -> CaseSourceReport:
    doc = strict_json_loads(raw)
    if not isinstance(doc, Mapping):
        raise RawSourceError(NOT_AN_OBJECT, "report must be an object")
    return CaseSourceReport.model_validate(doc)


def check_report_requirements(
    report: CaseSourceReport, installed: InstalledCaseSources
) -> None:
    """Check each reported requirement against the approved SOP for that case."""
    if (
        report.original_profile_sha256 != installed.original_profile_sha256
        or not raw_documents_equal(report.profile, installed.document)
    ):
        raise RawSourceError(PROFILE_SOURCE_MISMATCH, "The report does not match the installed source settings.")
    expected = {}
    for case, raw in zip(installed.document.cases, installed.sop_bytes, strict=True):
        sop = load_case_source_procedure(raw)
        steps = {step.step_id: step for step in sop.steps}
        expected[(case.scenario_id, case.scenario_input_id)] = tuple(
            (identity, tuple(r.requirement_id for r in steps[identity].requirements))
            for identity in case.step_ids
        )
    for row in report.rows:
        for result in (row.raw, row.state):
            if result.evaluation is None:
                continue
            actual = tuple(
                (step.step_id, tuple(f.requirement_id for f in step.requirements))
                for step in result.evaluation.steps
            )
            if actual != expected[(row.scenario_id, row.scenario_input_id)]:
                raise RawSourceError(
                    "PROFILE_REQUIREMENT_MISMATCH",
                    "The checked requirements differ from the original SOP requirement list.",
                )
