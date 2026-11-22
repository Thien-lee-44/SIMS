"""Non-authoritative, exact source-compatibility diagnostics; never quality metrics."""

from collections.abc import Mapping
from typing import Annotated, Literal, Self

import rfc8785
from pydantic import Field, StrictInt, model_validator

from incident_platform.contracts.envelope import check_envelope
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.raw_evidence import (
    Digest,
    RawRecord,
    RawSourceError,
    raw_documents_equal,
)
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.scenario.model import EvidenceVariant
from incident_platform.scenario.scheduler import ReplayStatus, SubmissionStatus
from incident_platform.sop.development_profile import (
    DevelopmentSourceProfile,
    InstalledDevelopmentProfile,
)
from incident_platform.sop.location_definition import load_sop_definition_v2
from incident_platform.sop.location_models import RawSopEvaluationV2, SopEvaluationV2


class IngestionDiagnostic(RawRecord):
    event_id: StableId
    status: SubmissionStatus


class RepresentationDiagnostic(RawRecord):
    representation: Literal["raw", "state"]
    run_id: StableId
    ingestion_status: ReplayStatus
    outcomes: tuple[IngestionDiagnostic, ...]
    canonical_evidence_sha256: tuple[Digest, ...]
    evaluation: RawSopEvaluationV2 | SopEvaluationV2 | None
    failure_code: str | None

    @model_validator(mode="after")
    def _shape(self) -> Self:
        if (self.evaluation is None) != (self.failure_code is not None):
            raise ValueError("missing evaluation requires a failure diagnostic")
        if self.evaluation is not None and (
            isinstance(self.evaluation, RawSopEvaluationV2) != (self.representation == "raw")
        ):
            raise ValueError("evaluation representation differs from its diagnostic")
        if self.evaluation is not None:
            if self.ingestion_status != "completed":
                raise ValueError("failed ingestion cannot claim a completed source assessment")
            actual_run = (
                self.evaluation.selection.scope.selection.run_id
                if isinstance(self.evaluation, RawSopEvaluationV2)
                else self.evaluation.selection.state.run_id
            )
            if self.run_id != actual_run:
                raise ValueError("assessment belongs to another ingestion run")
            if (
                isinstance(self.evaluation, RawSopEvaluationV2)
                and tuple(
                    e.retained_record_sha256 for e in self.evaluation.selection.scope.evidence
                )
                != self.canonical_evidence_sha256
            ):
                raise ValueError("raw normalized evidence digests differ from source scope")
        return self


def finding_signature(value: RepresentationDiagnostic) -> bytes | None:
    if value.evaluation is None:
        return None
    # JSON scalar types matter: true must not compare equal to numeric 1.
    return rfc8785.dumps(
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
    scenario_version: StableId
    variant: EvidenceVariant
    raw: RepresentationDiagnostic
    state: RepresentationDiagnostic
    parity: Literal["equal_findings", "different_findings", "unavailable"]


class DevelopmentSourceReport(RawRecord):
    schema_id: Literal["dev_source_profile_report"]
    schema_version: Literal["1.0.0"]
    purpose: Literal["source_compatibility_only_not_model_quality_or_access_authority"]
    original_profile_sha256: Digest
    profile: DevelopmentSourceProfile
    planned_cases: Literal[48]
    model_execution: Literal["not_requested"]
    rows: Annotated[tuple[CaseCompatibility, ...], Field(min_length=48, max_length=48)]
    applicability_counts: dict[str, Annotated[StrictInt, Field(ge=0)]]

    @model_validator(mode="after")
    def _matrix(self) -> Self:
        from incident_platform.scenario.variants import EVIDENCE_VARIANTS

        expected = {
            (c.scenario_id, c.scenario_version, v)
            for c in self.profile.cases
            for v in EVIDENCE_VARIANTS
        }
        actual = {(r.scenario_id, r.scenario_version, r.variant) for r in self.rows}
        if actual != expected or len(actual) != len(self.rows):
            raise ValueError("diagnostic rows must cover each planned base/condition exactly once")
        counts = {"applicable": 0, "unknown": 0, "not_applicable": 0}
        cases = {(c.scenario_id, c.scenario_version): c for c in self.profile.cases}
        inventories: dict[tuple[str, str], tuple[tuple[str, ...], ...]] = {}
        for row in self.rows:
            if row.raw.representation != "raw" or row.state.representation != "state":
                raise ValueError("case representation slots disagree")
            expected_parity = "unavailable"
            if row.raw.evaluation is not None and row.state.evaluation is not None:
                expected_parity = (
                    "equal_findings"
                    if finding_signature(row.raw) == finding_signature(row.state)
                    and row.raw.canonical_evidence_sha256 == row.state.canonical_evidence_sha256
                    else "different_findings"
                )
            if row.parity != expected_parity:
                raise ValueError("parity label differs from actual included findings")
            case = cases[(row.scenario_id, row.scenario_version)]
            for diagnostic in (row.raw, row.state):
                if diagnostic.evaluation is not None:
                    evaluation = diagnostic.evaluation
                    if tuple(step.step_id for step in evaluation.steps) != case.step_ids:
                        raise ValueError(
                            "evaluated step inventory differs from frozen case profile"
                        )
                    inventory = tuple(
                        tuple(f.requirement_id for f in step.requirements)
                        for step in evaluation.steps
                    )
                    if any(len(ids) != len(set(ids)) for ids in inventory):
                        raise ValueError("evaluated requirement identities must be unique per step")
                    key = (case.scenario_id, case.scenario_version)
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
                        raise ValueError("assessment selection differs from frozen case profile")
            if row.raw.evaluation is not None:
                for step in row.raw.evaluation.steps:
                    counts[step.applicability] += 1
        if counts != self.applicability_counts:
            raise ValueError("counts differ from actual raw findings")
        return self


def load_development_source_report(raw: str | bytes) -> DevelopmentSourceReport:
    doc = strict_json_loads(raw)
    if not isinstance(doc, Mapping):
        raise RawSourceError("NOT_AN_OBJECT", "report must be an object")
    check_envelope(doc, "dev_source_profile_report", frozenset({"1.0.0"}))
    return DevelopmentSourceReport.model_validate(doc)


def check_owned_report_inventory(
    report: DevelopmentSourceReport, installed: InstalledDevelopmentProfile
) -> None:
    """Check completeness against already independently installed original SOP bytes.

    Reader-only cross-row consistency cannot establish original requirement inventory.
    This replay boundary consumes its own installation, not a report-supplied grant.
    """
    if (
        report.original_profile_sha256 != installed.original_profile_sha256
        or not raw_documents_equal(report.profile, installed.document)
    ):
        raise RawSourceError("PROFILE_SOURCE_MISMATCH", "report differs from owned installation")
    expected = {}
    for case, raw in zip(installed.document.cases, installed.sop_bytes, strict=True):
        sop = load_sop_definition_v2(raw)
        steps = {step.step_id: step for step in sop.steps}
        expected[(case.scenario_id, case.scenario_version)] = tuple(
            (identity, tuple(r.requirement_id for r in steps[identity].requirements))
            for identity in case.step_ids
        )
    for row in report.rows:
        for diagnostic in (row.raw, row.state):
            if diagnostic.evaluation is None:
                continue
            actual = tuple(
                (step.step_id, tuple(f.requirement_id for f in step.requirements))
                for step in diagnostic.evaluation.steps
            )
            if actual != expected[(row.scenario_id, row.scenario_version)]:
                raise RawSourceError(
                    "PROFILE_REQUIREMENT_MISMATCH",
                    "evaluated requirements differ from original owned SOP inventory",
                )
