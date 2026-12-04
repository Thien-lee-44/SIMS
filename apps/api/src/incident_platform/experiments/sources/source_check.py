"""Send test case evidence through intake and check which sources it can reach."""

import argparse
from datetime import datetime
from itertools import count
from pathlib import Path
from typing import Literal

from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.contracts.procedure_applicability import (
    SOP_APPLICABILITY_UNKNOWN,
    SOP_APPLIES,
    SOP_DOES_NOT_APPLY,
)
from incident_platform.contracts.raw_evidence import (
    ALL_SAVED_EVIDENCE,
    PROFILE_SOURCE_MISMATCH,
    RawSelectionKey,
    RawSourceError,
    bind_raw_evidence,
)
from incident_platform.digital_twin.context_interfaces import (
    ContextAccessDenied,
    ContextDependencyUnavailable,
)
from incident_platform.digital_twin.context_model import ContextQuery
from incident_platform.digital_twin.context_service import ContextService
from incident_platform.digital_twin.raw_context import RawContextQuery, RawContextService
from incident_platform.evidence.loader import dump_evidence
from incident_platform.ingestion.service import (
    EvidenceIngestionService,
    InMemoryEvidenceStore,
)
from incident_platform.scenario.catalog import (
    ValidatedCatalog,
    load_seed_catalog,
    select_scenario_inputs,
)
from incident_platform.scenario.loader import load_scenario_base_json
from incident_platform.scenario.model import EvidenceVariant
from incident_platform.scenario.runner import RunRequest, run_scenario
from incident_platform.scenario.scheduler import REPLAY_COMPLETED, ReplayConfig
from incident_platform.scenario.variants import EVIDENCE_VARIANTS
from incident_platform.sop.evaluation_sources import EvidenceSourceRef
from incident_platform.sop.location_evaluation import RawCaseSopService, StateCaseSopService
from incident_platform.sop.location_models import (
    RawCaseContextClaim,
    RawCaseSopEvaluation,
    RawCaseSourceSelection,
    StateCaseContextClaim,
    StateCaseSopEvaluation,
    StateCaseSourceSelection,
)
from incident_platform.sop.source_check_inputs import (
    RawReplayPolicy,
    ReplayReadPolicy,
    ReplaySources,
    ScenarioEvidenceReader,
    StateReplayPolicy,
    map_reference,
)
from incident_platform.sop.source_check_report import (
    CaseCompatibility,
    CaseSourceReport,
    EvidenceDeliveryStatus,
    SourceCheckResult,
    check_report_requirements,
    finding_signature,
)
from incident_platform.sop.source_profile import (
    InstalledCaseSources,
    case_source_path,
    install_case_sources,
)
from incident_platform.state.assembly import create_initial_incident_state
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.delta import DeltaActor
from incident_platform.state.evidence_session import EvidenceStateSession
from incident_platform.state.json_bytes import incident_state_json_bytes
from incident_platform.state.model import RISK_UNKNOWN, RiskSeverity, RoutingMetadata


def _state_session(run_id: str, incident_id: str, instant: str) -> EvidenceStateSession:
    initial = create_initial_incident_state(
        run_id=run_id,
        incident_id=incident_id,
        hypotheses=(),
        evidence_refs=(),
        conflicts=(),
        mandatory_missing_information=(),
        sop_applicability=(),
        digital_twin_context_refs=(),
        current_plan=(),
        recommendation_verification=None,
        risk_severity=RiskSeverity(assessment=RISK_UNKNOWN),
        routing_metadata=RoutingMetadata(
            rule_set="check_case_sources", retrieval_count=0, replan_count=0
        ),
    )
    ids = count()
    return EvidenceStateSession(
        initial,
        actor=DeltaActor(kind="service", actor_id="case-source-reader", role=None),
        new_delta_id=lambda: f"{run_id}-delta-{next(ids)}",
        created_at=lambda: instant,
    )


async def replay_representation(
    installed: InstalledCaseSources,
    catalog: ValidatedCatalog,
    case_index: int,
    variant: EvidenceVariant,
    representation: Literal["raw", "state"],
) -> SourceCheckResult:
    case = installed.document.cases[case_index]
    variant_index = EVIDENCE_VARIANTS.index(variant)
    run_id = f"compat-{case_index}-{variant_index}-{representation}"
    incident_id = f"compat-incident-{case_index}"
    instant = installed.document.replay_origin
    # Only the state branch builds an incident state.
    state_session = (
        _state_session(run_id, incident_id, instant) if representation == "state" else None
    )
    store = InMemoryEvidenceStore()
    sender = state_session if state_session is not None else EvidenceIngestionService(store)
    replay = await run_scenario(
        catalog,
        RunRequest(case.scenario_id, case.scenario_input_id, variant),
        sender,
        ReplayConfig(datetime.fromisoformat(instant), "unpaced"),
        new_run_id=lambda: run_id,
    )
    records = (
        state_session.history.stored_evidence_records
        if state_session is not None
        else tuple(a.record for a in store.accepted)
    )
    raw_records = tuple(write_stable_json(dump_evidence(record)) for record in records)
    outputs = tuple(
        EvidenceDeliveryStatus(event_id=o.event_id, status=o.result.status) for o in replay.outcomes
    )
    digests = tuple(hash_bytes(raw) for raw in raw_records)
    evaluation: RawCaseSopEvaluation | StateCaseSopEvaluation | None = None
    failure: str | None = None
    if replay.execution_status != REPLAY_COMPLETED:
        failure = replay.failure_class or replay.execution_status
    else:
        try:
            state = state_session.current_state if state_session is not None else None
            binding = bind_incident_state(state) if state is not None else None
            sources = ReplaySources(
                installed.root,
                case_index,
                installed.original_profile_sha256,
                (binding, incident_state_json_bytes(state))
                if binding is not None and state is not None
                else None,
                {(run_id, r.evidence_id): raw for r, raw in zip(records, raw_records, strict=True)},
            )
            ids = count()
            if representation == "raw":
                key = RawSelectionKey(
                    run_id=run_id,
                    incident_id=incident_id,
                    selection_id="all-delivered",
                    selection_policy_id=ALL_SAVED_EVIDENCE,
                )
                evidence_reader = ScenarioEvidenceReader(key, raw_records)
                scope = bind_raw_evidence(key, evidence_reader)
                policy = ReplayReadPolicy(
                    installed.root,
                    case_index,
                    installed.original_profile_sha256,
                    run_id,
                    scope,
                    None,
                )
                contexts = RawContextService(
                    evidence=evidence_reader,
                    sources=sources,
                    policy=RawReplayPolicy(policy),
                    clock=lambda: instant,
                    new_context_id=lambda: f"{run_id}-context-{next(ids)}",
                )
                claims = []
                for q in case.location_queries:
                    context = contexts.retrieve(RawContextQuery(scope=scope, query=q.query))
                    claims.append(
                        RawCaseContextClaim(context=sources.save_raw_context(context), query=q.query)
                    )
                evaluation = RawCaseSopService(
                    evidence=evidence_reader, sources=sources, contexts=contexts
                ).evaluate(
                    run_id + "-evaluation",
                    RawCaseSourceSelection(
                        scope=scope, sop=case.sop, step_ids=case.step_ids, contexts=tuple(claims)
                    ),
                )
            else:
                assert binding is not None
                policy = ReplayReadPolicy(
                    installed.root,
                    case_index,
                    installed.original_profile_sha256,
                    run_id,
                    None,
                    binding,
                )
                service = ContextService(
                    sources=sources,
                    policy=StateReplayPolicy(policy),
                    clock=lambda: instant,
                    new_context_id=lambda: f"{run_id}-context-{next(ids)}",
                )
                state_claims = []
                for q in case.location_queries:
                    query = ContextQuery.model_validate(
                        {
                            **q.query.model_dump(),
                            "state": binding,
                            "map_ref": map_reference(q.query.map_ref),
                        }
                    )
                    context_state = service.retrieve(query)
                    state_claims.append(
                        StateCaseContextClaim(
                            context=sources.save_state_context(context_state), query=q.query
                        )
                    )
                evaluation = StateCaseSopService(sources=sources, contexts=service).evaluate(
                    run_id + "-evaluation",
                    StateCaseSourceSelection(
                        state=binding,
                        sop=case.sop,
                        step_ids=case.step_ids,
                        contexts=tuple(state_claims),
                        evidence_sources=tuple(
                            EvidenceSourceRef(
                                schema_id=r.schema_id,
                                run_id=run_id,
                                evidence_id=r.evidence_id,
                            )
                            for r in records
                        ),
                    ),
                )
        except (
            ArtifactRejectedError,
            ValueError,
            OSError,
            RuntimeError,
            ContextAccessDenied,
            ContextDependencyUnavailable,
        ) as error:
            # Every planned row survives a dependency failure; no repair/retry or false success.
            failure = getattr(error, "code", type(error).__name__)
    return SourceCheckResult(
        representation=representation,
        run_id=run_id,
        ingestion_status=replay.execution_status,
        outcomes=outputs,
        evidence_record_hashes=digests,
        evaluation=evaluation,
        failure_code=failure,
    )


def install_case_replay(
    root: Path,
) -> tuple[InstalledCaseSources, ValidatedCatalog]:
    """Check that the scenario files match the exact copies named in the source profile."""
    installed = install_case_sources(root)
    catalog = select_scenario_inputs(
        load_seed_catalog(root / "scenarios"),
        tuple((case.scenario_id, case.scenario_input_id) for case in installed.document.cases),
    )
    actual_bases = {(s.base.scenario_id, s.base.scenario_input_id): s for s in catalog}
    for case, original in zip(installed.document.cases, installed.scenario_bytes, strict=True):
        # Keep optional evidence fields absent when the source leaves them out.
        actual = actual_bases[(case.scenario_id, case.scenario_input_id)]
        expected = load_scenario_base_json(original)
        actual_path = case_source_path(root, f"scenarios/{actual.file_path}")
        if (
            actual_path != case_source_path(root, case.scenario_file.path)
            or actual_path.read_bytes() != original
            or write_stable_json(actual.base.model_dump(mode="json", exclude_unset=True))
            != write_stable_json(expected.model_dump(mode="json", exclude_unset=True))
        ):
            raise RawSourceError(
                PROFILE_SOURCE_MISMATCH,
                "case files differ from the checked source data",
            )
    return installed, catalog


async def check_case_source_reads(
    installed: InstalledCaseSources,
    catalog: ValidatedCatalog,
    case_index: int,
    variant: EvidenceVariant,
) -> CaseCompatibility:
    """Replay the same scoped case using the native raw and State source services."""
    case = installed.document.cases[case_index]
    raw = await replay_representation(installed, catalog, case_index, variant, "raw")
    state = await replay_representation(installed, catalog, case_index, variant, "state")
    parity: Literal["equal_findings", "different_findings", "unavailable"] = "unavailable"
    if raw.evaluation is not None and state.evaluation is not None:
        parity = (
            "equal_findings"
            if finding_signature(raw) == finding_signature(state)
            and raw.evidence_record_hashes == state.evidence_record_hashes
            else "different_findings"
        )
    return CaseCompatibility(
        scenario_id=case.scenario_id,
        scenario_input_id=case.scenario_input_id,
        variant=variant,
        raw=raw,
        state=state,
        parity=parity,
    )


async def check_case_source_profile(root: Path) -> CaseSourceReport:
    installed, catalog = install_case_replay(root)
    rows = []
    counts = {SOP_APPLIES: 0, SOP_APPLICABILITY_UNKNOWN: 0, SOP_DOES_NOT_APPLY: 0}
    for index, _ in enumerate(installed.document.cases):
        for variant in EVIDENCE_VARIANTS:
            row = await check_case_source_reads(installed, catalog, index, variant)
            rows.append(row)
            if row.raw.evaluation is not None:
                for step in row.raw.evaluation.steps:
                    counts[step.applicability] += 1
    report = CaseSourceReport(
        schema_id="case_source_check_report",
        purpose="compare_case_sources",
        original_profile_sha256=installed.original_profile_sha256,
        profile=installed.document,
        planned_cases=len(rows),
        model_execution="not_requested",
        rows=tuple(rows),
        applicability_counts=counts,
    )
    check_report_requirements(report, installed)
    return report


def main() -> None:
    import asyncio

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = asyncio.run(check_case_source_profile(args.repository))
    with args.output.open("x", encoding="utf-8", newline="\n") as target:
        target.write(report.model_dump_json(indent=2) + "\n")
    if any(row.parity != "equal_findings" for row in report.rows):
        raise SystemExit("Some source checks differ or could not finish. See the saved report.")


if __name__ == "__main__":
    main()
