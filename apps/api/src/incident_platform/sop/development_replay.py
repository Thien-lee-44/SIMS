"""Bounded real-ingestion DEV source compatibility replay, without inference or scoring."""

import argparse
from datetime import datetime
from hashlib import sha256
from itertools import count
from pathlib import Path
from typing import Literal

import rfc8785

from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.contracts.raw_evidence import (
    RawSelectionKey,
    RawSourceError,
    bind_raw_evidence,
)
from incident_platform.digital_twin.context_model import ContextQuery
from incident_platform.digital_twin.context_ports import (
    ContextAccessDenied,
    ContextDependencyUnavailable,
)
from incident_platform.digital_twin.context_service import ContextService
from incident_platform.digital_twin.raw_context import RawContextQuery, RawContextService
from incident_platform.evidence.loader import dump_evidence
from incident_platform.experiments.b2 import B2StateSession
from incident_platform.ingestion.service import (
    EvidenceIngestionService,
    InMemoryEvidenceCanonicalStore,
)
from incident_platform.scenario.catalog import ValidatedCatalog, load_seed_catalog
from incident_platform.scenario.development_release import select_development_release
from incident_platform.scenario.loader import load_scenario_base_json
from incident_platform.scenario.model import EvidenceVariant
from incident_platform.scenario.runner import RunRequest, run_scenario
from incident_platform.scenario.scheduler import ReplayConfig
from incident_platform.scenario.variants import EVIDENCE_VARIANTS
from incident_platform.sop.development_owners import (
    RawReplayPolicy,
    ReplayEvidenceOwner,
    ReplayReadPolicy,
    ReplaySources,
    StateReplayPolicy,
    snapshot_ref,
)
from incident_platform.sop.development_profile import (
    InstalledDevelopmentProfile,
    install_development_source_profile,
)
from incident_platform.sop.development_report import (
    CaseCompatibility,
    DevelopmentSourceReport,
    IngestionDiagnostic,
    RepresentationDiagnostic,
    check_owned_report_inventory,
    finding_signature,
)
from incident_platform.sop.evaluation_sources import EvidenceSourceRef
from incident_platform.sop.location_models import (
    RawContextClaimV2,
    RawSopEvaluationV2,
    RawSourceSelectionV2,
    SopEvaluationV2,
    StateContextClaimV2,
    StateSourceSelectionV2,
)
from incident_platform.sop.location_services import RawSourceServiceV2, StateSourceServiceV2
from incident_platform.state.assembly import create_initial_incident_state
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.canonical import canonical_incident_state_bytes
from incident_platform.state.delta import DeltaActor
from incident_platform.state.model import RiskSeverity, RoutingMetadata


def _state_session(run_id: str, incident_id: str, instant: str) -> B2StateSession:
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
        risk_severity=RiskSeverity(assessment="unknown"),
        routing_metadata=RoutingMetadata(
            rules_version="dev8-source-compatibility-r1", retrieval_count=0, replan_count=0
        ),
    )
    ids = count()
    return B2StateSession(
        initial,
        actor=DeltaActor(kind="service", actor_id="dev8-source-ingestion", role=None),
        new_delta_id=lambda: f"{run_id}-delta-{next(ids)}",
        created_at=lambda: instant,
    )


async def replay_representation(
    installed: InstalledDevelopmentProfile,
    catalog: ValidatedCatalog,
    case_index: int,
    variant: EvidenceVariant,
    representation: Literal["raw", "state"],
) -> RepresentationDiagnostic:
    case = installed.document.cases[case_index]
    variant_index = EVIDENCE_VARIANTS.index(variant)
    run_id = f"compat-{case_index}-{variant_index}-{representation}"
    incident_id = f"compat-incident-{case_index}"
    instant = installed.document.replay_origin
    # The raw branch never creates State, including temporary or diagnostic State.
    state_session = (
        _state_session(run_id, incident_id, instant) if representation == "state" else None
    )
    store = InMemoryEvidenceCanonicalStore()
    sink = state_session if state_session is not None else EvidenceIngestionService(store)
    replay = await run_scenario(
        catalog,
        RunRequest(case.scenario_id, case.scenario_version, variant),
        sink,
        ReplayConfig(datetime.fromisoformat(instant), "unpaced"),
        new_run_id=lambda: run_id,
    )
    records = (
        state_session.history.canonical_evidence_records
        if state_session is not None
        else tuple(a.record for a in store.accepted)
    )
    raw_records = tuple(rfc8785.dumps(dump_evidence(record)) for record in records)
    outputs = tuple(
        IngestionDiagnostic(event_id=o.event_id, status=o.result.status) for o in replay.outcomes
    )
    digests = tuple(sha256(raw).hexdigest() for raw in raw_records)
    evaluation: RawSopEvaluationV2 | SopEvaluationV2 | None = None
    failure: str | None = None
    if replay.execution_status != "completed":
        failure = replay.failure_class or replay.execution_status
    else:
        try:
            state = state_session.current_state if state_session is not None else None
            binding = bind_incident_state(state) if state is not None else None
            sources = ReplaySources(
                installed.root,
                case_index,
                installed.original_profile_sha256,
                (binding, canonical_incident_state_bytes(state))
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
                    selection_policy_id="ingestion-complete",
                    selection_policy_version="r1",
                )
                owner = ReplayEvidenceOwner(key, raw_records)
                scope = bind_raw_evidence(key, owner)
                policy = ReplayReadPolicy(
                    installed.root,
                    case_index,
                    installed.original_profile_sha256,
                    run_id,
                    scope,
                    None,
                )
                contexts = RawContextService(
                    evidence=owner,
                    sources=sources,
                    policy=RawReplayPolicy(policy),
                    clock=lambda: instant,
                    new_context_id=lambda: f"{run_id}-context-{next(ids)}",
                )
                claims = []
                for q in case.location_queries:
                    context = contexts.retrieve(RawContextQuery(scope=scope, query=q.query))
                    claims.append(
                        RawContextClaimV2(context=sources.retain_raw(context), query=q.query)
                    )
                evaluation = RawSourceServiceV2(
                    evidence=owner, sources=sources, contexts=contexts
                ).evaluate(
                    run_id + "-evaluation",
                    RawSourceSelectionV2(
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
                            "snapshot": snapshot_ref(q.query.snapshot),
                        }
                    )
                    context_state = service.retrieve(query)
                    state_claims.append(
                        StateContextClaimV2(
                            context=sources.retain_state(context_state), query=q.query
                        )
                    )
                evaluation = StateSourceServiceV2(sources=sources, contexts=service).evaluate(
                    run_id + "-evaluation",
                    StateSourceSelectionV2(
                        state=binding,
                        sop=case.sop,
                        step_ids=case.step_ids,
                        contexts=tuple(state_claims),
                        evidence_sources=tuple(
                            EvidenceSourceRef(
                                schema_id="evidence_record",
                                schema_version=r.schema_version,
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
    return RepresentationDiagnostic(
        representation=representation,
        run_id=run_id,
        ingestion_status=replay.execution_status,
        outcomes=outputs,
        canonical_evidence_sha256=digests,
        evaluation=evaluation,
        failure_code=failure,
    )


def install_development_replay(
    root: Path,
) -> tuple[InstalledDevelopmentProfile, ValidatedCatalog]:
    """Bind the replay catalog to the identical original profile scenario bytes."""
    installed = install_development_source_profile(root)
    catalog = select_development_release(
        load_seed_catalog(root / "scenarios"), release_id="dev8-r1"
    )
    actual_bases = {(s.base.scenario_id, s.base.scenario_version): s.base for s in catalog}
    for case, original in zip(installed.document.cases, installed.scenario_bytes, strict=True):
        # Scenario bases embed EvidenceV2: preserve absent optional source fields.
        actual = actual_bases[(case.scenario_id, case.scenario_version)]
        expected = load_scenario_base_json(original)
        if rfc8785.dumps(actual.model_dump(mode="json", exclude_unset=True)) != rfc8785.dumps(
            expected.model_dump(mode="json", exclude_unset=True)
        ):
            raise RawSourceError(
                "PROFILE_SOURCE_MISMATCH",
                "ingestion catalog differs from frozen original scenario bytes",
            )
    return installed, catalog


async def replay_compatibility_case(
    installed: InstalledDevelopmentProfile,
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
            and raw.canonical_evidence_sha256 == state.canonical_evidence_sha256
            else "different_findings"
        )
    return CaseCompatibility(
        scenario_id=case.scenario_id,
        scenario_version=case.scenario_version,
        variant=variant,
        raw=raw,
        state=state,
        parity=parity,
    )


async def validate_development_source_profile(root: Path) -> DevelopmentSourceReport:
    installed, catalog = install_development_replay(root)
    rows = []
    counts = {"applicable": 0, "unknown": 0, "not_applicable": 0}
    for index, _ in enumerate(installed.document.cases):
        for variant in EVIDENCE_VARIANTS:
            row = await replay_compatibility_case(installed, catalog, index, variant)
            rows.append(row)
            if row.raw.evaluation is not None:
                for step in row.raw.evaluation.steps:
                    counts[step.applicability] += 1
    report = DevelopmentSourceReport(
        schema_id="dev_source_profile_report",
        schema_version="1.0.0",
        purpose="source_compatibility_only_not_model_quality_or_access_authority",
        original_profile_sha256=installed.original_profile_sha256,
        profile=installed.document,
        planned_cases=48,
        model_execution="not_requested",
        rows=tuple(rows),
        applicability_counts=counts,
    )
    check_owned_report_inventory(report, installed)
    return report


def main() -> None:
    import asyncio

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = asyncio.run(validate_development_source_profile(args.repository))
    with args.output.open("x", encoding="utf-8", newline="\n") as target:
        target.write(report.model_dump_json(indent=2) + "\n")
    if any(row.parity != "equal_findings" for row in report.rows):
        raise SystemExit("Source validation has unavailable/different rows; report retained.")


if __name__ == "__main__":
    main()
