"""Composition of installed original files, real PostgreSQL and the common runner."""

import time
import uuid
from dataclasses import replace
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncConnection

from incident_platform.contracts.artifact_references import EvaluationRef
from incident_platform.contracts.raw_evidence import RawEvidenceScope
from incident_platform.digital_twin.context import hash_dt_context
from incident_platform.digital_twin.context_model import ContextQuery, DtContext
from incident_platform.digital_twin.context_service import ContextService
from incident_platform.digital_twin.raw_context import RawContextQuery, RawContextService
from incident_platform.experiments.benchmark_plan import FrozenBenchmarkPlan
from incident_platform.experiments.benchmark_runner import (
    BenchmarkEnvironment,
    RoleInstallation,
)
from incident_platform.experiments.common_plan import FrozenCommonPlan
from incident_platform.experiments.common_runner import CommonAttemptEnvironment
from incident_platform.experiments.local_benchmark_profiles import LocalBenchmarkProfile
from incident_platform.experiments.local_benchmark_transport import benchmark_projections
from incident_platform.experiments.local_common_access import (
    LocalSources,
    RawReadPolicy,
    SyntheticReadOwner,
    snapshot_reference,
)
from incident_platform.experiments.local_common_profile import (
    DECLARATIONS,
    ORIGIN,
    acceptance_binding,
    installed_sources,
    resources,
    transport_registry,
)
from incident_platform.experiments.local_fixed_role_profile import (
    fixed_role_projections,
    fixed_role_rendering_identity,
)
from incident_platform.experiments.owned_tool_sources import SelectedObservationOwner
from incident_platform.experiments.raw_ingestion import IngestedRawEvidence
from incident_platform.experiments.raw_tool_application import (
    RawDtResource,
    RawSopResource,
    RawToolApplication,
)
from incident_platform.experiments.state_tool_application import (
    StateToolApplication,
    StateToolSources,
)
from incident_platform.experiments.tool_state import DurableToolStateSession
from incident_platform.inference.local_tool_transformers import LocalToolTransformersAdapter
from incident_platform.inference.model import RunContext
from incident_platform.inference.shared_native_adapter import (
    SharedNativeDispatcher,
    shared_rendering_identity,
    shared_settings_version,
)
from incident_platform.inference.shared_native_codec import InstalledProjection
from incident_platform.output.common_acceptance import CommonAcceptanceBinding
from incident_platform.output.common_validator import CommonSources, CommonVerificationClaim
from incident_platform.persistence.associations import (
    DtVerificationDependencies,
    SopResolverIdentity,
)
from incident_platform.persistence.observations import SourceObservationStore
from incident_platform.persistence.store import PostgresStore
from incident_platform.scenario.catalog import ValidatedCatalog
from incident_platform.sop.evaluation import hash_sop_evaluation, load_sop_evaluation_json
from incident_platform.sop.evaluation_sources import EvaluationInput, EvidenceSourceRef
from incident_platform.sop.model import RequirementRef
from incident_platform.sop.raw_sources import RawSourceSelection, RawSourceService
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.canonical import canonical_incident_state_bytes
from incident_platform.state.model import IncidentState
from incident_platform.tracing.session import TraceSession


def new_id() -> str:
    return "local-" + uuid.uuid4().hex


class _OwnedVerifierRequired:
    """Only the neutral loop may install the original owned verifier invocation."""

    async def assess(self, claims: tuple[CommonVerificationClaim, ...]) -> object:
        raise RuntimeError("config6 acceptance requires its original owned neutral verifier")


class ContextRetention:
    def __init__(self) -> None:
        self.values: dict[str, DtContext] = {}

    def load_context(self, reference: object) -> object | None:
        return self.values.get(getattr(reference, "context_id", ""))

    def retain(self, context: DtContext) -> None:
        previous = self.values.get(context.context_id)
        if previous is not None and previous != context:
            raise ValueError("retained context identity collision")
        self.values[context.context_id] = DtContext.model_validate(context)


def _installed_environment(
    *,
    root: Path,
    plan: FrozenCommonPlan | FrozenBenchmarkPlan,
    catalog: ValidatedCatalog,
    store: PostgresStore,
    python: Path,
    snapshot: Path,
    profile: LocalBenchmarkProfile | None = None,
) -> tuple[CommonAttemptEnvironment, SourceObservationStore]:
    """No connection, migration or inference here; store installation is explicit."""
    sources = installed_sources(root) if profile is None else profile.sources(root)
    cases = {case.scenario_id: case for case in sources}
    selected = {
        "inc-"
        + sha256(f"{c.suite_id}/{c.batch_id}/{c.config_id}".encode()).hexdigest()[:24]: cases[
            c.scenario.scenario_id
        ]
        for c in plan.configs
    }
    configured = {
        "inc-" + sha256(f"{c.suite_id}/{c.batch_id}/{c.config_id}".encode()).hexdigest()[:24]: c
        for c in plan.configs
    }

    def acceptance(context: RunContext) -> CommonAcceptanceBinding:
        if isinstance(plan, FrozenBenchmarkPlan):
            bundle = configured[context.incident_id].common_factors.acceptance
            # Source applications carry the exact frozen policy, but cannot
            # substitute a local assessor for the neutral loop's owned call.
            return CommonAcceptanceBinding(
                bundle, bundle.assessor, _OwnedVerifierRequired(), CommonSources()
            ).checked()
        return acceptance_binding()

    graph = (root / "digital_twin/seed/dev-campus/r1.json").read_bytes()
    access = SyntheticReadOwner(selected, graph)
    retention = ContextRetention()
    dependencies = DtVerificationDependencies(retention, access, lambda: ORIGIN, new_id)
    resolver = SopResolverIdentity("local-engineering-original-sources", "r1")
    # Independent store objects share the actual installed engine, not in-memory substitutes.
    owned = PostgresStore(store.engine, sop_resolver=resolver, dt_verification=dependencies)
    observations = SourceObservationStore(
        owned.engine, sop_resolver=resolver, dt_verification=dependencies
    )

    def raw(
        context: RunContext, evidence: IngestedRawEvidence, scope: RawEvidenceScope
    ) -> RawToolApplication:
        case = selected[context.incident_id]
        sources = LocalSources(case, graph)
        contexts = RawContextService(
            evidence=evidence,
            sources=sources,
            policy=RawReadPolicy(access),
            clock=lambda: ORIGIN,
            new_context_id=new_id,
            require_current_access=True,
        )
        return RawToolApplication(
            scope=scope,
            sop_service=RawSourceService(evidence=evidence, sources=sources, contexts=contexts),
            context_service=contexts,
            sop_resources=(
                RawSopResource(
                    "sop-main",
                    RawSourceSelection(
                        scope=scope,
                        sop=case.sop_ref,
                        step_ids=tuple(s.step_id for s in case.sop.steps),
                        contexts=(),
                    ),
                ),
            ),
            dt_resources=(
                RawDtResource("dt-location", RawContextQuery(scope=scope, query=case.query)),
            ),
            acceptance=acceptance(context),
            new_id=new_id,
        )

    async def state(
        context: RunContext, session: DurableToolStateSession, trace: TraceSession
    ) -> StateToolApplication:
        case = selected[context.incident_id]

        async def select(
            current: IncidentState, contexts: tuple[DtContext, ...]
        ) -> StateToolSources:
            basis = bind_incident_state(current)
            refs = []
            for evidence_ref in current.evidence_refs:
                registered = await owned.evidence(evidence_ref.run_id, evidence_ref.evidence_id)
                if registered is None:
                    raise ValueError("canonical evidence is unavailable")
                refs.append(
                    EvidenceSourceRef(
                        schema_id="evidence_record",
                        schema_version=registered.record.schema_version,
                        run_id=current.run_id,
                        evidence_id=registered.record.evidence_id,
                    )
                )
            context_refs = [
                {
                    "schema_id": "dt_context",
                    "schema_version": "1.0.0",
                    "context_id": c.context_id,
                    "artifact_hash": hash_dt_context(c).model_dump(),
                }
                for c in contexts
            ]
            document = {
                "state": basis.model_dump(),
                "resolver_id": resolver.resolver_id,
                "resolver_rules_version": resolver.resolver_rules_version,
                "evidence_sources": [r.model_dump() for r in refs],
                "sop_sources": [case.sop_ref.model_dump()],
                "dt_snapshots": [snapshot_reference(case.query.snapshot).model_dump()]
                if contexts
                else [],
                "dt_contexts": context_refs,
                "operator_sources": [],
                "targets": [
                    {
                        "kind": "step",
                        "step_ref": {
                            "sop_id": case.sop.sop_id,
                            "sop_data_version": case.sop.sop_data_version,
                            "step_id": s.step_id,
                        },
                    }
                    for s in case.sop.steps
                ],
                "item_bindings": [],
            }
            preliminary = EvaluationInput.model_validate(document)
            reader = await owned.sop_source_reader(preliminary)
            history = reader.history_for(basis)
            items = []
            for step in case.sop.steps:
                for requirement in step.requirements:
                    reference = RequirementRef(
                        kind="sop_requirement",
                        sop_id=case.sop.sop_id,
                        sop_data_version=case.sop.sop_data_version,
                        step_id=step.step_id,
                        requirement_id=requirement.requirement_id,
                    )
                    previous = tuple(
                        load_sop_evaluation_json(b) for b in history.for_requirement(reference)
                    )
                    identity = "need-" + sha256(
                        (current.incident_id + "/" + step.step_id + "/"
                         + requirement.requirement_id).encode()
                    ).hexdigest()
                    if previous:
                        latest = max(previous, key=lambda e: e.input.state.state_version)
                        match = next(
                            b for b in latest.input.item_bindings if b.requirement_ref == reference
                        )
                        identity = match.missing_information_id
                    open_item = next((item for item in current.mandatory_missing_information
                                      if item.missing_information_id == identity), None)
                    linked = tuple(e for e in previous if any(
                        link.requirement_ref == reference and link.missing_information_id == identity
                        for link in e.missing_item_links
                    ))
                    if open_item is not None:
                        if not linked:
                            raise ValueError("open item lacks retained emitted requirement linkage")
                        prior = max(linked, key=lambda e: e.input.state.state_version)
                        old = EvaluationRef(
                            schema_id="sop_evaluation",
                            schema_version="1.0.0",
                            evaluation_id=prior.evaluation_id,
                            artifact_hash=hash_sop_evaluation(prior),
                        )
                        items.append({
                            "kind": "existing", "requirement_ref": reference.model_dump(),
                            "missing_information_id": identity,
                            "prior_evaluation": old.model_dump(),
                        })
                    else:
                        # Applicability-only commands retain bindings without opening M_k.
                        # Reuse the historical identity, not its previous binding kind.
                        items.append({
                            "kind": "proposed", "requirement_ref": reference.model_dump(),
                            "missing_information_id": identity,
                        })
            document["item_bindings"] = items
            sources = LocalSources(case, graph, (basis, canonical_incident_state_bytes(current)))
            for retained in contexts:
                sources.retain(retained)
            service = ContextService(
                sources=sources,
                policy=access,
                clock=lambda: ORIGIN,
                new_context_id=new_id,
                require_current_access=True,
            )
            query = case.query.model_dump()
            query.update(
                state=basis.model_dump(),
                snapshot=snapshot_reference(case.query.snapshot).model_dump(),
            )
            return StateToolSources(
                reader,
                {"sop-main": EvaluationInput.model_validate(document)},
                service,
                {"dt-location": ContextQuery.model_validate(query)},
                retention.retain,
            )

        return StateToolApplication(
            session=session,
            sources=select,
            acceptance=acceptance(context),
            new_id=new_id,
            clock=lambda: ORIGIN,
            trace=trace,
            observations=observations,
            observation_owner=SelectedObservationOwner(observations),
        )

    environment = CommonAttemptEnvironment(
        catalog,
        lambda: LocalToolTransformersAdapter(
            python=python,
            snapshot=snapshot,
            registry=transport_registry(),
            declarations=DECLARATIONS,
        ),
        raw,
        state,
        owned,
        datetime.fromisoformat(ORIGIN),
        new_id,
        lambda: datetime.now(UTC),
        time.monotonic,
    )
    return environment, observations


def installed_environment(
    *,
    root: Path,
    plan: FrozenCommonPlan,
    catalog: ValidatedCatalog,
    store: PostgresStore,
    python: Path,
    snapshot: Path,
) -> CommonAttemptEnvironment:
    """Install the existing B1/B2 common environment without a B3 role owner."""
    environment, _ = _installed_environment(
        root=root,
        plan=plan,
        catalog=catalog,
        store=store,
        python=python,
        snapshot=snapshot,
    )
    return environment


def installed_benchmark_environment(
    *,
    root: Path,
    plan: FrozenBenchmarkPlan,
    catalog: ValidatedCatalog,
    store: PostgresStore,
    python: Path,
    snapshot: Path,
    owner_id: str,
    projections: tuple[InstalledProjection, ...] | None = None,
    profile: LocalBenchmarkProfile | None = None,
) -> BenchmarkEnvironment:
    """Install common owners; the legacy B3 entry keeps its exact frozen transport.

    Explicit projections admit the shared config6 matrix. They must be derived
    from the actual plan, never supplied as an alternative prompt/response policy.
    """
    if profile is not None and owner_id != profile.profile_id:
        raise ValueError("benchmark owner differs from selected local profile")
    if projections is None:
        if profile is not None:
            raise ValueError("registered local profiles require explicit benchmark projections")
        if len(plan.configs) != 1 or plan.configs[0].configuration != "B3":
            raise ValueError("local fixed-role installation requires exactly one B3 cell")
        projections = fixed_role_projections()
        expected_rendering = fixed_role_rendering_identity()
    else:
        if projections != benchmark_projections(plan):
            raise ValueError("installed projections differ from the frozen benchmark plan")
        expected_rendering = shared_rendering_identity(
            transport_registry(), DECLARATIONS, projections
        )
    frozen_version = shared_settings_version(expected_rendering)
    sources = installed_sources(root) if profile is None else profile.sources(root)
    cases = {case.scenario_id: case for case in sources}
    for config in plan.configs:
        if config.common_factors.inference.settings.settings_version != frozen_version:
            raise ValueError("benchmark transport differs from frozen shared-native rendering")
        case = cases.get(config.scenario.scenario_id)
        if case is None or config.common_factors.resources.source_profile != resources(case).source_profile:
            raise ValueError("benchmark source selection differs from installed original sources")
    common, observations = _installed_environment(
        root=root,
        plan=plan,
        catalog=catalog,
        store=store,
        python=python,
        snapshot=snapshot,
        profile=profile,
    )
    def native_roles() -> SharedNativeDispatcher:
        dispatcher = SharedNativeDispatcher(
            python=python, snapshot=snapshot,
            registry=transport_registry(), catalog=DECLARATIONS,
            projections=projections,
        )
        if dispatcher.settings_version != frozen_version:
            raise ValueError("installed benchmark transport differs from effective settings")
        return dispatcher

    # Config5 keeps its original codec. Config6 uses the same dispatcher for
    # every reasoning call and the actual neutral-verifier tail.
    common = replace(common, adapter_factory=native_roles)

    async def roles(
        context: RunContext,
        session: DurableToolStateSession,
        trace: TraceSession,
    ) -> RoleInstallation:
        application = await common.state_application(context, session, trace)

        async def selected(
            connection: AsyncConnection,
            actual: IncidentState,
            contexts: tuple[DtContext, ...],
        ) -> StateToolSources:
            if not connection.in_transaction():
                raise ValueError("fixed-role source selection requires an active transaction")
            return await application.source_factory(actual, contexts)

        return RoleInstallation(observations, selected, owner_id)

    return BenchmarkEnvironment(common, None, observations, session_roles=roles)
