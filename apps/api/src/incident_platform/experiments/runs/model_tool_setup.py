"""Composition of installed original files, real PostgreSQL and the common runner."""

import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from incident_platform.common.content_hash import hash_bytes
from incident_platform.contracts.artifact_references import EvaluationRef
from incident_platform.contracts.raw_evidence import RawEvidenceScope
from incident_platform.digital_twin.context import hash_dt_context
from incident_platform.digital_twin.context_model import ContextQuery, DtContext
from incident_platform.digital_twin.context_service import ContextService
from incident_platform.digital_twin.raw_context import RawContextQuery, RawContextService
from incident_platform.experiments.inputs.model_tool_settings import (
    acceptance_binding,
    installed_sources,
    transport_registry,
)
from incident_platform.experiments.inputs.tool_run_plan import SourceToolRunPlan
from incident_platform.experiments.runs.run_tool_cases import CommonAttemptEnvironment
from incident_platform.experiments.runs.source_access_for_runs import (
    ModelSources,
    RawReadPolicy,
    SampleMapAccess,
    map_reference,
)
from incident_platform.experiments.sources.evidence_ingestion import IngestedRawEvidence
from incident_platform.experiments.sources.tools_for_evidence import (
    RawDtResource,
    RawSopResource,
    RawToolApplication,
)
from incident_platform.inference.model import RunContext
from incident_platform.inference.transformers_tool_adapter import TransformersToolAdapter
from incident_platform.persistence.associations import (
    DtVerificationDependencies,
    SopResolverIdentity,
)
from incident_platform.persistence.observations import SourceObservationStore
from incident_platform.persistence.state_store import PostgresStore
from incident_platform.scenario.catalog import ValidatedCatalog
from incident_platform.sop.definition_model import RequirementRef
from incident_platform.sop.evaluation import hash_sop_evaluation, load_sop_evaluation_json
from incident_platform.sop.evaluation_sources import EvaluationInput, EvidenceSourceRef
from incident_platform.sop.raw_evaluation import RawSourceSelection, RawSourceService
from incident_platform.sop.source_profile import install_case_sources
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.json_bytes import incident_state_json_bytes
from incident_platform.state.model import IncidentState
from incident_platform.tools.select_source_reads import SelectedSourceReads
from incident_platform.tools.source_contracts import SOURCE_TOOL_DECLARATIONS
from incident_platform.tools.state_source_tools import (
    StateToolApplication,
    StateToolSources,
)
from incident_platform.tools.tool_state import DurableToolStateSession
from incident_platform.tracing.session import TraceSession


def new_id() -> str:
    return "model-run-" + uuid.uuid4().hex


class RunContextStore:
    def __init__(self) -> None:
        self.values: dict[str, DtContext] = {}

    def load_context(self, reference: object) -> object | None:
        return self.values.get(getattr(reference, "context_id", ""))

    def save_context(self, context: DtContext) -> None:
        previous = self.values.get(context.context_id)
        if previous is not None and previous != context:
            raise ValueError("saved context identity collision")
        self.values[context.context_id] = DtContext.model_validate(context)


def _installed_environment(
    *,
    root: Path,
    plan: SourceToolRunPlan,
    catalog: ValidatedCatalog,
    store: PostgresStore,
    python: Path,
    model_files: Path,
) -> tuple[CommonAttemptEnvironment, SourceObservationStore]:
    """No connection, migration or inference here; store installation is explicit."""
    sources = installed_sources(root)
    cases = {case.scenario_id: case for case in sources}
    selected = {
        "inc-"
        + hash_bytes(f"{c.suite_id}/{c.batch_id}/{c.config_id}".encode())[:24]: cases[
            c.scenario.scenario_id
        ]
        for c in plan.configs
    }
    installed = install_case_sources(root)
    graph = installed.map_bytes
    origin = installed.document.replay_origin
    access = SampleMapAccess(selected, graph)
    context_store = RunContextStore()
    dependencies = DtVerificationDependencies(context_store, access, lambda: origin, new_id)
    resolver = SopResolverIdentity("sample-procedure-files", "case_sources_and_saved_state")
    # Independent store objects share the actual installed engine, not in-memory substitutes.
    source_store = PostgresStore(store.engine, sop_resolver=resolver, dt_verification=dependencies)
    observations = SourceObservationStore(
        source_store.engine, sop_resolver=resolver, dt_verification=dependencies
    )

    def raw(
        context: RunContext, evidence: IngestedRawEvidence, scope: RawEvidenceScope
    ) -> RawToolApplication:
        case = selected[context.incident_id]
        sources = ModelSources(case, graph)
        contexts = RawContextService(
            evidence=evidence,
            sources=sources,
            policy=RawReadPolicy(access),
            clock=lambda: origin,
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
            acceptance=acceptance_binding(),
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
                registered = await source_store.evidence(evidence_ref.run_id, evidence_ref.evidence_id)
                if registered is None:
                    raise ValueError("The stored evidence is unavailable.")
                refs.append(
                    EvidenceSourceRef(
                        schema_id=registered.record.schema_id,
                        run_id=current.run_id,
                        evidence_id=registered.record.evidence_id,
                    )
                )
            context_refs = [
                {
                    "schema_id": "dt_context",
                    "context_id": c.context_id,
                    "artifact_hash": hash_dt_context(c).model_dump(),
                }
                for c in contexts
            ]
            document = {
                "state": basis.model_dump(),
                "resolver_id": resolver.resolver_id,
                "source_rules": resolver.source_rules,
                "evidence_sources": [r.model_dump() for r in refs],
                "sop_sources": [case.sop_ref.model_dump()],
                "map_refs": [map_reference(case.query.map_ref).model_dump()]
                if contexts
                else [],
                "dt_contexts": context_refs,
                "operator_sources": [],
                "targets": [
                    {
                        "kind": "step",
                        "step_ref": {
                            "sop_id": case.sop.sop_id,
                            "step_set": case.sop.step_set,
                            "step_id": s.step_id,
                        },
                    }
                    for s in case.sop.steps
                ],
                "item_bindings": [],
            }
            preliminary = EvaluationInput.model_validate(document)
            reader = await source_store.sop_source_reader(preliminary)
            history = reader.history_for(basis)
            items = []
            for step in case.sop.steps:
                for requirement in step.requirements:
                    reference = RequirementRef(
                        kind="sop_requirement",
                        sop_id=case.sop.sop_id,
                        step_set=case.sop.step_set,
                        step_id=step.step_id,
                        requirement_id=requirement.requirement_id,
                    )
                    previous = tuple(
                        load_sop_evaluation_json(b) for b in history.for_requirement(reference)
                    )
                    identity = "need-" + hash_bytes(
                        (current.incident_id + "/" + step.step_id + "/"
                         + requirement.requirement_id).encode()
                    )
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
                            raise ValueError("open item lacks saved emitted requirement linkage")
                        prior = max(linked, key=lambda e: e.input.state.state_version)
                        old = EvaluationRef(
                            schema_id="sop_evaluation",
                            evaluation_id=prior.evaluation_id,
                            artifact_hash=hash_sop_evaluation(prior),
                        )
                        items.append({
                            "kind": "existing", "requirement_ref": reference.model_dump(),
                            "missing_information_id": identity,
                            "prior_evaluation": old.model_dump(),
                        })
                    else:
                        # Applicability-only commands keep bindings without opening M_k.
                        # Reuse the historical identity, not its previous binding kind.
                        items.append({
                            "kind": "proposed", "requirement_ref": reference.model_dump(),
                            "missing_information_id": identity,
                        })
            document["item_bindings"] = items
            sources = ModelSources(case, graph, (basis, incident_state_json_bytes(current)))
            for saved in contexts:
                sources.save_context(saved)
            service = ContextService(
                sources=sources,
                policy=access,
                clock=lambda: origin,
                new_context_id=new_id,
                require_current_access=True,
            )
            query = case.query.model_dump()
            query.update(
                state=basis.model_dump(),
                map_ref=map_reference(case.query.map_ref).model_dump(),
            )
            return StateToolSources(
                reader,
                {"sop-main": EvaluationInput.model_validate(document)},
                service,
                {"dt-location": ContextQuery.model_validate(query)},
                context_store.save_context,
            )

        return StateToolApplication(
            session=session,
            sources=select,
            acceptance=acceptance_binding(),
            new_id=new_id,
            clock=lambda: origin,
            trace=trace,
            observations=observations,
            read_selection=SelectedSourceReads(observations),
        )

    environment = CommonAttemptEnvironment(
        catalog,
        lambda: TransformersToolAdapter(
            python=python,
            model_files=model_files,
            registry=transport_registry(),
            declarations=SOURCE_TOOL_DECLARATIONS,
        ),
        raw,
        state,
        source_store,
        datetime.fromisoformat(origin),
        new_id,
        lambda: datetime.now(UTC),
        time.monotonic,
    )
    return environment, observations


def installed_environment(
    *,
    root: Path,
    plan: SourceToolRunPlan,
    catalog: ValidatedCatalog,
    store: PostgresStore,
    python: Path,
    model_files: Path,
) -> CommonAttemptEnvironment:
    """Install the existing B1/B2 common environment without setting up a B3 role store."""
    environment, _ = _installed_environment(
        root=root,
        plan=plan,
        catalog=catalog,
        store=store,
        python=python,
        model_files=model_files,
    )
    return environment
