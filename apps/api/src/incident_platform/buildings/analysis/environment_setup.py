"""Install B3 with checked building sources and explicit OpenAI settings."""

import time
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import JsonValue
from sqlalchemy.ext.asyncio import AsyncConnection, create_async_engine
from sqlalchemy.pool import NullPool

from incident_platform.agents.role_ids import ROLE_PLANNING, ROLE_VERIFICATION
from incident_platform.agents.source_role_response import CommonRoleResponse
from incident_platform.agents.verification_source_choices import (
    CHECKED_CLAIM_SOURCES,
    VerificationSourceReply,
)
from incident_platform.buildings.analysis.analysis_access import BuildingMapAccess
from incident_platform.buildings.analysis.analysis_profile import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    build_analysis_profile,
)
from incident_platform.buildings.analysis.analysis_sources import (
    CheckedBuilding,
    CheckedSources,
    load_analysis_sources,
)
from incident_platform.buildings.analysis.building_analysis import (
    ANALYSIS_SERVICE_ID,
    BuildingAnalysisInput,
    BuildingAnalysisInstallation,
    FixedBuildingAnalysis,
)
from incident_platform.buildings.analysis.calibrated_readings import CalibratedReadingPlans
from incident_platform.buildings.analysis.recorded_adapter import RecordedBuildingAdapter
from incident_platform.buildings.analysis.refresh_sources import refresh_building_sources
from incident_platform.buildings.analysis.request_context import (
    building_evidence_filter,
    building_request_context,
    building_tools_exhausted,
    role_response_basis,
)
from incident_platform.buildings.reports.incident_context import ReportBuildingContext, TimedReading
from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.environment import read_environment, read_process_secret
from incident_platform.common.json_bytes import write_model_json
from incident_platform.contracts.artifact_references import (
    JSON_FORMAT_RFC8785,
    SHA256_ALGORITHM,
    ArtifactHash,
    MapReference,
    SopSourceRef,
)
from incident_platform.contracts.baselines import B3
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.json_values import copy_plain_json
from incident_platform.contracts.source_operations import (
    DIGITAL_TWIN_SOURCE_TOOL,
    SOP_CHECK_TOOL,
    SOP_MISSING_FACTS_TOOL,
)
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.digital_twin.context import hash_dt_context
from incident_platform.digital_twin.context_model import ContextQuery, DtContext
from incident_platform.digital_twin.query import get_map_identity
from incident_platform.inference.model import InferenceRequest
from incident_platform.inference.openai_responses import OpenAIResponsesAdapter, ResponsesHTTPLimits
from incident_platform.inference.port import InferenceAdapter
from incident_platform.inference.response_schema import fix_response_fields, response_json_schema
from incident_platform.ingestion.service import AcceptedEvidence
from incident_platform.output.semantic_payload import PayloadScope
from incident_platform.persistence.associations import (
    DtVerificationDependencies,
    SopResolverIdentity,
    sop_sources,
)
from incident_platform.persistence.building_observations import BuildingObservationStore
from incident_platform.persistence.building_sources import BuildingSourceStore
from incident_platform.persistence.observations import SourceObservationStore
from incident_platform.persistence.observed_contexts import observed_context_service
from incident_platform.persistence.roles.five_role_producer import (
    FixedRoleRun,
    build_five_role_runner,
)
from incident_platform.persistence.roles.role_tool_history import ToolEpisodeHistory
from incident_platform.persistence.state_store import PostgresStore
from incident_platform.sop.definition_hash import hash_sop_definition
from incident_platform.sop.evaluation_sources import EvaluationInput
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.model import IncidentState
from incident_platform.tools.executor import ToolRegistry
from incident_platform.tools.source_contracts import SourceToolSelection, source_tool_definition
from incident_platform.tools.source_settings import state_source_profile
from incident_platform.tools.state_source_tools import StateToolSources
from incident_platform.tracing.model import FixedRoleTrace
from incident_platform.tracing.session import TraceSession


def _new_id() -> str:
    return "building_" + uuid4().hex


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _map_reference(building: CheckedBuilding) -> MapReference:
    identity = get_map_identity(building.map)
    values = identity.model_dump()
    return MapReference(
        schema_id="building_map", map_id=identity.map_id, map_revision=identity.map_revision,
        artifact_hash=ArtifactHash.model_validate(
            {key: value for key, value in values.items() if key not in ("map_id", "map_revision")}
        ),
    )


def building_evidence_catalogue(
    records: tuple[AcceptedEvidence | None, ...],
) -> list[dict[str, str]]:
    """Supply the full saved State scope to the SOP evaluator."""
    if any(record is None for record in records):
        raise ValueError("A saved report needed for source checking is missing.")
    return [
        {"schema_id": record.record.schema_id, "run_id": record.delivery.run_id,
         "evidence_id": record.record.evidence_id}
        for record in records if record is not None
    ]


class BuildingProcedureSelection(SourceToolSelection):
    resource_id: Literal["building_procedure"]


class BuildingLocationSelection(SourceToolSelection):
    resource_id: StableId


def building_tool_registry() -> ToolRegistry:
    return ToolRegistry(tuple(
        replace(
            source_tool_definition(name, _only_runner_tools),
            input_type=BuildingLocationSelection if name == DIGITAL_TWIN_SOURCE_TOOL
            else BuildingProcedureSelection,
        )
        for name in (SOP_CHECK_TOOL, SOP_MISSING_FACTS_TOOL, DIGITAL_TWIN_SOURCE_TOOL)
    ))


class _NoDetachedContexts:
    def load_context(self, reference: object) -> None:
        return None


async def _only_runner_tools(*args: object) -> object:
    raise RuntimeError("The saved role runner must execute source tools.")


def building_equipment_query(
    location: ContextQuery, context: ReportBuildingContext, building: CheckedBuilding,
) -> ContextQuery | None:
    """Read a measured outlet's rated flow without treating it as a normality limit."""
    outlet_ids = {path.equipment_ids[0] for path in context.paths if path.equipment_ids}
    if len(outlet_ids) != 1:
        return None
    outlet_id = next(iter(outlet_ids))
    entity = next((item for item in building.map.entities if item.entity_id == outlet_id), None)
    if entity is None or "rated_airflow_kg_s" not in entity.attributes:
        return None
    return ContextQuery.model_validate({
        **location.model_dump(), "query_id": "reported_outlet_rating",
        "kind": "dependencies", "target_entity_id": outlet_id,
        "relation_types": ["depends_on"], "selected_attribute_ids": ["rated_airflow_kg_s"],
        "max_depth": 0, "max_nodes": 1,
    })



def building_air_supply_query(
    location: ContextQuery, context: ReportBuildingContext,
) -> ContextQuery | None:
    """Read the shared supply links for the report's room or measured point."""
    target = location.target_entity_id
    handlers = {
        path.equipment_ids[1] for path in context.paths
        if len(path.equipment_ids) > 1 and target in (path.entity_id, path.room_id)
    }
    if len(handlers) != 1:
        return None
    return ContextQuery.model_validate({
        **location.model_dump(), "query_id": "reported_air_supply",
        "kind": "relations", "target_entity_id": next(iter(handlers)),
        "relation_types": ["depends_on"], "selected_attribute_ids": [],
        "max_depth": 1,
    })


def building_air_supply_queries(
    location: ContextQuery, context: ReportBuildingContext,
) -> dict[str, ContextQuery]:
    """Register each measured supply branch, including comparison rooms."""
    queries = {}
    primary = building_air_supply_query(location, context)
    if primary is not None:
        queries["building_air_supply"] = primary
    handlers = sorted({path.equipment_ids[1] for path in context.paths if len(path.equipment_ids) > 1})
    for handler in handlers:
        if primary is not None and handler == primary.target_entity_id:
            continue
        resource = "building_air_supply_" + handler
        queries[resource] = ContextQuery.model_validate({
            **location.model_dump(), "query_id": resource,
            "kind": "relations", "target_entity_id": handler,
            "relation_types": ["depends_on"], "selected_attribute_ids": [],
            "max_depth": 1,
        })
    return queries


def building_component_queries(
    location: ContextQuery, context: ReportBuildingContext,
) -> dict[str, ContextQuery]:
    """Offer locations of checked upstream equipment, without assigning a fault."""
    equipment = sorted({entity for path in context.paths for entity in path.equipment_ids[1:]})
    return {
        "building_component_" + entity: ContextQuery.model_validate({
            **location.model_dump(), "query_id": "reported_component_" + entity,
            "kind": "location", "target_entity_id": entity,
            "relation_types": ["contains", "located_in"], "selected_attribute_ids": [],
        })
        for entity in equipment
    }


def building_source_guide(
    queries: dict[str, ContextQuery], building: CheckedBuilding,
) -> dict[str, JsonValue]:
    """Describe checked source values and the tool needed to cite them."""
    resources: list[JsonValue] = []
    for resource_id, query in queries.items():
        entity = next(item for item in building.map.entities
                      if item.entity_id == query.target_entity_id)
        values: list[JsonValue] = [
            {"entity_id": entity.entity_id, "attribute_id": name,
             "attribute": entity.attributes[name].model_dump(mode="json"),
             "unit": "kg/s" if name == "rated_airflow_kg_s" else None,
             "sources": [source.model_dump(mode="json") for source in entity.sources]}
            for name in query.selected_attribute_ids if name in entity.attributes
        ]
        resources.append({
            "resource_id": resource_id, "tool": DIGITAL_TWIN_SOURCE_TOOL,
            "target_entity_id": query.target_entity_id, "query_kind": query.kind,
            "map_ref": query.map_ref.model_dump(mode="json"), "design_values": values,
            "purpose": "Locate this registered upstream component for a permitted inspection; its presence does not establish a fault." if resource_id.startswith("building_component_") else "Read the registered location or supply relationship.",
        })
    return {
        "resources": resources,
        "procedure_check": {
            "resource_id": "building_procedure", "tool": SOP_CHECK_TOOL,
            "purpose": "Read which procedure steps apply and what actions they allow. "
                       "Use a checked procedure result already listed in the current request "
                       "instead of asking for the same check again.",
        },
        "use": "These are checked design-file values, not measurements or a fault classification. "
               "Retrieve the named Digital Twin resource for verified context and claim citations. "
               "A rated flow alone does not establish normal operation.",
    }


def building_response_schema(request: InferenceRequest) -> dict[str, JsonValue] | None:
    if request.context.role is None:
        return None
    basis = role_response_basis(request.messages, request.context)
    if basis is None:
        raise ValueError("A role response needs its assigned application state.")
    model = VerificationSourceReply if request.context.role == ROLE_VERIFICATION else CommonRoleResponse
    schema = fix_response_fields(response_json_schema(model), {
        "basis": basis, "role_id": request.context.role,
    })
    if request.context.role == ROLE_PLANNING:
        for message in request.messages:
            if message.role != "user":
                continue
            document = strict_json_loads(message.content)
            if not isinstance(document, dict) or "payload_scope" not in document:
                continue
            scope = PayloadScope.model_validate(document["payload_scope"])
            if (scope.context.basis.kind != "state"
                or scope.context.basis.state.model_dump(mode="json") != basis):
                raise ValueError("The planning source scope differs from its assigned state.")
            context_ids: list[JsonValue] = []
            context_ids.extend(sorted({ref.context_id for ref in scope.context.dt_contexts}))
            if context_ids:
                definitions = schema["$defs"]
                assert isinstance(definitions, dict)
                citation = definitions["PayloadDtCitation"]
                assert isinstance(citation, dict) and isinstance(citation["properties"], dict)
                identity = citation["properties"]["context_id"]
                assert isinstance(identity, dict)
                # Constrain generation to registered identities; the source
                # validator still checks each selected context and entity.
                identity["enum"] = context_ids
            if scope.sop_steps:
                definitions = schema["$defs"]
                assert isinstance(definitions, dict)
                citation = definitions["PayloadSopCitation"]
                assert isinstance(citation, dict) and isinstance(citation["properties"], dict)
                sop_choices = {
                    "evaluation_id": sorted({step.evaluation.evaluation_id for step in scope.sop_steps}),
                    "step_id": sorted({step.step_ref.step_id for step in scope.sop_steps}),
                }
                for field, values in sop_choices.items():
                    exact_ids: list[JsonValue] = []
                    exact_ids.extend(values)
                    identity = citation["properties"][field]
                    assert isinstance(identity, dict)
                    # Generation uses exact registered IDs. Binding still checks
                    # the evaluation/step pair and rejects any altered identity.
                    identity["enum"] = exact_ids
    if request.context.role == ROLE_VERIFICATION:
        document = strict_json_loads(request.messages[-1].content)
        if not isinstance(document, dict):
            raise ValueError("The verifier request needs checked source choices.")
        choices = document.get(CHECKED_CLAIM_SOURCES)
        if not isinstance(choices, dict):
            raise ValueError("The verifier request needs checked source choices.")
        source_ids: set[str] = set()
        for entries in choices.values():
            if not isinstance(entries, list):
                raise TypeError("Claim source choices must be lists.")
            for entry in entries:
                if not isinstance(entry, dict) or not isinstance(entry.get("source_id"), str):
                    raise TypeError("A claim source choice needs its assigned ID.")
                source_ids.add(entry["source_id"])
        definitions = schema["$defs"]
        assert isinstance(definitions, dict)
        claim = definitions["ClaimSourceCheck"]
        assert isinstance(claim, dict) and isinstance(claim["properties"], dict)
        selections = claim["properties"]["source_ids"]
        assert isinstance(selections, dict)
        if source_ids:
            choices_json: list[JsonValue] = []
            choices_json.extend(sorted(source_ids))
            selections["items"] = {"type": "string", "enum": choices_json}
    return schema


class BuildingAnalysisSetup:
    def __init__(
        self, database_url: str, sources: CheckedSources, model: str, *,
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    ) -> None:
        self.sources, self.model = sources, model
        self.max_output_tokens = max_output_tokens
        self.resolver = SopResolverIdentity("building_procedure", "checked_files_and_saved_reports")
        self.engine = create_async_engine(database_url, hide_parameters=True, poolclass=NullPool)
        self.store = PostgresStore(self.engine, sop_resolver=self.resolver)
        registry = building_tool_registry()
        adapter = OpenAIResponsesAdapter(
            api_key=read_process_secret("OPENAI_API_KEY"), registry=registry,
            http_limits=ResponsesHTTPLimits(max_request_bytes=2000000, max_response_bytes=2000000),
            parallel_tool_calls=False, json_object_responses=True,
            response_schema=building_response_schema,
            source_tools_exhausted=building_tools_exhausted,
        )

        records_dir = read_environment("BUILDING_ANALYSIS_RECORDS_DIR", "")
        self.adapter: InferenceAdapter = RecordedBuildingAdapter(adapter, Path(records_dir)) if records_dir else adapter

    def validate_report(self, report: AcceptedEvidence, building: ReportBuildingContext) -> CheckedBuilding:
        selected = self.sources.for_run(building.run.source)
        if not report.record.entity_refs or not (building.latest or building.indicators):
            raise ValueError("The report needs a saved building location and available readings.")
        for indicator in building.indicators:
            if (indicator.room_id not in report.record.entity_refs
                or indicator.observed_at != report.record.observed_at
                or indicator.source_id != report.record.source_id
                or copy_plain_json(report.record.payload.get("smoke_reported")) != {"status":"known","value":indicator.value}):
                raise ValueError("The indicator must match its saved source report.")
        ids = {entity.entity_id for entity in selected.map.entities}
        if any(reference not in ids for reference in report.record.entity_refs):
            raise ValueError("The report refers to a different building.")
        if any(datetime.fromisoformat(value.received_at) > datetime.fromisoformat(building.read_at) for value in (*building.latest, *building.history)):
            raise ValueError("A reading was not available when the report context was saved.")
        if building.report_received_at != report.record.received_at:
            raise ValueError("The context belongs to another report.")
        return selected


    async def read_source_history(
        self, context: ReportBuildingContext, seconds: tuple[int, ...],
    ) -> tuple[TimedReading, ...]:
        batches = await BuildingObservationStore(self.engine).history_at(
            context.run, seconds=seconds, cutoff=datetime.fromisoformat(context.read_at),
        )
        allowed = {(path.point, path.entity_id) for path in context.paths}
        return tuple(
            TimedReading(
                simulation_second=batch.simulation_second,
                simulated_observed_at=context.run.observed_at(batch.simulation_second).isoformat(),
                received_at=batch.received_at, reading=reading,
            )
            for batch in batches for reading in batch.readings
            if (reading.point, reading.entity_id) in allowed
        )

    async def check_sources(self, report: AcceptedEvidence, building: ReportBuildingContext) -> None:
        selected = self.validate_report(report, building)
        await self.store.register_source(
            "procedure_" + hash_bytes(self.sources.procedure_bytes), self.sources.procedure_bytes,
        )
        await self.store.register_source("map_" + hash_bytes(selected.map_bytes), selected.map_bytes)

    def make_runner(self, inputs: BuildingAnalysisInput) -> FixedRoleRun:
        if inputs.basis.run_id != inputs.report.delivery.run_id:
            raise ValueError("The report belongs to another incident run.")
        building = self.validate_report(inputs.report, inputs.building)
        sop = self.sources.procedure
        sop_ref = SopSourceRef(
            schema_id=sop.schema_id, sop_id=sop.sop_id, step_set=sop.step_set,
            artifact_hash=ArtifactHash(**asdict(hash_sop_definition(sop))),
        )
        map_ref = _map_reference(building)
        query = ContextQuery.model_validate({
            "query_id": "reported_building_location", "state": inputs.basis.model_dump(),
            "map_ref": map_ref.model_dump(), "kind": "location",
            "target_entity_id": inputs.report.record.entity_refs[0],
            "relation_types": ["contains", "located_in"], "selected_attribute_ids": [],
            "max_depth": 8, "max_nodes": 128, "as_of": inputs.building.read_at,
            "map_age_limit": {"policy_id": "building_exercise_map", "max_age_ms": 31536000000},
        })
        queries = {"building_location": query}
        equipment_query = building_equipment_query(query, inputs.building, building)
        if equipment_query is not None:
            queries["building_equipment"] = equipment_query
        queries.update(building_air_supply_queries(query, inputs.building))
        queries.update(building_component_queries(query, inputs.building))
        access = BuildingMapAccess(tuple(queries.values()), building.map)
        dependencies = DtVerificationDependencies(_NoDetachedContexts(), access, _now, _new_id)
        observations = SourceObservationStore(
            self.engine, sop_resolver=self.resolver, dt_verification=dependencies,
        )

        async def selection(state: IncidentState, contexts: tuple[DtContext, ...]) -> EvaluationInput:
            records = await self.store.evidence_many(
                state.run_id, tuple(ref.evidence_id for ref in state.evidence_refs),
            )
            return EvaluationInput.model_validate({
                "state": bind_incident_state(state).model_dump(),
                "resolver_id": self.resolver.resolver_id, "source_rules": self.resolver.source_rules,
                # SOP checks the complete State; model input remains room-scoped.
                "evidence_sources": building_evidence_catalogue(records),
                "sop_sources": [sop_ref.model_dump()],
                "map_refs": [map_ref.model_dump()] if contexts else [],
                "dt_contexts": [
                    {"schema_id": "dt_context", "context_id": value.context_id,
                     "artifact_hash": hash_dt_context(value).model_dump()} for value in contexts
                ],
                "operator_sources": [], "item_bindings": [],
                "targets": [
                    {"kind": "step", "step_ref": {
                        "sop_id": sop.sop_id, "step_set": sop.step_set, "step_id": step.step_id,
                    }} for step in sop.steps
                ],
            })

        async def source_factory(
            connection: AsyncConnection, state: IncidentState, contexts: tuple[DtContext, ...],
        ) -> StateToolSources:
            chosen = await selection(state, contexts)
            reader = await sop_sources(connection, state, chosen, self.resolver)
            service = await connection.run_sync(
                lambda sync: observed_context_service(sync, state, dependencies)
            )
            current_queries = {
                name: value.model_copy(update={"state": bind_incident_state(state)})
                for name, value in queries.items()
            }
            return StateToolSources(
                reader, {"building_procedure": chosen}, service,
                current_queries, lambda value: None,
            )

        async def include_sources(
            connection: AsyncConnection, history: ToolEpisodeHistory, read_ids: tuple[str, ...],
        ) -> tuple[str, ...]:
            return await refresh_building_sources(
                connection, history, read_ids, sources=observations, source_factory=source_factory,
            )

        # The selected resources are stable across the workflow's state revisions.
        initial_selection = EvaluationInput.model_validate({
            "state": inputs.basis.model_dump(), "resolver_id": self.resolver.resolver_id,
            "source_rules": self.resolver.source_rules, "evidence_sources": [],
            "sop_sources": [sop_ref.model_dump()], "map_refs": [], "dt_contexts": [],
            "operator_sources": [], "item_bindings": [],
            "targets": [{"kind": "step", "step_ref": {
                "sop_id": sop.sop_id, "step_set": sop.step_set, "step_id": step.step_id,
            }} for step in sop.steps],
        })
        profile = build_analysis_profile(self.model, state_source_profile(
            {"building_procedure": initial_selection}, queries,
        ), max_output_tokens=self.max_output_tokens)
        trace = TraceSession(FixedRoleTrace.model_validate({
            "schema_id": "fixed_role_trace", "run_id": inputs.basis.run_id,
            "incident_id": inputs.basis.incident_id, "trace_id": inputs.trace_id,
            "config": {"config_id": profile.profile_id, "config_hash": {
                "status": "computed", "value": hash_bytes(write_model_json(profile)),
                "hash_algorithm": SHA256_ALGORITHM, "json_format": JSON_FORMAT_RFC8785,
                "hash_fields": "fixed_role_profile",
            }},
            "retry_of_run_id": None, "trace_status": "open",
            "limits": profile.trace_limits.model_dump(), "events": [],
        }), new_id=_new_id, clock=lambda: datetime.now(UTC), monotonic=time.monotonic)
        return build_five_role_runner(
            observations, service_id=ANALYSIS_SERVICE_ID, profile=profile,
            select_verifier_sources=True,
            adapter=self.adapter, new_call_id=_new_id, clock=_now,
            source_factory=source_factory, trace=trace,
            prepare_request=building_request_context(inputs, source_guide=building_source_guide(queries, building)),
            include_prior_receipts=include_sources, can_cite_evidence=building_evidence_filter(inputs),
        )


def build_analysis_installation(*, database_url: str) -> BuildingAnalysisInstallation:
    model = read_environment("BUILDING_ANALYSIS_MODEL", "")
    source_file = read_environment("BUILDING_ANALYSIS_SOURCE_PROFILE", "")
    if not model or not source_file:
        raise ValueError("Set BUILDING_ANALYSIS_MODEL and BUILDING_ANALYSIS_SOURCE_PROFILE.")
    try:
        max_output_tokens = int(read_environment(
            "BUILDING_ANALYSIS_MAX_OUTPUT_TOKENS", str(DEFAULT_MAX_OUTPUT_TOKENS),
        ))
        if max_output_tokens <= 0:
            raise ValueError
    except ValueError:
        raise ValueError("BUILDING_ANALYSIS_MAX_OUTPUT_TOKENS must be a positive integer.") from None
    sources = load_analysis_sources(Path(source_file))
    setup = BuildingAnalysisSetup(database_url, sources, model, max_output_tokens=max_output_tokens)
    reading_plans = CalibratedReadingPlans(sources, setup.read_source_history)
    return BuildingAnalysisInstallation(
        setup.check_sources, {B3: FixedBuildingAnalysis(setup.make_runner, BuildingSourceStore(setup.engine))},
        plan_source_readings=reading_plans.plan, register_reading_reference=reading_plans.register_reference,
    )
