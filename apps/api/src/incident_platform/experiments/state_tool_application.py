"""State-B2 source tools with explicit genuine durable command ownership."""

import asyncio
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Literal

import rfc8785
from pydantic import BaseModel, JsonValue

from incident_platform.contracts.artifact_references import DtContextArtifactRef, EvaluationRef
from incident_platform.contracts.source_snapshot import source_snapshot
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.digital_twin.context import hash_dt_context
from incident_platform.digital_twin.context_model import ContextQuery, DtContext
from incident_platform.digital_twin.context_service import ContextService
from incident_platform.evidence.loader import dump_evidence
from incident_platform.experiments.owned_tool_sources import SelectedObservationOwner
from incident_platform.experiments.source_material import SourceMaterial, SourceMaterialCapture
from incident_platform.experiments.source_tool_model import (
    SourceToolObservation,
    SourceToolSelection,
    source_tool_definition,
    source_tool_resource_kind,
)
from incident_platform.experiments.source_tool_profile import (
    SourceToolProfile,
    state_source_profile,
)
from incident_platform.experiments.source_tool_update import SourceToolPhase, SourceToolUpdate
from incident_platform.experiments.tool_loop import ToolTurn
from incident_platform.experiments.tool_state import (
    DurableToolStateSession,
    commit_observed_tool_delta,
)
from incident_platform.inference.model import RunContext, ToolDeclaration
from incident_platform.output.common_acceptance import CommonAcceptanceBinding
from incident_platform.output.common_context import CommonOutputContext
from incident_platform.output.common_validator import CommonSources
from incident_platform.output.full_model import StateOutputBasis
from incident_platform.output.full_validator import ExecutionCounts
from incident_platform.persistence.errors import CommitOutcomeUnknown
from incident_platform.persistence.observation_records import SourceObservationReceipt
from incident_platform.persistence.observation_view import VerifiedObservationView
from incident_platform.persistence.observations import SourceObservationStore
from incident_platform.persistence.tool_commands import (
    SourceToolOperation,
    owned_tool_cause,
    source_changes,
)
from incident_platform.sop.evaluation import hash_sop_evaluation
from incident_platform.sop.evaluation_model import SopEvaluation
from incident_platform.sop.evaluation_sources import (
    EvaluationInput,
    EvidenceSourceRef,
)
from incident_platform.sop.source_context import SopSourceReader
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.delta import (
    IncrementRoutingCounter,
    StateChange,
    StateDelta,
    parse_state_delta,
)
from incident_platform.state.loader import dump_incident_state, parse_incident_state
from incident_platform.state.model import IncidentState
from incident_platform.state.transition import TRANSITION_RULES_VERSION
from incident_platform.tools.executor import ToolRegistry
from incident_platform.tools.model import ToolExecution
from incident_platform.tracing.session import TraceSession


@dataclass(frozen=True)
class StateToolSources:
    """Actual installed source ports plus selectors; neither archives nor models install these."""

    reader: SopSourceReader
    evaluations: dict[str, EvaluationInput]
    context_service: ContextService | None
    queries: dict[str, ContextQuery]
    retain_context: Callable[[DtContext], None]


@dataclass(frozen=True)
class StateReplayContext:
    source_profile: SourceToolProfile
    reasoning_input: dict[str, JsonValue]
    context: CommonOutputContext
    acceptance: CommonAcceptanceBinding
    retained_state: IncidentState


StateSourcesFactory = Callable[[IncidentState, tuple[DtContext, ...]], Awaitable[StateToolSources]]


class StateToolApplication:
    """Uses source-selected inputs and durable source commands, never generic Delta replay.

    The installed factory reads actual current State/source/history and permission
    owners. A distinct visible current-basis refresh follows the one source/count
    commit. Original n production is never relabeled as fresh at n+1.
    """

    def __init__(
        self, *, session: DurableToolStateSession, sources: StateSourcesFactory,
        acceptance: CommonAcceptanceBinding, new_id: Callable[[], str], clock: Callable[[], str],
        trace: TraceSession, observations: SourceObservationStore,
        observation_owner: SelectedObservationOwner,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._session, self._sources, self._trace = session, sources, trace
        self._acceptance = acceptance.checked()
        self._new_id, self._clock, self._monotonic = new_id, clock, monotonic
        self._updates: list[SourceToolUpdate] = []
        self._observations, self._owner = observations, observation_owner
        self._receipts: dict[str, SourceObservationReceipt] = {}
        self._pending_observation: str | None = None
        self._material = SourceMaterialCapture()
        self._evaluations: dict[str, SopEvaluation] = {}
        self._contexts: dict[str, DtContext] = {}
        self._pending: dict[str, tuple[SourceToolObservation, StateToolSources]] = {}
        self._seen: set[str] = set()

    @property
    def observation_store(self) -> SourceObservationStore:
        """Actual installed production owner for transaction-scoped terminal composition."""
        return self._observations

    @property
    def source_factory(self) -> StateSourcesFactory:
        """Installed current-State source factory, not a retained-input authority substitute."""
        return self._sources

    @property
    def source_material(self) -> tuple[SourceMaterial, ...]:
        return self._material.records

    def _capture_snapshots(self, view: VerifiedObservationView | None,
                           receipts: tuple[SourceObservationReceipt, ...]) -> None:
        if view is None:
            return
        for receipt in receipts:
            artifact = receipt.artifact
            references = artifact.input.dt_snapshots if isinstance(artifact, SopEvaluation) else (artifact.query.snapshot,)
            for reference in references:
                expected = type(reference).model_validate(source_snapshot(reference))
                raw = view.evaluation_owner.load_snapshot(type(reference).model_validate(source_snapshot(expected)))
                self._material.record("dt_snapshot", expected, raw)

    def _capture_sops(self, reader: SopSourceReader, evaluations: dict[str, EvaluationInput]) -> None:
        from incident_platform.contracts.artifact_references import SopSourceRef

        for selection in evaluations.values():
            for reference in selection.sop_sources:
                expected = SopSourceRef.model_validate(source_snapshot(reference))
                raw = reader.sop_json(SopSourceRef.model_validate(source_snapshot(expected)))
                self._material.record("sop_definition", expected, raw)

    @property
    def pending_observation_receipt(self) -> str | None:
        return self._pending_observation

    @property
    def observation_receipt_ids(self) -> tuple[str, ...]:
        return tuple(self._receipts)

    async def prepare(self, counts: ExecutionCounts) -> ToolTurn:
        if self._pending_observation is not None:
            raise CommitOutcomeUnknown()
        state = await self._session.check_current()
        binding = bind_incident_state(state)
        sources = await self._sources(parse_incident_state(dump_incident_state(state)), tuple(
            DtContext.model_validate(source_snapshot(c)) for c in self._contexts.values()
            if c.query.state == binding
        ))
        canonical_evidence = await self._session.evidence_records()
        if bind_incident_state(self._session.current_state) != binding:
            raise ValueError("State changed while preparing source owners")
        expected = {(r.run_id, r.evidence_id) for r in state.evidence_refs}
        actual = {(state.run_id, record.evidence_id) for record in canonical_evidence}
        if actual != expected or len(actual) != len(canonical_evidence):
            raise ValueError("source factory must supply complete canonical State evidence")
        evaluations = {
            key: EvaluationInput.model_validate(source_snapshot(value))
            for key, value in sources.evaluations.items()
        }
        queries = {
            key: ContextQuery.model_validate(source_snapshot(value))
            for key, value in sources.queries.items()
        }
        selectors: tuple[tuple[str, EvaluationInput | ContextQuery], ...] = (
            *evaluations.items(), *queries.items(),
        )
        for key, selector in selectors:
            SourceToolSelection(resource_id=key)
            if selector.state != binding:
                raise ValueError("source selector is not bound to actual current State")
        selected = StateToolSources(
            sources.reader, evaluations, sources.context_service,
            queries, sources.retain_context,
        )
        current_ids = tuple(r.receipt_id for r in self._receipts.values() if r.basis == binding)
        self._owner.clear()
        view = await self._owner.select(current_ids, binding) if current_ids else None
        await self._session.check_current()
        self._capture_sops(selected.reader, evaluations)
        self._capture_snapshots(view, tuple(r for r in self._receipts.values() if r.basis == binding))
        app = self

        class Permissions:
            def authorize(self, context: RunContext, tool: ToolDeclaration, args: BaseModel) -> bool:
                request = SourceToolSelection.model_validate(args)
                kind = source_tool_resource_kind(tool.name)
                return (
                    (context.run_id, context.incident_id, context.state_version)
                    == (state.run_id, state.incident_id, state.state_version)
                    and bind_incident_state(app._session.current_state) == binding
                    and tool.version == "1.0.0"
                    and (
                        kind == "dt" and request.resource_id in queries
                        or kind == "sop"
                        and request.resource_id in evaluations
                    )
                )

        async def sop(context: RunContext, args: BaseModel) -> SourceToolObservation:
            return await self._evaluate(selected, args, "sop_evaluate")

        async def missing(context: RunContext, args: BaseModel) -> SourceToolObservation:
            return await self._evaluate(selected, args, "sop_missing")

        async def dt(context: RunContext, args: BaseModel) -> SourceToolObservation:
            resource = SourceToolSelection.model_validate(args).resource_id
            if selected.context_service is None:
                raise ValueError("actual context source and permission owner are unavailable")
            self._begin_observation()
            assert self._pending_observation is not None
            receipt = await self._observations.observe_dt(
                self._pending_observation, selected.queries[resource]
            )
            return self._produced(receipt, resource, "dt_retrieve", selected)

        registry = ToolRegistry((
            source_tool_definition("source.sop.evaluate", sop),
            source_tool_definition("source.sop.missing", missing),
            source_tool_definition("source.dt.retrieve", dt),
        ))
        current_evaluations = tuple(
            EvaluationRef(schema_id="sop_evaluation", schema_version="1.0.0",
                          evaluation_id=e.evaluation_id, artifact_hash=hash_sop_evaluation(e))
            for e in self._evaluations.values() if e.input.state == binding
        )
        current_contexts = tuple(
            self._context_reference(c) for c in self._contexts.values() if c.query.state == binding
        )
        context = CommonOutputContext(
            schema_id="output_acceptance_context", schema_version="1.0.0",
            run_id=state.run_id, incident_id=state.incident_id,
            basis=StateOutputBasis(kind="state", state=binding),
            evidence_sources=tuple(EvidenceSourceRef(
                schema_id="evidence_record", schema_version=e.schema_version,
                run_id=state.run_id, evidence_id=e.evidence_id,
            ) for e in canonical_evidence), sop_evaluations=current_evaluations,
            dt_contexts=current_contexts, counts=counts, bundle=self._acceptance.bundle,
        )
        acceptance = CommonAcceptanceBinding(
            self._acceptance.bundle, self._acceptance.assessor_identity, self._acceptance.assessor,
            CommonSources(state_sources=selected.reader,
                          state_evaluation_owner=None if view is None else view.evaluation_owner,
                          state_context=None if view is None else view.context_service),
        )
        return ToolTurn(
            {"current_state": dump_incident_state(state),
             "canonical_evidence_records": [dump_evidence(e) for e in canonical_evidence],
             "source_resources": {"sop": list(evaluations), "dt": list(queries)},
             "output_context": context.model_dump(mode="json")},
            context, registry, Permissions(), acceptance, state, state_source_profile(evaluations, queries),
        )

    async def retained_owned_observations(
        self, receipt_ids: tuple[str, ...]
    ) -> tuple[SourceObservationReceipt, ...]:
        """Read actual receipt identities for comparison; this alone is not fresh acceptance."""
        ids = tuple(receipt_ids)
        if len(set(ids)) != len(ids):
            raise ValueError("owned observation receipt identity cannot repeat")
        state = self._session.current_state
        result = []
        for identity in ids:
            receipt = await self._observations.receipt(identity)
            if receipt is None or receipt.receipt_id != identity or (
                receipt.basis.run_id, receipt.basis.incident_id
            ) != (state.run_id, state.incident_id):
                raise ValueError("actual owned receipt is unavailable or belongs to another attempt")
            result.append(receipt)
        return tuple(result)

    async def verify_owned_selection(
        self, observation: SourceToolObservation, receipt: SourceObservationReceipt,
        all_receipts: tuple[SourceObservationReceipt, ...], profile: SourceToolProfile,
    ) -> None:
        """Compare original production selectors with installed application selection.

        The receipt's original request preserves target ordering; the canonical
        artifact alone cannot establish the producer's resource selection.
        """
        expected = SourceToolObservation.model_validate(source_snapshot(observation))
        selected_profile = SourceToolProfile.model_validate(source_snapshot(profile))
        if rfc8785.dumps(expected.artifact.model_dump(mode="json")) != rfc8785.dumps(receipt.artifact.model_dump(mode="json")):
            raise ValueError("tool observation differs from its actual production receipt")
        state = await self._session.retained_state_at(receipt.basis)
        same_basis = tuple(r for r in all_receipts if r.basis == receipt.basis)
        view = await self._observations.load_verified_view(tuple(r.receipt_id for r in same_basis),
                                                         receipt.basis, position="historical")
        contexts = tuple(r.artifact for r in same_basis if isinstance(r.artifact, DtContext))
        installed = await self._sources(parse_incident_state(dump_incident_state(state)), contexts)
        evaluations = {key: EvaluationInput.model_validate(source_snapshot(value))
                       for key, value in installed.evaluations.items()}
        queries = {key: ContextQuery.model_validate(source_snapshot(value)) for key, value in installed.queries.items()}
        if rfc8785.dumps(state_source_profile(evaluations, queries).model_dump(mode="json")) != rfc8785.dumps(
            selected_profile.model_dump(mode="json")
        ):
            raise ValueError("owned production profile differs from actual installed selectors")
        document = strict_json_loads(receipt.request_document)
        if not isinstance(document, dict):
            raise TypeError("actual producer request is unavailable")
        if isinstance(receipt.artifact, SopEvaluation):
            selector = evaluations.get(expected.resource_id)
            if selector is None or rfc8785.dumps(document.get("input")) != rfc8785.dumps(selector.model_dump(mode="json")):
                raise ValueError("owned SOP production differs from selected complete ordered input")
        else:
            query = queries.get(expected.resource_id)
            if query is None or rfc8785.dumps(document.get("query")) != rfc8785.dumps(query.model_dump(mode="json")):
                raise ValueError("owned DT production differs from selected exact query")
        self._capture_sops(installed.reader, evaluations)
        self._capture_snapshots(view, same_basis)

    async def verified_replay_context(
        self, expected: CommonOutputContext, receipt_ids: tuple[str, ...],
        *, position: Literal["current", "historical"] = "current",
    ) -> StateReplayContext:
        """Resolve original production through the installed ledger, without tool/State writes."""
        if position not in ("current", "historical"):
            raise ValueError("explicit current or historical replay position required")
        selected = CommonOutputContext.model_validate(source_snapshot(expected))
        ids = tuple(receipt_ids)
        if len(set(ids)) != len(ids):
            raise ValueError("owned observation receipt identity cannot repeat")
        if not isinstance(selected.basis, StateOutputBasis):
            raise TypeError("State replay cannot consume raw evidence basis")
        state = (await self._session.check_current() if position == "current" else
                 await self._session.retained_state_at(selected.basis.state))
        basis = bind_incident_state(state)
        if selected.basis.state != basis:
            raise ValueError("replayed output requires its exact actual current State")
        receipts = []
        groups: dict[str, list[SourceObservationReceipt]] = {}
        for identity in ids:
            receipt = await self._observations.receipt(identity)
            if receipt is None or receipt.receipt_id != identity:
                raise ValueError("actual owned production receipt is unavailable")
            if (receipt.basis.run_id, receipt.basis.incident_id) != (state.run_id, state.incident_id):
                raise ValueError("owned production receipt belongs to another attempt")
            receipts.append(receipt)
            groups.setdefault(receipt.basis.model_dump_json(), []).append(receipt)
        for group in groups.values():
            await self._observations.load_verified_view(tuple(r.receipt_id for r in group),
                group[0].basis, position="historical")
        current = tuple(r for r in receipts if r.basis == basis)
        owned = tuple(r.reference for r in current)
        if any(ref not in owned for ref in (*selected.sop_evaluations, *selected.dt_contexts)):
            raise ValueError("current output references lack exact owned production receipts")
        contexts = tuple(r.artifact for r in current if isinstance(r.artifact, DtContext)
                         and r.reference in selected.dt_contexts)
        sources = await self._sources(parse_incident_state(dump_incident_state(state)), contexts)
        records = await self._session.evidence_records()
        expected_refs = tuple(EvidenceSourceRef(schema_id="evidence_record", schema_version=e.schema_version,
            run_id=state.run_id, evidence_id=e.evidence_id) for e in records)
        original_state_refs = {(r.run_id, r.evidence_id) for r in state.evidence_refs}
        if original_state_refs != {(r.run_id, r.evidence_id) for r in expected_refs}:
            raise ValueError("historical source basis differs from actual ingestion evidence")
        actual = CommonOutputContext(schema_id="output_acceptance_context", schema_version="1.0.0",
            run_id=state.run_id, incident_id=state.incident_id,
            basis=StateOutputBasis(kind="state", state=basis), evidence_sources=expected_refs,
            sop_evaluations=selected.sop_evaluations, dt_contexts=selected.dt_contexts,
            counts=selected.counts, bundle=self._acceptance.bundle)
        if rfc8785.dumps(actual.model_dump(mode="json")) != rfc8785.dumps(selected.model_dump(mode="json")):
            raise ValueError("replayed output differs from actual selected evidence/policy/State")
        evaluations = {key: EvaluationInput.model_validate(source_snapshot(value))
                       for key, value in sources.evaluations.items()}
        queries = {key: ContextQuery.model_validate(source_snapshot(value))
                   for key, value in sources.queries.items()}
        replay_selectors: tuple[tuple[str, EvaluationInput | ContextQuery], ...] = (*evaluations.items(), *queries.items())
        for key, selector in replay_selectors:
            SourceToolSelection(resource_id=key)
            if selector.state != basis:
                raise ValueError("installed replay selector differs from actual historical State")
        view = await self._observations.load_verified_view(tuple(r.receipt_id for r in current),
            basis, position=position) if current else None
        self._capture_sops(sources.reader, evaluations)
        self._capture_snapshots(view, current)
        binding = CommonAcceptanceBinding(self._acceptance.bundle, self._acceptance.assessor_identity,
            self._acceptance.assessor, CommonSources(state_sources=sources.reader,
                state_evaluation_owner=None if view is None else view.evaluation_owner,
                state_context=None if view is None else view.context_service))
        if position == "current":
            await self._session.check_current()
        return StateReplayContext(state_source_profile(evaluations, queries), {"current_state": dump_incident_state(state),
            "canonical_evidence_records": [dump_evidence(e) for e in records],
            "source_resources": {"sop": list(evaluations), "dt": list(queries)},
            "output_context": actual.model_dump(mode="json")}, actual, binding, state)

    def _begin_observation(self) -> None:
        if self._pending_observation is not None:
            raise CommitOutcomeUnknown()
        self._pending_observation = self._new_id()

    async def _evaluate(
        self, sources: StateToolSources, args: BaseModel,
        operation: Literal["sop_evaluate", "sop_missing"],
    ) -> SourceToolObservation:
        resource = SourceToolSelection.model_validate(args).resource_id
        self._begin_observation()
        assert self._pending_observation is not None
        receipt = await self._observations.observe_sop(
            self._pending_observation, self._new_id(), sources.evaluations[resource]
        )
        return self._produced(receipt, resource, operation, sources)

    def _produced(
        self, receipt: SourceObservationReceipt, resource: str,
        operation: Literal["sop_evaluate", "sop_missing", "dt_retrieve"],
        sources: StateToolSources,
    ) -> SourceToolObservation:
        if receipt.receipt_id != self._pending_observation:
            raise ValueError("production receipt differs from original requested identity")
        result = self._observe(resource, operation, receipt.artifact, sources)
        self._receipts[receipt.receipt_id] = receipt
        self._pending_observation = None
        return result

    def _observe(
        self, resource: str, operation: Literal["sop_evaluate", "sop_missing", "dt_retrieve"],
        artifact: SopEvaluation | DtContext, sources: StateToolSources,
    ) -> SourceToolObservation:
        identity = artifact.evaluation_id if isinstance(artifact, SopEvaluation) else artifact.context_id
        if identity in self._seen:
            raise ValueError("source observation identity cannot be reused")
        result = SourceToolObservation(
            schema_id="source_tool_observation", schema_version="1.0.0",
            resource_id=resource, operation=operation, artifact=artifact,
        )
        self._seen.add(identity)
        self._pending[identity] = result, sources
        return result

    @staticmethod
    def _context_reference(context: DtContext) -> DtContextArtifactRef:
        return DtContextArtifactRef(
            schema_id="dt_context", schema_version="1.0.0", context_id=context.context_id,
            artifact_hash=hash_dt_context(context),
        )

    @property
    def tool_updates(self) -> tuple[SourceToolUpdate, ...]:
        return tuple(SourceToolUpdate.model_validate(source_snapshot(v)) for v in self._updates)

    @asynccontextmanager
    async def _phase(self, name: Literal["source_count_commit", "current_basis_refresh"],
                     phases: list[SourceToolPhase]) -> AsyncIterator[None]:
        started, tick = self._clock(), self._monotonic()
        status: Literal["succeeded", "error", "cancelled"] = "succeeded"
        original: BaseException | None = None
        try:
            yield
        except (Exception, asyncio.CancelledError) as error:
            original = error
            status = "cancelled" if isinstance(error, asyncio.CancelledError) else "error"
            raise
        finally:
            try:
                phases.append(SourceToolPhase(phase=name, started_at=started, finished_at=self._clock(),
                    duration_ms=round((self._monotonic() - tick) * 1000), status=status))
            except (Exception, asyncio.CancelledError):
                if original is None:
                    raise
                original.add_note("compound source phase timing could not be retained")

    async def _refresh(self, original: SourceToolObservation, expected_profile: SourceToolProfile) -> SourceToolObservation:
        state = await self._session.check_current()
        basis = bind_incident_state(state)
        installed = await self._sources(parse_incident_state(dump_incident_state(state)), ())
        selected = StateToolSources(installed.reader,
            {key: EvaluationInput.model_validate(source_snapshot(value)) for key, value in installed.evaluations.items()},
            installed.context_service,
            {key: ContextQuery.model_validate(source_snapshot(value)) for key, value in installed.queries.items()},
            installed.retain_context)
        if rfc8785.dumps(expected_profile.model_dump(mode="json")) != rfc8785.dumps(
            state_source_profile(selected.evaluations, selected.queries).model_dump(mode="json")
        ):
            raise ValueError("source selectors changed during the current-basis refresh")
        refresh_selectors: tuple[EvaluationInput | ContextQuery, ...] = (
            *selected.evaluations.values(), *selected.queries.values())
        if any(v.state != basis for v in refresh_selectors):
            raise ValueError("refresh selectors do not name the actual committed basis")
        await self._session.check_current()
        if original.operation == "dt_retrieve":
            self._begin_observation()
            assert self._pending_observation is not None
            receipt = await self._observations.observe_dt(self._pending_observation,
                                                         selected.queries[original.resource_id])
            refreshed = self._produced(receipt, original.resource_id, original.operation, selected)
        else:
            refreshed = await self._evaluate(selected, SourceToolSelection(resource_id=original.resource_id),
                                             original.operation)
        artifact = refreshed.artifact
        assert isinstance(artifact, SopEvaluation | DtContext)
        identity = artifact.evaluation_id if isinstance(artifact, SopEvaluation) else artifact.context_id
        self._pending.pop(identity)
        selected_receipts = tuple(r for r in self._receipts.values() if r.basis == basis)
        view = await self._owner.select(tuple(r.receipt_id for r in selected_receipts), basis)
        self._capture_snapshots(view, selected_receipts)
        if bind_incident_state(await self._session.check_current()) != basis:
            raise ValueError("State head changed while refreshing source production")
        if isinstance(artifact, SopEvaluation):
            self._evaluations[original.resource_id] = artifact
        else:
            self._contexts[original.resource_id] = artifact
        return refreshed

    async def consume(self, execution: ToolExecution) -> SourceToolUpdate:
        if execution.status != "succeeded" or not execution.handler_invoked:
            raise ValueError("only successful actual source observations may be consumed")
        result = SourceToolObservation.model_validate(execution.result)
        artifact = result.artifact
        if not isinstance(artifact, SopEvaluation | DtContext):
            raise TypeError("raw source observations cannot update State")
        identity = artifact.evaluation_id if isinstance(artifact, SopEvaluation) else artifact.context_id
        selected = self._pending.pop(identity, None)
        if selected is None or selected[0].model_dump_json() != result.model_dump_json():
            raise ValueError("source observation was not produced by this installed application")
        original, sources = selected
        expected_profile = state_source_profile(sources.evaluations, sources.queries)
        state = await self._session.check_current()
        before = bind_incident_state(state)
        binding = artifact.input.state if isinstance(artifact, SopEvaluation) else artifact.query.state
        if binding != before:
            raise ValueError("source observation became stale before the command")
        original_receipts = [r for r in self._receipts.values()
                             if r.basis == before and r.artifact.schema_id == artifact.schema_id
                             and r.artifact.model_dump_json() == artifact.model_dump_json()]
        if len(original_receipts) != 1:
            raise ValueError("actual unique production receipt required")
        owned = original_receipts[0]
        dependencies = []
        if isinstance(artifact, SopEvaluation):
            for reference in artifact.input.dt_contexts:
                matches = [r for r in self._receipts.values()
                           if r.basis == before and r.reference == reference
                           and isinstance(r.artifact, DtContext)]
                if len(matches) != 1:
                    raise ValueError("actual unique same-basis DT dependency receipt required")
                dependencies.append(matches[0])
        selected_receipts = (owned, *dependencies)
        # Inventory only selects IDs: the independent owner reloads exact ledger
        # rows and verifies every source and permission at the current basis.
        view = await self._owner.select(tuple(r.receipt_id for r in selected_receipts), before)
        self._capture_snapshots(view, selected_receipts)
        if bind_incident_state(await self._session.check_current()) != before:
            raise ValueError("State changed before owned source/count admission")
        operation: SourceToolOperation = ("dt_context" if isinstance(artifact, DtContext) else
            "sop_missing" if original.operation == "sop_missing" else "sop_applicability")
        changes = (*source_changes(state, artifact, operation),
                   IncrementRoutingCounter(op="increment_routing_counter", counter="retrieval"))
        document = self._delta(state, changes).model_dump(mode="json")
        document["cause"] = owned_tool_cause(owned.receipt_id, operation)
        command = parse_state_delta(document)
        command_id = self._new_id()
        phases: list[SourceToolPhase] = []
        after = None
        refresh = None
        refresh_id = None
        original_ids = set(self._receipts)
        try:
            async with self._phase("source_count_commit", phases):
                receipt = await commit_observed_tool_delta(self._session, self._trace, command,
                    receipt_id=command_id, artifact=artifact if isinstance(artifact, SopEvaluation)
                    else self._context_reference(artifact), operation=operation,
                    observation_receipt_id=owned.receipt_id)
                after = receipt.after
            async with self._phase("current_basis_refresh", phases):
                refresh = await self._refresh(original, expected_profile)
                refresh_id = next(r.receipt_id for r in self._receipts.values()
                                  if r.artifact.model_dump_json() == refresh.artifact.model_dump_json())
        except (Exception, asyncio.CancelledError) as error:
            # A refresh may have committed before a later source/head check fails.
            # Preserve that real receipt as an observation, never as successful acceptance.
            produced_refresh = [r for identity, r in self._receipts.items() if identity not in original_ids]
            if len(produced_refresh) == 1:
                retained_refresh = produced_refresh[0]
                refresh_id = retained_refresh.receipt_id
                refresh = SourceToolObservation(schema_id="source_tool_observation", schema_version="1.0.0",
                    resource_id=original.resource_id, operation=original.operation, artifact=retained_refresh.artifact)
            try:
                self._updates.append(SourceToolUpdate(schema_id="source_tool_update", schema_version="1.0.0",
                    action_id=execution.action_id, original_receipt_id=owned.receipt_id, before=before,
                    command_receipt_id=command_id, after=after,
                    refresh_receipt_id=self._pending_observation or refresh_id, refresh=refresh,
                    phases=tuple(phases), status="failed"))
            except (Exception, asyncio.CancelledError):  # noqa: BLE001 - preserve the original source/command failure
                error.add_note("compound source failure observation could not be retained")
            raise
        update = SourceToolUpdate(schema_id="source_tool_update", schema_version="1.0.0",
            action_id=execution.action_id, original_receipt_id=owned.receipt_id, before=before,
            command_receipt_id=command_id, after=after, refresh_receipt_id=refresh_id,
            refresh=refresh, phases=tuple(phases), status="completed")
        self._updates.append(update)
        return update

    def _delta(self, state: IncidentState, changes: tuple[StateChange, ...]) -> StateDelta:
        return parse_state_delta({
            "schema_id": "state_delta", "schema_version": "1.0.0",
            "delta_id": self._new_id(), "run_id": state.run_id, "incident_id": state.incident_id,
            "from_state_version": state.state_version, "to_state_version": state.state_version + 1,
            "actor": {"kind": "service", "actor_id": "common-source-tools", "role": None},
            "cause": "Explicit independently verified source-tool observation.",
            "created_at": self._clock(), "transition_rules_version": TRANSITION_RULES_VERSION,
            "references": {"evidence_refs": [], "sop_refs": [], "digital_twin_refs": []},
            "changes": [change.model_dump(mode="json") for change in changes],
        })
