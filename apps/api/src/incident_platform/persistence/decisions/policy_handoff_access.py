"""Check the reason the run stopped before saving a handoff."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from incident_platform.agents.route_choices import ROUTE_HANDOFF
from incident_platform.agents.router import RoutingFacts, choose_action
from incident_platform.common.json_bytes import write_model_json, write_stable_json
from incident_platform.contracts.artifact_references import DtContextArtifactRef
from incident_platform.contracts.source_copy import copy_source_values
from incident_platform.output.full_model import StateOutputBasis
from incident_platform.output.policy_handoff import (
    PolicyHandoffObservation,
    PolicyHandoffProfile,
    StopExecutionReference,
    StopReason,
)
from incident_platform.persistence.adaptive.adaptive_run_records import (
    ROUTE_HANDOFF_PROPOSAL,
    AdaptiveHistory,
    RouteAdmitted,
    replay_adaptive,
)
from incident_platform.persistence.adaptive.adaptive_run_store import AdaptiveAdmissionStore
from incident_platform.persistence.errors import (
    POLICY_HANDOFF_STALE,
    CommitOutcomeUnknown,
    PersistenceError,
)
from incident_platform.persistence.observation_records import read_observation
from incident_platform.persistence.schema import incident_heads
from incident_platform.persistence.state_rows import incident_scope
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.loader import parse_incident_state
from incident_platform.state.model import CONFLICT_OPEN, IncidentState
from incident_platform.state.policy_handoff_state import policy_bytes


@dataclass(frozen=True)
class CheckPolicyHandoff:
    state: IncidentState
    observation: PolicyHandoffObservation
    current_guard: Callable[[], None]


class PolicyStopCheck:
    """Opt-in installed capability; existing adaptive profile behavior is unchanged."""

    def __init__(self, adaptive: AdaptiveAdmissionStore, profile: PolicyHandoffProfile) -> None:
        self.adaptive = adaptive
        self.profile = PolicyHandoffProfile.model_validate(copy_source_values(profile))
        self._expected = policy_bytes(self.profile)
        self._installed = (adaptive, adaptive.sources, adaptive.sources.engine)

    @property
    def engine(self) -> AsyncEngine:
        return self._installed[2]

    def check(self) -> None:
        if (
            any(
                a is not b
                for a, b in zip(
                    (self.adaptive, self.adaptive.sources, self.adaptive.sources.engine),
                    self._installed,
                    strict=True,
                )
            )
            or policy_bytes(self.profile) != self._expected
        ):
            raise PersistenceError(
                "POLICY_HANDOFF_INSTALLATION", "original stop installation changed"
            )
        self.adaptive.check()

    async def prepare_on(
        self, connection: AsyncConnection, selected: StopExecutionReference
    ) -> CheckPolicyHandoff:
        self.check()
        reference = StopExecutionReference.model_validate(copy_source_values(selected))
        expected_selector = policy_bytes(reference)
        store = self.adaptive
        if connection.engine is not self.engine or not connection.in_transaction():
            raise ValueError("Stopping on policy requires an active transaction from the installed store.")
        history = await store._load(connection, reference.execution_id, lock=True)
        if (
            history.step_to_finish is not None
            or (history.verification_started and history.completion is None)
            or history.verification_request is not None
            and history.verification_result is None
        ):
            raise CommitOutcomeUnknown()
        route = history.events[-1].observation if history.events else None
        if (
            reference.service_id != store.service_id
            or reference.event_sequence != len(history.events) - 1
            or reference.event_hash != history.last_hash
            or not history.stopped
            or not isinstance(route, RouteAdmitted)
            or route.action != ROUTE_HANDOFF
            or route.disposition != ROUTE_HANDOFF_PROPOSAL
            or route.before != route.after
        ):
            raise PersistenceError(
                "POLICY_HANDOFF_SELECTOR", "The original final stop action is required."
            )
        # Only the original open state can be the basis for a new handoff.
        head = (
            (
                await connection.execute(
                    select(incident_heads)
                    .where(incident_scope(incident_heads, history.basis.run_id, history.basis.incident_id))
                    .with_for_update()
                )
            )
            .mappings()
            .one_or_none()
        )
        if head is None or head["state_version"] != history.basis.state_version:
            raise PersistenceError(POLICY_HANDOFF_STALE, "original active head changed")
        state = await store.active(connection, history.basis)
        state = parse_incident_state(copy_source_values(state))
        expected_state = write_stable_json(state.model_dump(mode="json"))
        ids = tuple(route.source_receipt_ids)
        view = None
        contexts = []
        if ids:
            view = await store.sources.load_verified_view_on(
                connection, ids, history.basis, position="current"
            )
            for receipt_id in ids:
                receipt = await read_observation(connection, receipt_id)
                if receipt is None or receipt.basis != history.basis:
                    raise PersistenceError(
                        "POLICY_HANDOFF_SOURCE", "The original saved action record is missing."
                    )
                if isinstance(receipt.reference, DtContextArtifactRef):
                    contexts.append(
                        DtContextArtifactRef.model_validate(copy_source_values(receipt.reference))
                    )
        prefix = replay_adaptive(history.execution, history.events[:-1])
        expected_facts = write_model_json(route.facts)
        observation = self._observation(history, route, reference, state)
        expected_observation = policy_bytes(observation)

        def guard() -> None:
            self.check()
            detached = parse_incident_state(copy_source_values(state))
            facts = RoutingFacts.model_validate(copy_source_values(store.routing_rules.facts_from_state(detached)))
            if (
                write_stable_json(detached.model_dump(mode="json")) != expected_state
                or write_model_json(facts) != expected_facts
            ):
                raise PersistenceError(
                    "POLICY_HANDOFF_FACTS_CHANGED", "original current routing facts changed"
                )
            decision = choose_action(
                state,
                facts,
                store.profile.policy,
                agent_calls=prefix.provider_calls,
                steps=prefix.steps,
            )
            if (decision.action, decision.reason) != (ROUTE_HANDOFF, route.reason):
                raise PersistenceError(
                    "POLICY_HANDOFF_ROUTE", "installed policy no longer selects original stop"
                )
            if view is not None and contexts:
                if view.context_service is None:
                    raise PersistenceError(
                        "POLICY_HANDOFF_SOURCE", "The Digital Twin context reader is unavailable."
                    )
                for context in contexts:
                    view.context_service.check_saved_context(
                        DtContextArtifactRef.model_validate(copy_source_values(context))
                    )
            if (
                write_stable_json(state.model_dump(mode="json")) != expected_state
                or policy_bytes(observation) != expected_observation
                or policy_bytes(reference) != expected_selector
            ):
                raise PersistenceError(
                    "POLICY_HANDOFF_MUTATION", "callback changed original stop material"
                )
            self.check()

        guard()
        return CheckPolicyHandoff(state, observation, guard)

    def _observation(
        self,
        history: AdaptiveHistory,
        route: RouteAdmitted,
        reference: StopExecutionReference,
        state: IncidentState,
    ) -> PolicyHandoffObservation:
        profile = PolicyHandoffProfile.model_validate(copy_source_values(self.profile))
        return PolicyHandoffObservation(
            schema_id="system_policy_handoff",
            observation_id=route.decision_id,
            basis=StateOutputBasis(kind="state", state=bind_incident_state(state)),
            execution=reference,
            profile=profile,
            trigger=cast(StopReason, route.reason),
            producer_profile_json=write_model_json(history.execution.profile).decode(),
            routing_facts_json=write_model_json(route.facts).decode(),
            source_receipt_ids=tuple(route.source_receipt_ids),
            unresolved_conflict_ids=tuple(
                sorted(c.conflict_id for c in state.conflicts if c.status == CONFLICT_OPEN)
            ),
            mandatory_missing_information_ids=tuple(
                sorted(m.missing_information_id for m in state.mandatory_missing_information)
            ),
            provider_calls=history.provider_calls,
            handler_calls=history.handler_calls,
            candidate_status="not_assessed_by_this_command",
            semantic_assessment_status="not_performed",
            accepted_content=None,
            predecessor_status="saved_in_original_run",
        )

    async def verify_history_on(
        self,
        connection: AsyncConnection,
        reference: StopExecutionReference,
        state: IncidentState,
        observed: PolicyHandoffObservation,
    ) -> None:
        """Check the saved records with the original facts. Check current access separately."""
        self.check()
        selected = StopExecutionReference.model_validate(copy_source_values(reference))
        checked_observation = PolicyHandoffObservation.model_validate(copy_source_values(observed))
        active = parse_incident_state(copy_source_values(state))
        history = await self.adaptive._load(connection, selected.execution_id, lock=False)
        route = history.events[-1].observation if history.events else None
        if (
            selected.service_id != history.execution.service_id
            or selected.event_sequence != len(history.events) - 1
            or selected.event_hash != history.last_hash
            or not history.stopped
            or history.step_to_finish is not None
            or (history.verification_started and history.completion is None)
            or (history.verification_request is not None and history.verification_result is None)
            or not isinstance(route, RouteAdmitted)
            or route.action != ROUTE_HANDOFF
            or route.disposition != ROUTE_HANDOFF_PROPOSAL
            or route.before != route.after
            or history.basis != bind_incident_state(active)
        ):
            raise PersistenceError("POLICY_HANDOFF_HISTORY", "The stop event differs from the original saved event.")
        expected = self._observation(history, route, selected, active)
        if policy_bytes(expected) != policy_bytes(checked_observation):
            raise PersistenceError("POLICY_HANDOFF_HISTORY", "The stop details differ from the original saved details.")
        self.check()
