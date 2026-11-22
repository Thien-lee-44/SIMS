"""Bounded phase progression; ownership is checked separately against installed stores."""

from dataclasses import dataclass

from incident_platform.persistence.dependency_refresh_records import (
    DependencyRefreshEvent,
    DependencyRefreshPlan,
    RefreshCompleted,
    RefreshInterrupted,
    RefreshObserved,
    RefreshReserved,
)
from incident_platform.persistence.errors import PersistenceError
from incident_platform.persistence.role_execution_records import digest, exact_bytes
from incident_platform.state.binding import StateHashRef


@dataclass(frozen=True)
class RefreshHistory:
    plan: DependencyRefreshPlan
    events: tuple[DependencyRefreshEvent, ...]
    reservations: tuple[RefreshReserved, ...]
    results: tuple[RefreshObserved, ...]
    pending: RefreshReserved | None
    interrupted: bool
    completed: bool
    last_hash: StateHashRef


def reject(message: str) -> None:
    raise PersistenceError("DEPENDENCY_REFRESH_PROGRESS", message)


def replay_refresh(plan: DependencyRefreshPlan,
                   events: tuple[DependencyRefreshEvent, ...]) -> RefreshHistory:
    plan = DependencyRefreshPlan.model_validate(plan.model_dump(mode="json"))
    previous = digest(exact_bytes(plan))
    reservations: list[RefreshReserved] = []
    results: list[RefreshObserved] = []
    pending = None
    interrupted = completed = False
    resources = (*[d.resource_id for d in plan.dependencies], plan.sop_resource_id)
    for index, event in enumerate(events):
        if (event.refresh_id != plan.refresh_id or event.sequence != index
                or event.previous_hash != previous or completed):
            reject("invalid refresh chain/order or event after completion")
        observed = event.observation
        if isinstance(observed, RefreshReserved):
            if (pending is not None or interrupted or len(reservations) >= len(resources)
                    or observed.ordinal != len(reservations)
                    or observed.resource_id != resources[len(reservations)]
                    or observed.receipt_id in {r.receipt_id for r in reservations}
                    or observed.receipt_id in {plan.original_sop_receipt_id,
                                              *[d.receipt_id for d in plan.dependencies]}):
                reject("unbounded, repeated or out-of-order production")
            selector = observed.query if observed.query is not None else observed.evaluation
            assert selector is not None
            if selector.state != plan.after or (observed.query is None) != (
                observed.ordinal == len(plan.dependencies)
            ):
                reject("production selector differs from captured new basis/phase")
            pending = observed
            reservations.append(observed)
        elif isinstance(observed, RefreshObserved):
            if pending is None or (observed.ordinal, observed.receipt_id) != (
                pending.ordinal, pending.receipt_id
            ):
                reject("production result has no matching reservation")
            pending = None
            results.append(observed)
        elif isinstance(observed, RefreshInterrupted):
            if (not reservations or observed.ordinal != reservations[-1].ordinal or interrupted):
                reject("interruption has no matching latest production phase")
            interrupted = True
        elif isinstance(observed, RefreshCompleted):
            if (pending is not None or len(results) != len(resources)
                    or observed.receipt_ids != tuple(r.receipt_id for r in results)):
                reject("incomplete closure cannot grant joint-current material")
            completed = True
        previous = digest(exact_bytes(event))
    return RefreshHistory(plan, events, tuple(reservations), tuple(results), pending,
                          interrupted, completed, previous)
