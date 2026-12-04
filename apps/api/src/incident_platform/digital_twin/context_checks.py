"""Check that context fields agree before checking sources and policy."""

from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING

from incident_platform.common.json_bytes import write_stable_json
from incident_platform.common.validation import build_rule_pipeline
from incident_platform.contracts.errors import ContractViolation
from incident_platform.contracts.map_check_codes import (
    AMBIGUOUS_LOCATION,
    CONTAINMENT_CYCLE,
    DEPTH_INSUFFICIENT,
    DT_RESULT_MISMATCH,
    DUPLICATE_RELATION_ASSERTION,
    INVALID_DT_RELATION,
    MAP_PARTIAL_RESULT,
    MISSING_ATTRIBUTE,
    MISSING_LOCATION,
    MISSING_TARGET,
    MULTIPLE_CONTAINMENT_PARENTS,
    SCOPE_INCOMPLETE,
    SOURCE_FROM_FUTURE,
    STALE_SOURCE,
    UNKNOWN_ATTRIBUTE,
)
from incident_platform.contracts.reply_check_codes import (
    DUPLICATE_COMPONENT_ID,
    INVALID_DT_REFERENCE,
)
from incident_platform.digital_twin.graph_search import walk_graph
from incident_platform.digital_twin.map_model import (
    LOCATION_KINDS,
    RELATION_CONNECTED_TO,
    RELATION_CONTAINS,
    Entity,
    UnknownAttribute,
    _has_containment_cycle,
    _valid_relation_types,
)
from incident_platform.digital_twin.query_model import (
    MapAttributeIssue,
    MapReadLimit,
    MissingMapEntity,
    UnclearMapLocation,
)
from incident_platform.digital_twin.result_status import (
    LOCATION_AMBIGUOUS,
    LOCATION_NOT_REQUESTED,
    LOCATION_RESOLVED,
    LOCATION_UNRESOLVED,
    MAP_AMBIGUOUS,
    MAP_RESOLVED,
    MAP_STALE,
    MAP_UNRESOLVED,
)

if TYPE_CHECKING:
    from incident_platform.digital_twin.context_model import DtContext


@dataclass(frozen=True)
class _ContextDetails:
    entities: dict[str, Entity]
    codes: set[str]


def context_violations(context: "DtContext") -> tuple[ContractViolation, ...]:
    return _check_context(
        context,
        _ContextDetails(
            {entity.entity_id: entity for entity in context.entities},
            {issue.code for issue in context.issues},
        ),
    )


def _check_result_graph(context: "DtContext", details: _ContextDetails) -> list[ContractViolation]:
    violations: list[ContractViolation] = []
    for field, identities in (
        ("entities", tuple(e.entity_id for e in context.entities)),
        ("relations", tuple(r.relation_id for r in context.relations)),
    ):
        if len(set(identities)) != len(identities):
            violations.append(
                ContractViolation(
                    DUPLICATE_COMPONENT_ID,
                    (field,),
                    "typed component IDs must be unique",
                )
            )
    entities, codes = details.entities, details.codes
    _graph_violations(context, entities, violations)
    target = entities.get(context.query.target_entity_id)
    if len(entities) > context.query.max_nodes:
        violations.append(_mismatch(("entities",), "The selected nodes exceed the requested limit."))
    if target is None:
        if MISSING_TARGET not in codes or context.entities or context.relations:
            violations.append(
                _mismatch(
                    ("entities",), "a missing target needs an empty graph and a missing target issue"
                )
            )
    elif MISSING_TARGET in codes:
        violations.append(_mismatch(("issues",), "present target cannot be labelled missing"))
    elif (
        context.query.kind == "parents"
        and target.kind not in LOCATION_KINDS
        or context.query.kind == "dependencies"
        and target.kind in LOCATION_KINDS
        or context.query.kind == "location"
        and target.kind not in LOCATION_KINDS
        and context.query.max_depth == 0
    ):
        violations.append(
            _mismatch(("query",), "known target kind/depth is incompatible with query")
        )
    if (not context.scope_complete) != (SCOPE_INCOMPLETE in codes):
        violations.append(
            _mismatch(("scope_complete",), "scope completeness and issue disagree")
        )
    if target is not None:
        graph = context.query.to_graph_query()
        reached, edges, _, _ = walk_graph(graph, target, context.relations)
        if set(reached) != set(entities) or {r.relation_id for r in edges} != {
            r.relation_id for r in context.relations
        }:
            violations.append(
                _mismatch(("entities",), "selected graph exceeds requested traversal/hop scope")
            )
    _check_reported_issues(context, entities, violations)
    return violations


def _check_result_status(
    context: "DtContext", details: _ContextDetails
) -> tuple[ContractViolation, ...]:
    codes = details.codes
    expected_status = (
        MAP_STALE
        if STALE_SOURCE in codes
        else MAP_AMBIGUOUS
        if AMBIGUOUS_LOCATION in codes
        else MAP_UNRESOLVED
        if codes
        else MAP_RESOLVED
    )
    if context.resolution_status != expected_status:
        return (
            _mismatch(
                ("resolution_status",), "status does not match the issues in order of priority"
            ),
        )
    return ()


def _graph_violations(
    context: "DtContext",
    entities: dict[str, Entity],
    violations: list[ContractViolation],
) -> None:
    assertions: set[tuple[str, str, str]] = set()
    containment: list[tuple[str, str]] = []
    parents: set[str] = set()
    for index, relation in enumerate(context.relations):
        loc = ("relations", index)
        source, target = relation.from_entity_id, relation.to_entity_id
        if source not in entities or target not in entities:
            violations.append(
                ContractViolation(INVALID_DT_REFERENCE, loc, "selected endpoints must resolve")
            )
            continue
        if source == target or not _valid_relation_types(
            relation.kind, entities[source].kind, entities[target].kind
        ):
            violations.append(
                ContractViolation(INVALID_DT_RELATION, loc, "invalid selected relation endpoints")
            )
        if relation.kind not in context.query.relation_types:
            violations.append(_mismatch(loc, "selected relation is outside requested types"))
        if relation.kind == RELATION_CONNECTED_TO and write_stable_json(source) > write_stable_json(target):
            violations.append(
                ContractViolation(
                    INVALID_DT_RELATION, loc, "connected endpoints must be authored in JCS order"
                )
            )
        assertion = (relation.kind, source, target)
        if assertion in assertions:
            violations.append(
                ContractViolation(
                    DUPLICATE_RELATION_ASSERTION, loc, "duplicate selected assertion"
                )
            )
        assertions.add(assertion)
        if relation.kind == RELATION_CONTAINS:
            if target in parents:
                violations.append(
                    ContractViolation(
                        MULTIPLE_CONTAINMENT_PARENTS,
                        loc,
                        "selected containment has multiple parents",
                    )
                )
            parents.add(target)
            containment.append((source, target))
    if _has_containment_cycle(entities, containment):
        violations.append(
            ContractViolation(CONTAINMENT_CYCLE, ("relations",), "selected containment is cyclic")
        )


def _check_reported_issues(
    context: "DtContext",
    entities: dict[str, Entity],
    violations: list[ContractViolation],
) -> None:
    subjects: set[tuple[str, str, str]] = set()
    supplied_attributes: set[tuple[str, str, str]] = set()
    for index, issue in enumerate(context.issues):
        entity_id = (
            issue.entity_id
            if isinstance(
                issue, (MissingMapEntity, MapAttributeIssue, UnclearMapLocation)
            )
            else ""
        )
        attribute_id = (
            issue.attribute_id if isinstance(issue, MapAttributeIssue) else ""
        )
        subject = (issue.code, entity_id, attribute_id)
        if subject in subjects:
            violations.append(
                _mismatch(("issues", index), "The same issue appears twice for one subject.")
            )
        subjects.add(subject)
        if isinstance(issue, MapAttributeIssue):
            supplied_attributes.add(subject)
        elif (
            isinstance(issue, (MissingMapEntity, UnclearMapLocation))
            and entity_id != context.query.target_entity_id
        ):
            violations.append(
                _mismatch(("issues", index), "The reported location issue names another target.")
            )
        if isinstance(issue, MapReadLimit):
            expected = "max_nodes" if issue.code == MAP_PARTIAL_RESULT else "max_depth"
            if issue.code == MAP_PARTIAL_RESULT and len(entities) != context.query.max_nodes:
                violations.append(
                    _mismatch(
                        ("issues", index),
                        "A partial map result must use the full node limit.",
                    )
                )
            if (
                issue.limit != expected
                or issue.code == DEPTH_INSUFFICIENT
                and context.query.kind != "location"
            ):
                violations.append(
                    _mismatch(("issues", index), "issue code does not match the search limit")
                )
    expected_attributes: set[tuple[str, str, str]] = set()
    requested = set(context.query.selected_attribute_ids)
    for identity, entity in entities.items():
        if not set(entity.attributes).issubset(requested):
            violations.append(_mismatch(("entities",), "selected attributes exceed the request"))
        for attribute_id in requested:
            value = entity.attributes.get(attribute_id)
            if value is None:
                expected_attributes.add((MISSING_ATTRIBUTE, identity, attribute_id))
            elif isinstance(value, UnknownAttribute):
                expected_attributes.add((UNKNOWN_ATTRIBUTE, identity, attribute_id))
    if supplied_attributes != expected_attributes:
        violations.append(
            _mismatch(("issues",), "attribute issues do not match selected values")
        )


def _check_source_age(
    context: "DtContext", details: _ContextDetails
) -> list[ContractViolation]:
    codes = details.codes
    violations: list[ContractViolation] = []
    duration = datetime.fromisoformat(context.query.as_of) - datetime.fromisoformat(
        context.map_data_as_of
    )
    age_us = (duration.days * 86400 + duration.seconds) * 1_000_000 + duration.microseconds
    integer, fraction = divmod(abs(age_us), 1000)
    expected_age = ("-" if age_us < 0 else "") + f"{integer}.{fraction:03d}"
    status = (
        "future"
        if age_us < 0
        else "stale"
        if age_us > context.query.map_age_limit.max_age_ms * 1000
        else "within_age_limit"
    )
    if context.source_age.age_ms != expected_age or context.source_age.status != status:
        violations.append(_mismatch(("source_age",), "the stated age does not match the source timestamps"))
    if (status == "stale") != (STALE_SOURCE in codes) or (status == "future") != (
        SOURCE_FROM_FUTURE in codes
    ):
        violations.append(
            _mismatch(("issues",), "the issues do not match the source age")
        )

    return violations


def _check_location(
    context: "DtContext", details: _ContextDetails
) -> list[ContractViolation]:
    entities, codes = details.entities, details.codes
    violations: list[ContractViolation] = []
    location = context.location
    if context.query.kind != "location":
        if location.status != LOCATION_NOT_REQUESTED or codes.intersection(
            {MISSING_LOCATION, AMBIGUOUS_LOCATION, DEPTH_INSUFFICIENT}
        ):
            violations.append(
                _mismatch(("location",), "non-location queries cannot report location outcomes")
            )
        return violations
    if location.status == LOCATION_NOT_REQUESTED:
        violations.append(_mismatch(("location",), "location query needs a location outcome"))
    if {MISSING_LOCATION, AMBIGUOUS_LOCATION}.issubset(codes):
        violations.append(
            _mismatch(("issues",), "missing and ambiguous location are contradictory")
        )
    incomplete = bool(
        codes.intersection(
            {MISSING_TARGET, MAP_PARTIAL_RESULT, DEPTH_INSUFFICIENT, SCOPE_INCOMPLETE}
        )
    )
    if incomplete and (
        location.status != LOCATION_UNRESOLVED
        or codes.intersection({MISSING_LOCATION, AMBIGUOUS_LOCATION})
    ):
        violations.append(
            _mismatch(("location",), "incomplete proof cannot resolve or claim ambiguity/absence")
        )
    if location.status == LOCATION_RESOLVED:
        selected = entities.get(location.entity_id)
        if (
            selected is None
            or selected.kind not in LOCATION_KINDS
            or codes.intersection({MISSING_LOCATION, AMBIGUOUS_LOCATION})
        ):
            violations.append(
                _mismatch(("location",), "resolved location needs a selected location entity")
            )
    if (location.status == LOCATION_AMBIGUOUS) != (AMBIGUOUS_LOCATION in codes):
        violations.append(_mismatch(("location",), "ambiguity and its issue disagree"))
    if not incomplete and location.status == LOCATION_UNRESOLVED and MISSING_LOCATION not in codes:
        violations.append(
            _mismatch(("location",), "a complete search with no location needs a missing location issue")
        )
    for issue in context.issues:
        if isinstance(issue, UnclearMapLocation) and any(
            candidate not in entities or entities[candidate].kind not in LOCATION_KINDS
            for candidate in issue.candidate_entity_ids
        ):
            violations.append(
                _mismatch(
                    ("issues",), "ambiguity candidates must be selected location entities"
                )
            )

    return violations


def _mismatch(loc: tuple[str | int, ...], message: str) -> ContractViolation:
    return ContractViolation(DT_RESULT_MISMATCH, loc, message)


_check_context = build_rule_pipeline(
    _check_result_graph,
    _check_source_age,
    _check_location,
    _check_result_status,
    stop_on_error=False,
)
