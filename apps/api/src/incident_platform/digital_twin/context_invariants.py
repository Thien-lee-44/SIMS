"""Internal context consistency only; retained-source/policy proof is separate."""

from datetime import datetime
from typing import TYPE_CHECKING

import rfc8785

from incident_platform.contracts.errors import ContractViolation
from incident_platform.digital_twin.model import (
    Entity,
    UnknownAttribute,
    _has_containment_cycle,
    _valid_relation_types,
)
from incident_platform.digital_twin.query import _adjacency, _traverse
from incident_platform.digital_twin.query_model import (
    AmbiguousLocationDiagnostic,
    AttributeDiagnostic,
    BoundDiagnostic,
    EntityDiagnostic,
)

if TYPE_CHECKING:
    from incident_platform.digital_twin.context_model import DtContext

_LOCATION_KINDS = frozenset({"building", "area", "room"})


def context_violations(context: "DtContext") -> list[ContractViolation]:
    violations: list[ContractViolation] = []
    for field, identities in (
        ("entities", tuple(e.entity_id for e in context.entities)),
        ("relations", tuple(r.relation_id for r in context.relations)),
    ):
        if len(set(identities)) != len(identities):
            violations.append(
                ContractViolation(
                    "DUPLICATE_COMPONENT_ID",
                    (field,),
                    "typed component IDs must be unique",
                )
            )
    entities = {entity.entity_id: entity for entity in context.entities}
    _graph_violations(context, entities, violations)
    codes: set[str] = {diagnostic.code for diagnostic in context.diagnostics}
    target = entities.get(context.query.target_entity_id)
    if len(entities) > context.query.max_nodes:
        violations.append(_mismatch(("entities",), "selected nodes exceed the declared bound"))
    if target is None:
        if "MISSING_TARGET" not in codes or context.entities or context.relations:
            violations.append(
                _mismatch(
                    ("entities",), "a missing target needs an empty selected graph and diagnostic"
                )
            )
    elif "MISSING_TARGET" in codes:
        violations.append(_mismatch(("diagnostics",), "present target cannot be labelled missing"))
    elif (
        context.query.kind == "parents"
        and target.kind not in _LOCATION_KINDS
        or context.query.kind == "dependencies"
        and target.kind in _LOCATION_KINDS
        or context.query.kind == "location"
        and target.kind not in _LOCATION_KINDS
        and context.query.max_depth == 0
    ):
        violations.append(
            _mismatch(("query",), "known target kind/depth is incompatible with query")
        )
    if (not context.scope_complete) != ("SCOPE_INCOMPLETE" in codes):
        violations.append(
            _mismatch(("scope_complete",), "scope completeness and diagnostic disagree")
        )
    if target is not None:
        graph = context.query.to_graph_query()
        reached, edges, _, _ = _traverse(
            graph, target, _adjacency(graph, target, context.relations)
        )
        if set(reached) != set(entities) or {r.relation_id for r in edges} != {
            r.relation_id for r in context.relations
        }:
            violations.append(
                _mismatch(("entities",), "selected graph exceeds requested traversal/hop scope")
            )
    _diagnostic_violations(context, entities, violations)
    _freshness_violations(context, codes, violations)
    _location_violations(context, entities, codes, violations)
    expected_status = (
        "stale"
        if "STALE_SOURCE" in codes
        else "ambiguous"
        if "AMBIGUOUS_LOCATION" in codes
        else "unresolved"
        if codes
        else "resolved"
    )
    if context.resolution_status != expected_status:
        violations.append(
            _mismatch(("resolution_status",), "status does not follow diagnostic precedence")
        )
    return violations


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
                ContractViolation("INVALID_DT_REFERENCE", loc, "selected endpoints must resolve")
            )
            continue
        if source == target or not _valid_relation_types(
            relation.kind, entities[source].kind, entities[target].kind
        ):
            violations.append(
                ContractViolation("INVALID_DT_RELATION", loc, "invalid selected relation endpoints")
            )
        if relation.kind not in context.query.relation_types:
            violations.append(_mismatch(loc, "selected relation is outside requested types"))
        if relation.kind == "connected_to" and rfc8785.dumps(source) > rfc8785.dumps(target):
            violations.append(
                ContractViolation(
                    "INVALID_DT_RELATION", loc, "connected endpoints must be authored in JCS order"
                )
            )
        assertion = (relation.kind, source, target)
        if assertion in assertions:
            violations.append(
                ContractViolation(
                    "DUPLICATE_RELATION_ASSERTION", loc, "duplicate selected assertion"
                )
            )
        assertions.add(assertion)
        if relation.kind == "contains":
            if target in parents:
                violations.append(
                    ContractViolation(
                        "MULTIPLE_CONTAINMENT_PARENTS",
                        loc,
                        "selected containment has multiple parents",
                    )
                )
            parents.add(target)
            containment.append((source, target))
    if _has_containment_cycle(entities, containment):
        violations.append(
            ContractViolation("CONTAINMENT_CYCLE", ("relations",), "selected containment is cyclic")
        )


def _diagnostic_violations(
    context: "DtContext",
    entities: dict[str, Entity],
    violations: list[ContractViolation],
) -> None:
    subjects: set[tuple[str, str, str]] = set()
    supplied_attributes: set[tuple[str, str, str]] = set()
    for index, diagnostic in enumerate(context.diagnostics):
        entity_id = (
            diagnostic.entity_id
            if isinstance(
                diagnostic, (EntityDiagnostic, AttributeDiagnostic, AmbiguousLocationDiagnostic)
            )
            else ""
        )
        attribute_id = (
            diagnostic.attribute_id if isinstance(diagnostic, AttributeDiagnostic) else ""
        )
        subject = (diagnostic.code, entity_id, attribute_id)
        if subject in subjects:
            violations.append(
                _mismatch(("diagnostics", index), "duplicate diagnostic code/subject")
            )
        subjects.add(subject)
        if isinstance(diagnostic, AttributeDiagnostic):
            supplied_attributes.add(subject)
        elif (
            isinstance(diagnostic, (EntityDiagnostic, AmbiguousLocationDiagnostic))
            and entity_id != context.query.target_entity_id
        ):
            violations.append(
                _mismatch(("diagnostics", index), "location/target diagnostic names another target")
            )
        if isinstance(diagnostic, BoundDiagnostic):
            expected = "max_nodes" if diagnostic.code == "PARTIAL_RESULT" else "max_depth"
            if diagnostic.code == "PARTIAL_RESULT" and len(entities) != context.query.max_nodes:
                violations.append(
                    _mismatch(
                        ("diagnostics", index),
                        "node-bound diagnostic requires a full selected node budget",
                    )
                )
            if (
                diagnostic.limit != expected
                or diagnostic.code == "DEPTH_INSUFFICIENT"
                and context.query.kind != "location"
            ):
                violations.append(
                    _mismatch(("diagnostics", index), "diagnostic code and bound do not agree")
                )
    expected_attributes: set[tuple[str, str, str]] = set()
    requested = set(context.query.selected_attribute_ids)
    for identity, entity in entities.items():
        if not set(entity.attributes).issubset(requested):
            violations.append(_mismatch(("entities",), "selected attributes exceed the request"))
        for attribute_id in requested:
            value = entity.attributes.get(attribute_id)
            if value is None:
                expected_attributes.add(("MISSING_ATTRIBUTE", identity, attribute_id))
            elif isinstance(value, UnknownAttribute):
                expected_attributes.add(("UNKNOWN_ATTRIBUTE", identity, attribute_id))
    if supplied_attributes != expected_attributes:
        violations.append(
            _mismatch(("diagnostics",), "attribute diagnostics do not match selected values")
        )


def _freshness_violations(
    context: "DtContext", codes: set[str], violations: list[ContractViolation]
) -> None:
    duration = datetime.fromisoformat(context.query.as_of) - datetime.fromisoformat(
        context.snapshot_data_as_of
    )
    age_us = (duration.days * 86400 + duration.seconds) * 1_000_000 + duration.microseconds
    integer, fraction = divmod(abs(age_us), 1000)
    expected_age = ("-" if age_us < 0 else "") + f"{integer}.{fraction:03d}"
    status = (
        "future"
        if age_us < 0
        else "stale"
        if age_us > context.query.freshness_policy.max_age_ms * 1000
        else "fresh"
    )
    if context.freshness.age_ms != expected_age or context.freshness.status != status:
        violations.append(_mismatch(("freshness",), "freshness does not match exact source age"))
    if (status == "stale") != ("STALE_SOURCE" in codes) or (status == "future") != (
        "SOURCE_FROM_FUTURE" in codes
    ):
        violations.append(
            _mismatch(("diagnostics",), "source-age diagnostics do not match freshness")
        )


def _location_violations(
    context: "DtContext",
    entities: dict[str, Entity],
    codes: set[str],
    violations: list[ContractViolation],
) -> None:
    location = context.location
    if context.query.kind != "location":
        if location.status != "not_requested" or codes.intersection(
            {"MISSING_LOCATION", "AMBIGUOUS_LOCATION", "DEPTH_INSUFFICIENT"}
        ):
            violations.append(
                _mismatch(("location",), "non-location queries cannot report location outcomes")
            )
        return
    if location.status == "not_requested":
        violations.append(_mismatch(("location",), "location query needs a location outcome"))
    if {"MISSING_LOCATION", "AMBIGUOUS_LOCATION"}.issubset(codes):
        violations.append(
            _mismatch(("diagnostics",), "missing and ambiguous location are contradictory")
        )
    incomplete = bool(
        codes.intersection(
            {"MISSING_TARGET", "PARTIAL_RESULT", "DEPTH_INSUFFICIENT", "SCOPE_INCOMPLETE"}
        )
    )
    if incomplete and (
        location.status != "unresolved"
        or codes.intersection({"MISSING_LOCATION", "AMBIGUOUS_LOCATION"})
    ):
        violations.append(
            _mismatch(("location",), "incomplete proof cannot resolve or claim ambiguity/absence")
        )
    if location.status == "resolved":
        selected = entities.get(location.entity_id)
        if (
            selected is None
            or selected.kind not in _LOCATION_KINDS
            or codes.intersection({"MISSING_LOCATION", "AMBIGUOUS_LOCATION"})
        ):
            violations.append(
                _mismatch(("location",), "resolved location needs a selected location entity")
            )
    if (location.status == "ambiguous") != ("AMBIGUOUS_LOCATION" in codes):
        violations.append(_mismatch(("location",), "ambiguity and its diagnostic disagree"))
    if not incomplete and location.status == "unresolved" and "MISSING_LOCATION" not in codes:
        violations.append(
            _mismatch(("location",), "complete unresolved location needs its missing diagnostic")
        )
    for diagnostic in context.diagnostics:
        if isinstance(diagnostic, AmbiguousLocationDiagnostic) and any(
            candidate not in entities or entities[candidate].kind not in _LOCATION_KINDS
            for candidate in diagnostic.candidate_entity_ids
        ):
            violations.append(
                _mismatch(
                    ("diagnostics",), "ambiguity candidates must be selected location entities"
                )
            )


def _mismatch(loc: tuple[str | int, ...], message: str) -> ContractViolation:
    return ContractViolation("DT_RESULT_MISMATCH", loc, message)
