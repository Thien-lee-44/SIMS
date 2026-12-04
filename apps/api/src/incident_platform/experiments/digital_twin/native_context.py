"""Call the unmodified SIMS query core, with explicit benchmark scope helpers."""

from __future__ import annotations

from collections import deque
from time import perf_counter, process_time
from typing import cast

from incident_platform.digital_twin.map_io import parse_dt_map
from incident_platform.digital_twin.query import GraphQueryError, get_map_identity, select_graph
from incident_platform.digital_twin.query_model import GraphQuery, GraphScope

from .context_data import ContextBase, JsonObject, objects, text


def _citations(sources: object) -> list[JsonObject]:
    if not isinstance(sources, list) or not sources:
        raise ValueError("Every building fact must identify its source.")
    return [
        {"source_id": text(s), "source_revision": "benchmark", "record_ref": text(s)}
        for s in sources
    ]


def _native_map(building: JsonObject) -> JsonObject:
    entities = []
    for entity in objects(building["entities"]):
        attributes = cast(JsonObject, entity["attributes"])
        entities.append(
            {
                "entity_id": entity["entity_id"],
                "kind": entity["kind"],
                "label": entity["label"],
                "attributes": {
                    key: (
                        {"status": "known", "value": value}
                        if value is not None
                        else {
                            "status": "unknown",
                            "reason": "The source does not provide this value.",
                        }
                    )
                    for key, value in attributes.items()
                },
                "sources": _citations(entity["sources"]),
            }
        )
    return {
        "schema_id": "building_map",
        "map_id": building["building_id"],
        "map_revision": "benchmark",
        "data_as_of": building["data_as_of"],
        "sources": [
            {
                "source_id": building["building_id"],
                "source_revision": "benchmark",
                "record_ref": "supplied-building-data",
            }
        ],
        "entities": entities,
        "relations": [
            {**r, "sources": _citations(r["sources"])} for r in objects(building["relations"])
        ],
    }


class _StudyScope:
    def __init__(self, context: TypedContext) -> None:
        self.context = context

    def scope_for(self, query: GraphQuery) -> GraphScope:
        context = self.context
        allowed = context.options.get("allowed_entity_ids")
        identities = set(context.entities) if allowed is None else set(cast(list[str], allowed))
        if allowed is None:
            # The research inputs permit missing-ID lookups; this grants no hidden data.
            identities.add(query.target_entity_id)
        return GraphScope(
            allowed_query=query,
            permitted_entity_ids=tuple(sorted(identities)),
            permitted_relation_ids=tuple(text(r["relation_id"]) for r in context.relations),
            permitted_relation_types=("contains", "located_in", "depends_on", "connected_to"),
            permitted_attribute_ids=tuple(sorted(context.attribute_ids)),
            scope_complete=bool(context.building["scope_complete"]),
        )


class TypedContext(ContextBase):
    def __init__(
        self, building: JsonObject, case: JsonObject, options: JsonObject | None = None
    ) -> None:
        super().__init__(building, case, options)
        self.native_map = parse_dt_map(_native_map(self.building))
        self.identity = get_map_identity(self.native_map)
        self.attribute_ids = {
            key for e in self.entities.values() for key in cast(JsonObject, e["attributes"])
        }
        self.scope = _StudyScope(self)
        self.native_calls = 0
        self.setup_seconds = perf_counter() - self.started
        self.setup_cpu_seconds = process_time() - self.started_cpu
        self.index_measurement_scope = (
            "local native-map construction, validation and identity computation"
        )

    def tool_help(self) -> JsonObject:
        return {
            "tool": "lookup",
            "arguments": {
                "operation": "location|parents|dependencies|relations|affected_rooms|sensors_in_room|find_entities",
                "target_id": "an exact entity ID, except for find_entities",
                "max_depth": f"native traversal integer 0..{self.options.get('max_depth', 8)}, default {self.options.get('max_depth', 6)}",
                "max_nodes": "integer, default 256",
                "relation_types": "optional list for relations",
                "attributes": "optional list for the native query",
                "query": "find_entities: words appearing in an ID or label",
                "kind": "find_entities: optional entity kind",
                "limit": "find_entities: maximum matches, default 64",
                "offset": "find_entities: zero-based pagination, default 0",
            },
            "examples": [
                {"operation": "location", "target_id": "POINT_ID"},
                {
                    "operation": "affected_rooms",
                    "target_id": "UPSTREAM_EQUIPMENT_ID",
                    "max_depth": 6,
                    "max_nodes": 512,
                },
                {"operation": "sensors_in_room", "target_id": "ROOM_ID"},
                {"operation": "find_entities", "query": "Supply branch east"},
            ],
            "meaning": "affected_rooms follows reverse depends_on links and then locations. It returns structural monitoring scope, not proof that every room has failed. sensors_in_room returns directly located sensors. find_entities searches public ID/label text and validates matches through native scope checks. These three operations and raw-attribute enrichment are explicit benchmark helpers around the unmodified native query core.",
        }

    def _query(
        self,
        kind: str,
        target: str,
        depth: int,
        nodes: int,
        elapsed: int,
        relations: list[str] | None = None,
        attributes: list[str] | None = None,
    ) -> JsonObject:
        types = (
            relations
            or {
                "location": ["located_in", "contains"],
                "parents": ["contains"],
                "dependencies": ["depends_on"],
                "relations": ["contains", "located_in", "depends_on", "connected_to"],
            }[kind]
        )
        metadata = self.metadata(elapsed)
        query = GraphQuery.model_validate(
            {
                "query_id": f"query-{self.native_calls}",
                "map_ref": self.identity,
                "kind": kind,
                "target_entity_id": target,
                "relation_types": tuple(types),
                "selected_attribute_ids": tuple(attributes or []),
                "max_depth": depth,
                "max_nodes": nodes,
                "as_of": metadata["as_of"],
                "map_age_limit": {
                    "policy_id": "study-source-age",
                    "max_age_ms": int(cast(int, metadata["max_age_seconds"])) * 1000,
                },
            }
        )
        self.native_calls += 1
        selected = select_graph(self.native_map, query, scope_provider=self.scope)
        return selected.model_dump(mode="json")

    def _result_for_native(self, selected: JsonObject, elapsed: int) -> JsonObject:
        entities = objects(selected["entities"])
        relations = objects(selected["relations"])
        ids = [text(e["entity_id"]) for e in entities]
        refs = ["entity:" + identity for identity in ids] + [
            "relation:" + text(r["relation_id"]) for r in relations
        ]
        # Raw metadata for the returned entities is the same public data used by every adapter.
        selected["raw_attributes"] = {
            identity: self.entities[identity]["attributes"] for identity in ids
        }
        return self.result(
            selected,
            ids,
            refs,
            elapsed,
            partial=any(
                i["code"] in {"PARTIAL_RESULT", "DEPTH_INSUFFICIENT"}
                for i in objects(selected["issues"])
            ),
            status=text(selected["resolution_status"]),
        )

    def lookup(self, arguments: JsonObject, elapsed_seconds: int = 0) -> JsonObject:
        started = perf_counter()
        self.query_count += 1
        try:
            operation = text(arguments.get("operation", arguments.get("kind", "")))
            if operation == "find_entities":
                return self._find_entities(arguments, elapsed_seconds)
            target = text(arguments.get("target_id", arguments.get("target_entity_id", "")))
            if not target:
                raise ValueError("target_id is required.")
            nodes = self.limit(arguments, "max_nodes", 256)
            depth = arguments.get("max_depth", self.options.get("max_depth", 6))
            maximum_depth = int(cast(int, self.options.get("max_depth", 8)))
            if (
                isinstance(depth, bool)
                or not isinstance(depth, int)
                or not 0 <= depth <= maximum_depth
            ):
                raise ValueError(f"max_depth must be an integer from 0 to {maximum_depth}.")
            if operation == "affected_rooms":
                return self._affected_rooms(target, depth, nodes, elapsed_seconds)
            if operation == "sensors_in_room":
                selected = self._query(
                    "relations", target, 1, nodes, elapsed_seconds, ["located_in"]
                )
                result = self._result_for_native(selected, elapsed_seconds)
                result["data"] = {
                    "sensors": [
                        self.entities[text(e["entity_id"])]
                        for e in objects(selected["entities"])
                        if e["kind"] == "sensor"
                    ],
                    "native_result": selected,
                }
                return result
            if operation not in {"location", "parents", "dependencies", "relations"}:
                raise ValueError("Unknown typed lookup operation.")
            attributes = arguments.get("attributes", [])
            relations = arguments.get("relation_types")
            if not isinstance(attributes, list) or any(not isinstance(v, str) for v in attributes):
                raise ValueError("attributes must be a list of names.")
            if relations is not None and (
                not isinstance(relations, list) or any(not isinstance(v, str) for v in relations)
            ):
                raise ValueError("relation_types must be a list of names.")
            selected = self._query(
                operation,
                target,
                1 if operation == "relations" else depth,
                nodes,
                elapsed_seconds,
                cast(list[str] | None, relations),
                cast(list[str], attributes),
            )
            return self._result_for_native(selected, elapsed_seconds)
        except GraphQueryError as exc:
            return self.result(exc.to_dict(), [], [], elapsed_seconds, status="unresolved")
        finally:
            self.query_seconds += perf_counter() - started

    def _find_entities(self, arguments: JsonObject, elapsed: int) -> JsonObject:
        query = text(arguments.get("query", "")).strip().casefold()
        if not query or len(query) > 256:
            raise ValueError("query must contain 1..256 characters.")
        kind = arguments.get("kind")
        if kind is not None and kind not in {
            "building",
            "area",
            "room",
            "asset",
            "device",
            "sensor",
        }:
            raise ValueError("kind must be a valid entity kind.")
        offset = arguments.get("offset", 0)
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise ValueError("offset must be a nonnegative integer.")
        limit = self.limit(arguments, default=64)
        permitted = self.options.get("allowed_entity_ids")
        allowed = set(self.entities) if permitted is None else set(cast(list[str], permitted))
        words = query.split()
        candidates = [
            identity
            for identity, entity in sorted(self.entities.items())
            if identity in allowed
            and (kind is None or entity["kind"] == kind)
            and all(word in (identity + " " + text(entity["label"])).casefold() for word in words)
        ]
        matches = []
        issues: list[JsonObject] = []
        deadline = perf_counter() + float(
            cast(float, self.options.get("query_timeout_seconds", 10.0))
        )
        timed_out = False
        for identity in candidates[offset : offset + limit]:
            if perf_counter() >= deadline:
                timed_out = True
                break
            # A depth-zero native query proves permission and exposes only this entity.
            query_kind = (
                "parents"
                if self.entities[identity]["kind"] in {"building", "area", "room"}
                else "dependencies"
            )
            selected = self._query(query_kind, identity, 0, 1, elapsed)
            issues.extend(
                i
                for i in objects(selected["issues"])
                if i["code"] not in {"DEPTH_INSUFFICIENT", "PARTIAL_RESULT"}
            )
            if identity in {e["entity_id"] for e in objects(selected["entities"])}:
                matches.append(self.entities[identity])
        ids = [text(e["entity_id"]) for e in matches]
        return self.result(
            {
                "matches": matches,
                "total_matches": len(candidates),
                "offset": offset,
                "issues": issues,
                "time_limit_reached": timed_out,
                "meaning": "Text matches; matching names need not identify one location.",
            },
            ids,
            ["entity:" + identity for identity in ids],
            elapsed,
            partial=timed_out or offset + limit < len(candidates),
            status="unresolved" if issues else None,
        )

    def _affected_rooms(self, target: str, depth: int, nodes: int, elapsed: int) -> JsonObject:
        queue = deque([(target, 0)])
        seen: set[str] = set()
        ids: set[str] = set()
        refs: set[str] = set()
        rooms: set[str] = set()
        issues: list[JsonObject] = []
        partial = False
        timed_out = False
        deadline = perf_counter() + float(
            cast(float, self.options.get("query_timeout_seconds", 10.0))
        )
        proof: list[JsonObject] = []
        while queue:
            if perf_counter() >= deadline:
                partial = timed_out = True
                break
            identity, level = queue.popleft()
            if identity in seen:
                continue
            if len(seen) >= nodes:
                partial = True
                break
            seen.add(identity)
            selection = self._query(
                "relations", identity, 1, nodes, elapsed, ["depends_on", "located_in"]
            )
            issues.extend(objects(selection["issues"]))
            ids.update(text(e["entity_id"]) for e in objects(selection["entities"]))
            refs.update("entity:" + text(e["entity_id"]) for e in objects(selection["entities"]))
            for edge in objects(selection["relations"]):
                refs.add("relation:" + text(edge["relation_id"]))
                if edge["kind"] == "depends_on" and edge["to_entity_id"] == identity:
                    child = text(edge["from_entity_id"])
                    if level < depth:
                        queue.append((child, level + 1))
                    elif child not in seen:
                        partial = True
            # Native location resolution prevents choosing one of several incomparable rooms.
            entity = self.entities.get(identity)
            has_location_edge = any(
                r["kind"] == "located_in" and r["from_entity_id"] == identity
                for r in objects(selection["relations"])
            )
            if (
                entity is not None
                and entity["kind"] in {"asset", "device", "sensor"}
                and has_location_edge
            ):
                location = self._query(
                    "location",
                    identity,
                    int(cast(int, self.options.get("max_depth", 8))),
                    nodes,
                    elapsed,
                )
                location_issues = objects(location["issues"])
                # A duct without a room is expected; an authored ambiguous/partial location is not.
                issues.extend(i for i in location_issues if i["code"] != "MISSING_LOCATION")
                loc = cast(JsonObject, location["location"])
                for e in objects(location["entities"]):
                    ids.add(text(e["entity_id"]))
                    refs.add("entity:" + text(e["entity_id"]))
                for edge in objects(location["relations"]):
                    refs.add("relation:" + text(edge["relation_id"]))
                if loc["status"] == "resolved":
                    room = text(loc["entity_id"])
                    if self.entities[room]["kind"] == "room":
                        rooms.add(room)
                        proof.append(
                            {
                                "equipment_id": identity,
                                "room_id": room,
                                "location_source_refs": [
                                    "relation:" + text(r["relation_id"])
                                    for r in objects(location["relations"])
                                ],
                            }
                        )
        if any(i["code"] in {"PARTIAL_RESULT", "DEPTH_INSUFFICIENT"} for i in issues):
            partial = True
        status = (
            "partial"
            if partial
            else (
                "ambiguous"
                if any(i["code"] == "AMBIGUOUS_LOCATION" for i in issues)
                else "resolved"
            )
        )
        if issues and status == "resolved":
            status = "unresolved"
        return self.result(
            {
                "monitor_room_ids": sorted(rooms),
                "visited_equipment_ids": sorted(seen),
                "support": proof,
                "issues": issues,
                "time_limit_reached": timed_out,
                "meaning": "Structural rooms to consider for monitoring; individual faults require measurements.",
            },
            sorted(ids),
            sorted(refs),
            elapsed,
            partial=partial,
            status=status,
        )

    def stats(self) -> JsonObject:
        return {**super().stats(), "native_select_graph_calls": self.native_calls}
