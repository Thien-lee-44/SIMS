"""Represent the same permitted building facts for every context method."""

from __future__ import annotations

import copy
import hashlib
import json
from datetime import datetime, timedelta
from time import perf_counter, process_time
from typing import cast

type JsonObject = dict[str, object]


def objects(value: object) -> list[JsonObject]:
    if not isinstance(value, list) or any(not isinstance(x, dict) for x in value):
        raise ValueError("Expected a list of records.")
    return cast(list[JsonObject], value)


def text(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("Expected text.")  # noqa: TRY004 - Lookup callers treat invalid input as ValueError.
    return value


def json_text(value: object) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def public_building(building: JsonObject) -> JsonObject:
    """Leave the split, generation settings and labels out of a model's view."""
    return copy.deepcopy(
        {
            "building_id": building["building_id"],
            "label": building["label"],
            "data_as_of": building["data_as_of"],
            "scope_complete": building["scope_complete"],
            "entities": building["entities"],
            "relations": building["relations"],
        }
    )


def public_metadata(
    building: JsonObject,
    case: JsonObject,
    elapsed_seconds: int = 0,
    options: JsonObject | None = None,
) -> JsonObject:
    settings = options or {}
    # Keep the timestamp normalization used by the evaluated protocol.
    as_of = datetime.fromisoformat(text(case["as_of"]).replace("Z", "+00:00"))  # noqa: FURB162
    now = as_of + timedelta(seconds=elapsed_seconds)
    source = datetime.fromisoformat(text(building["data_as_of"]).replace("Z", "+00:00"))  # noqa: FURB162 - Same input normalization.
    return {
        "building_id": building["building_id"],
        "map_source_ref": "map:" + text(building["building_id"]),
        "data_as_of": building["data_as_of"],
        "as_of": now.isoformat().replace("+00:00", "Z"),
        "scope_complete": building["scope_complete"],
        "source_age_seconds": (now - source).total_seconds(),
        "max_age_seconds": settings.get("max_age_seconds", 3600),
        "relation_meanings": {
            "contains": "building or area contains an area or room",
            "located_in": "equipment or point is physically placed in a location",
            "depends_on": "downstream equipment depends on upstream equipment",
            "connected_to": "an undirected connection; it does not imply service or failure",
        },
    }


def source_status(metadata: JsonObject) -> str:
    age = float(cast(float, metadata["source_age_seconds"]))
    maximum = float(cast(float, metadata["max_age_seconds"]))
    if age < 0:
        return "unresolved"
    if age > maximum:
        return "stale"
    return "resolved" if metadata["scope_complete"] is True else "unresolved"


def raw_fact_catalog(building: JsonObject) -> dict[str, JsonObject]:
    """Provide public fact references without loading any expected answers."""
    catalog = {
        "entity:" + text(e["entity_id"]): copy.deepcopy(e) for e in objects(building["entities"])
    }
    catalog.update(
        {
            "relation:" + text(r["relation_id"]): copy.deepcopy(r)
            for r in objects(building["relations"])
        }
    )
    return catalog


class ContextBase:
    """A timed, read-only view of facts already allowed by the study input."""

    def __init__(
        self, building: JsonObject, case: JsonObject, options: JsonObject | None = None
    ) -> None:
        self.started = perf_counter()
        self.started_cpu = process_time()
        self.building = public_building(building)
        self.case = {"as_of": case["as_of"]}
        self.options = options or {}
        self.entities = {text(e["entity_id"]): e for e in objects(self.building["entities"])}
        self.relations = objects(self.building["relations"])
        self.query_seconds = 0.0
        self.query_count = 0
        self.setup_seconds = perf_counter() - self.started
        self.setup_cpu_seconds = process_time() - self.started_cpu
        self.index_measurement_scope = "local public-data projection during context construction"

    def metadata(self, elapsed_seconds: int = 0) -> JsonObject:
        return public_metadata(self.building, self.case, elapsed_seconds, self.options)

    def initial_context(self) -> JsonObject:
        return {
            "metadata": self.metadata(),
            "source_refs": ["map:" + text(self.building["building_id"])],
            "visible_entity_ids": [],
            "data": {"lookup": self.tool_help()},
        }

    def tool_help(self) -> JsonObject:
        raise NotImplementedError

    def lookup(self, arguments: JsonObject, elapsed_seconds: int = 0) -> JsonObject:
        raise NotImplementedError

    def result(
        self,
        data: object,
        ids: list[str],
        refs: list[str],
        elapsed_seconds: int,
        *,
        partial: bool = False,
        status: str | None = None,
    ) -> JsonObject:
        metadata = self.metadata(elapsed_seconds)
        quality = source_status(metadata)
        output_status = status or ("partial" if partial else "resolved")
        if quality != "resolved":
            output_status = quality
        return {
            "status": output_status,
            "metadata": metadata,
            "source_refs": sorted({"map:" + text(self.building["building_id"]), *refs}),
            "visible_entity_ids": sorted(set(ids)),
            "partial": partial,
            "data": data,
        }

    def limit(self, arguments: JsonObject, key: str = "limit", default: int = 256) -> int:
        value = arguments.get(key, default)
        maximum = int(
            cast(
                int,
                self.options.get(
                    "max_nodes" if key == "max_nodes" else "max_rows",
                    self.options.get("max_result_rows", 2048),
                ),
            )
        )
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= maximum:
            raise ValueError(f"{key} must be an integer from 1 to {maximum}.")
        return value

    def stats(self) -> JsonObject:
        return {
            "index_seconds": self.setup_seconds,
            "index_cpu_seconds": self.setup_cpu_seconds,
            "index_measurement_scope": self.index_measurement_scope,
            "query_seconds": self.query_seconds,
            "query_count": self.query_count,
            "incremental_update_seconds": None,
            "incremental_update_cpu_seconds": None,
        }

    def close(self) -> None:
        """Release per-case resources; adapters without such resources need no work."""


def document_rows(building: JsonObject) -> list[JsonObject]:
    """Make one complete entity document, with references to its incident edges."""
    entities = {text(e["entity_id"]): e for e in objects(building["entities"])}
    links: dict[str, list[JsonObject]] = {key: [] for key in entities}
    for relation in objects(building["relations"]):
        links[text(relation["from_entity_id"])].append(relation)
        links[text(relation["to_entity_id"])].append(relation)
    docs: list[JsonObject] = []
    for identity in sorted(entities):
        entity = entities[identity]
        edges = sorted(links[identity], key=lambda r: text(r["relation_id"]))
        lines = [f"Entity {identity}; kind {entity['kind']}; label {entity['label']}."]
        attributes = cast(JsonObject, entity["attributes"])
        lines += [
            f"Attribute {name}: {json_text(value)}." for name, value in sorted(attributes.items())
        ]
        lines += [f"Source {json_text(entity['sources'])}."]
        visible = {identity}
        refs = ["entity:" + identity]
        for edge in edges:
            source, target = text(edge["from_entity_id"]), text(edge["to_entity_id"])
            lines.append(
                f"Relation {edge['relation_id']}: {source} {edge['kind']} {target}; source {json_text(edge['sources'])}."
            )
            visible.update((source, target))
            refs.append("relation:" + text(edge["relation_id"]))
        content = "\n".join(lines)
        docs.append(
            {
                "document_id": "entity:" + identity,
                "text": content,
                "source_refs": refs,
                "visible_entity_ids": sorted(visible),
                "content_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
            }
        )
    return docs
