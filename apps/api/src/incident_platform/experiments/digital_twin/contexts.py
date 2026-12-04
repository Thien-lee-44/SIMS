"""Six context interfaces; all context-enabled methods receive the same raw facts."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

from .context_data import ContextBase, JsonObject, objects, text

METHODS = ("dt_off", "flat_json", "text_rag", "sql", "sparql", "typed_dt")


class OffContext(ContextBase):
    def initial_context(self) -> JsonObject:
        return {
            "source_refs": [],
            "visible_entity_ids": [],
            "data": {
                "availability": "No building context is supplied. Use the common report, automatic observations, SOP and permitted measurement tools."
            },
        }

    def tool_help(self) -> JsonObject:
        return {
            "available": False,
            "tool": "lookup",
            "meaning": "No building-context lookup in this method.",
        }

    def lookup(self, arguments: JsonObject, elapsed_seconds: int = 0) -> JsonObject:
        raise ValueError("Building-context lookup is unavailable in dt_off.")


class FlatJSONContext(ContextBase):
    def initial_context(self) -> JsonObject:
        # Compact rows avoid repeating field names or hiding facts in a truncated prompt.
        entity_columns = ["entity_id", "kind", "label", "attributes", "sources"]
        relation_columns = ["relation_id", "kind", "from_entity_id", "to_entity_id", "sources"]
        return {
            "metadata": self.metadata(),
            "source_refs": ["map:" + text(self.building["building_id"])],
            "visible_entity_ids": sorted(self.entities),
            "data": {
                "format": "Each row aligns with its corresponding columns array; all source facts are included.",
                "entity_columns": entity_columns,
                "entities": [
                    [entity[key] for key in entity_columns]
                    for entity in objects(self.building["entities"])
                ],
                "relation_columns": relation_columns,
                "relations": [
                    [relation[key] for key in relation_columns] for relation in self.relations
                ],
            },
        }

    def tool_help(self) -> JsonObject:
        return {
            "available": False,
            "tool": "lookup",
            "meaning": "All permitted building facts are already supplied as compact JSON rows. No further lookup is needed or available; cite the map source reference. Retain all possible locations and inspect source metadata.",
        }

    def lookup(self, arguments: JsonObject, elapsed_seconds: int = 0) -> JsonObject:
        raise ValueError(
            "Flat JSON is supplied in the initial context; there is no separate lookup."
        )


def create_context(
    method: str,
    building: JsonObject,
    case: JsonObject,
    cache_dir: Path,
    options: JsonObject | None = None,
) -> ContextBase:
    if method == "dt_off":
        return OffContext(building, case, options)
    if method == "flat_json":
        return FlatJSONContext(building, case, options)
    if method == "typed_dt":
        from .native_context import TypedContext

        return TypedContext(building, case, options)
    if method == "sql":
        from .query_context import SQLContext

        return SQLContext(building, case, options)
    if method == "sparql":
        from .query_context import SPARQLContext

        return SPARQLContext(building, case, options)
    if method == "text_rag":
        from .retrieval_context import RAGContext

        return RAGContext(building, case, cache_dir, options)
    raise ValueError(f"Unknown context method: {method}")


def prepare_contexts(root: Path, cache_dir: Path) -> JsonObject:
    """Prepare pinned encoder and public base-map indexes, never expected answers."""
    from .dense_model import get_encoder, model_manifest
    from .retrieval_context import RAGContext

    started = perf_counter()
    encoder = get_encoder(cache_dir, download=True)
    paths = sorted((Path(root) / "data" / "inputs" / "buildings").glob("*.json"))
    if not paths:
        raise ValueError(
            "No public building inputs found. Generate or validate the supplied dataset first."
        )
    total_documents = 0
    fingerprints = {}
    for path in paths:
        building = json.loads(path.read_text(encoding="utf-8"))
        case = {"as_of": building["data_as_of"]}
        context = RAGContext(building, case, cache_dir)
        total_documents += len(context.index.documents)
        fingerprints[text(building["building_id"])] = context.index_fingerprint
    return {
        "ok": True,
        "buildings": len(paths),
        "documents": total_documents,
        "model": model_manifest(),
        "encoder_cache": encoder.stats(),
        "index_fingerprints": fingerprints,
        "seconds": perf_counter() - started,
        "scope": "Public input maps only; no answer files or model API calls.",
    }
