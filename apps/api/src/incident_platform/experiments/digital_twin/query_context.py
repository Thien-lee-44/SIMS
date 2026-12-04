"""Read-only relational and RDF views of the same permitted building facts."""

from __future__ import annotations

import json
import math
import multiprocessing
import re
import sqlite3
from collections.abc import Iterable
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from time import perf_counter, process_time
from typing import TYPE_CHECKING, ClassVar, cast

from .context_data import ContextBase, JsonObject, json_text, objects, text

if TYPE_CHECKING:
    from pyparsing import ParseResults
    from rdflib import Graph, Variable
    from rdflib.term import Identifier


def _result_references(
    rows: list[list[object]], entity_ids: set[str], relation_ids: set[str]
) -> tuple[list[str], list[str]]:
    """Only credit identifiers actually returned to the model, including JSON columns."""
    ids: set[str] = set()
    refs: set[str] = set()

    def visit(value: object) -> None:
        if isinstance(value, str):
            # SQL JSON aggregation and SPARQL GROUP_CONCAT still expose their IDs to the model.
            if value.startswith(("[", "{")):
                try:
                    visit(json.loads(value))
                except (ValueError, RecursionError):
                    pass
            for token in re.findall(r"[\w]+(?:[-.:][\w]+)*", value):
                if token in entity_ids:
                    ids.add(token)
                    refs.add("entity:" + token)
                if token in relation_ids:
                    refs.add("relation:" + token)
            if value in entity_ids:
                ids.add(value)
                refs.add("entity:" + value)
            if value in relation_ids:
                refs.add("relation:" + value)
            if value.startswith("entity:") and value[7:] in entity_ids:
                refs.add(value)
            if value.startswith("relation:") and value[9:] in relation_ids:
                refs.add(value)
        elif isinstance(value, list):
            for item in value:
                visit(item)
        elif isinstance(value, dict):
            for item in value.values():
                visit(item)

    for row in rows:
        visit(row)
    return sorted(ids), sorted(refs)


class SQLContext(ContextBase):
    """SQLite with parameter binding, recursive CTEs, and a read-only authorizer."""

    TABLES: ClassVar[set[str]] = {"entities", "relations", "attributes", "map_metadata"}
    FUNCTIONS: ClassVar[set[str]] = {
        "abs",
        "avg",
        "coalesce",
        "concat",
        "concat_ws",
        "count",
        "glob",
        "group_concat",
        "ifnull",
        "iif",
        "instr",
        "json",
        "json_array",
        "json_extract",
        "json_group_array",
        "json_group_object",
        "json_object",
        "json_type",
        "json_valid",
        "length",
        "like",
        "lower",
        "ltrim",
        "max",
        "min",
        "nullif",
        "replace",
        "round",
        "rtrim",
        "sign",
        "substr",
        "substring",
        "sum",
        "total",
        "trim",
        "typeof",
        "unicode",
        "upper",
    }

    def __init__(
        self, building: JsonObject, case: JsonObject, options: JsonObject | None = None
    ) -> None:
        super().__init__(building, case, options)
        self.connection: sqlite3.Connection | None = sqlite3.connect(":memory:")
        self.connection.enable_load_extension(False)
        self.connection.executescript("""
            CREATE TABLE entities(entity_id TEXT PRIMARY KEY, kind TEXT, label TEXT, attributes_json TEXT, sources_json TEXT, source_ref TEXT);
            CREATE TABLE relations(relation_id TEXT PRIMARY KEY, kind TEXT, from_entity_id TEXT, to_entity_id TEXT, sources_json TEXT, source_ref TEXT);
            CREATE TABLE attributes(entity_id TEXT, name TEXT, value_text TEXT, value_json TEXT, source_ref TEXT);
            CREATE TABLE map_metadata(name TEXT PRIMARY KEY, value_json TEXT);
            CREATE INDEX relation_from ON relations(from_entity_id,kind);
            CREATE INDEX relation_to ON relations(to_entity_id,kind);
            CREATE INDEX attribute_entity ON attributes(entity_id,name);
        """)
        self.connection.executemany(
            "INSERT INTO entities VALUES (?,?,?,?,?,?)",
            [
                (
                    e["entity_id"],
                    e["kind"],
                    e["label"],
                    json_text(e["attributes"]),
                    json_text(e["sources"]),
                    "entity:" + identity,
                )
                for identity, e in self.entities.items()
            ],
        )
        self.connection.executemany(
            "INSERT INTO relations VALUES (?,?,?,?,?,?)",
            [
                (
                    r["relation_id"],
                    r["kind"],
                    r["from_entity_id"],
                    r["to_entity_id"],
                    json_text(r["sources"]),
                    "relation:" + text(r["relation_id"]),
                )
                for r in self.relations
            ],
        )
        self.connection.executemany(
            "INSERT INTO attributes VALUES (?,?,?,?,?)",
            [
                (
                    identity,
                    key,
                    str(value) if value is not None else None,
                    json_text(value),
                    "entity:" + identity,
                )
                for identity, e in self.entities.items()
                for key, value in cast(JsonObject, e["attributes"]).items()
            ],
        )
        self.connection.executemany(
            "INSERT INTO map_metadata VALUES (?,?)",
            [
                (key, json_text(self.building[key]))
                for key in ("building_id", "label", "data_as_of", "scope_complete")
            ],
        )
        self.connection.commit()
        self.connection.execute("PRAGMA query_only = ON")
        self.connection.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 1_000_000)
        self.connection.setlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH, 50_000)
        self.connection.setlimit(sqlite3.SQLITE_LIMIT_EXPR_DEPTH, 100)
        self.connection.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 256)
        self.connection.set_authorizer(self._authorize)
        self.setup_seconds = perf_counter() - self.started
        self.setup_cpu_seconds = process_time() - self.started_cpu
        self.index_measurement_scope = (
            "local SQLite construction and insertion of this case's public facts"
        )

    @classmethod
    def _authorize(
        cls,
        action: int,
        arg1: str | None,
        arg2: str | None,
        database: str | None,
        trigger: str | None,
    ) -> int:
        if action in {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE}:
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_READ and arg1 in cls.TABLES:
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").casefold() in cls.FUNCTIONS:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    def tool_help(self) -> JsonObject:
        return {
            "tool": "lookup",
            "arguments": {
                "query": "one read-only SQLite SELECT or WITH ... SELECT",
                "parameters": "optional named parameter object",
                "limit": "maximum returned rows, default 256",
            },
            "tables": {
                "entities": [
                    "entity_id",
                    "kind",
                    "label",
                    "attributes_json",
                    "sources_json",
                    "source_ref",
                ],
                "relations": [
                    "relation_id",
                    "kind",
                    "from_entity_id",
                    "to_entity_id",
                    "sources_json",
                    "source_ref",
                ],
                "attributes": ["entity_id", "name", "value_text", "value_json", "source_ref"],
                "map_metadata": ["name", "value_json"],
            },
            "examples": [
                {
                    "query": "SELECT entity_id,kind,label,attributes_json,source_ref FROM entities WHERE lower(label) LIKE :name",
                    "parameters": {"name": "%supply branch%"},
                },
                {
                    "query": "SELECT to_entity_id,source_ref FROM relations WHERE from_entity_id=:id AND kind='located_in'",
                    "parameters": {"id": "POINT_ID"},
                },
                {
                    "query": "WITH RECURSIVE downstream(id) AS (SELECT :id UNION SELECT r.from_entity_id FROM relations r JOIN downstream d ON r.to_entity_id=d.id WHERE r.kind='depends_on') SELECT DISTINCT l.to_entity_id AS room_id FROM downstream d JOIN relations l ON l.from_entity_id=d.id AND l.kind='located_in' JOIN entities e ON e.entity_id=l.to_entity_id WHERE e.kind='room'",
                    "parameters": {"id": "UPSTREAM_EQUIPMENT_ID"},
                },
            ],
            "meaning": "All raw facts are available. Relations retain source direction: downstream depends_on upstream. connected_to is stored once with canonical endpoints; query either endpoint. Empty results are not proof of absence if metadata marks the map incomplete. Use joins/recursive CTEs and inspect all ambiguous matches.",
        }

    def lookup(self, arguments: JsonObject, elapsed_seconds: int = 0) -> JsonObject:
        started = perf_counter()
        self.query_count += 1
        try:
            query = text(arguments.get("query", "")).strip()
            if not re.match(r"^(SELECT|WITH)\b", query, re.IGNORECASE):
                raise ValueError("Only read-only SELECT or WITH queries are supported.")
            if len(query) > 50_000:
                raise ValueError("SQL query exceeds 50,000 characters.")
            limit = self.limit(arguments)
            parameters = arguments.get("parameters", {})
            if not isinstance(parameters, dict) or any(
                isinstance(v, (list, dict)) for v in parameters.values()
            ):
                raise ValueError("parameters must map names to scalar values.")
            deadline = started + float(cast(float, self.options.get("query_timeout_seconds", 3.0)))
            connection = cast(sqlite3.Connection, self.connection)
            connection.set_progress_handler(lambda: int(perf_counter() > deadline), 1000)
            try:
                cursor = connection.execute(query, parameters)
                if cursor.description is None:
                    raise ValueError("A lookup must return columns.")
                rows = [list(row) for row in cursor.fetchmany(limit + 1)]
                partial = len(rows) > limit
                rows = rows[:limit]
                columns = [c[0] for c in cursor.description]
            except sqlite3.Error as exc:
                raise ValueError(f"Read-only SQL query failed: {exc}") from exc
            finally:
                connection.set_progress_handler(None, 0)
            ids, refs = _result_references(
                rows, set(self.entities), {text(r["relation_id"]) for r in self.relations}
            )
            return self.result(
                {"columns": columns, "rows": rows, "returned_rows": len(rows)},
                ids,
                refs,
                elapsed_seconds,
                partial=partial,
            )
        finally:
            self.query_seconds += perf_counter() - started

    def close(self) -> None:
        connection = getattr(self, "connection", None)
        if connection is not None:
            self.connection = None
            connection.close()

    def __del__(self) -> None:
        self.close()


RDF_PREFIXES = "PREFIX s: <urn:sims:>\nPREFIX e: <urn:sims:entity:>\nPREFIX a: <urn:sims:attribute:>\nPREFIX r: <urn:sims:relation:>\n"


def _rdf_graph(building: JsonObject) -> Graph:
    from rdflib import Graph, Literal, Namespace, URIRef

    graph = Graph()
    s, e, a, r = (
        Namespace("urn:sims:" + suffix) for suffix in ("", "entity:", "attribute:", "relation:")
    )
    for entity in objects(building["entities"]):
        identity = text(entity["entity_id"])
        subject = e[identity]
        for predicate, value in (
            (s.kind, entity["kind"]),
            (s.label, entity["label"]),
            (s.entity_id, identity),
            (s.source_ref, "entity:" + identity),
            (s.sources_json, json_text(entity["sources"])),
        ):
            graph.add((subject, predicate, Literal(value)))
        for key, value in cast(JsonObject, entity["attributes"]).items():
            # A null stays a JSON literal; ordinary scalar attributes retain their RDF datatype.
            graph.add(
                (
                    subject,
                    a[key],
                    Literal(value)
                    if value is not None
                    else Literal("null", datatype=URIRef("urn:sims:json")),
                )
            )
    for relation in objects(building["relations"]):
        source, target = e[text(relation["from_entity_id"])], e[text(relation["to_entity_id"])]
        kind = text(relation["kind"])
        graph.add((source, s[kind], target))
        if kind == "connected_to":
            graph.add((target, s[kind], source))
        subject = r[text(relation["relation_id"])]
        for predicate, value in (
            (s.relation_id, Literal(relation["relation_id"])),
            (s.kind, Literal(kind)),
            (s.from_entity, source),
            (s.to_entity, target),
            (s.source_ref, Literal("relation:" + text(relation["relation_id"]))),
            (s.sources_json, Literal(json_text(relation["sources"]))),
        ):
            graph.add((subject, predicate, value))
    meta = URIRef("urn:sims:map")
    for key in ("building_id", "label", "data_as_of", "scope_complete"):
        graph.add((meta, s[key], Literal(building[key])))
    return graph


def _safe_sparql(query: str) -> ParseResults:
    """Validate the syntax tree, so comments/case cannot hide remote graph clauses."""
    from pyparsing import ParseResults
    from rdflib.plugins.sparql.parser import parseQuery
    from rdflib.plugins.sparql.parserutils import CompValue

    if len(query) > 50_000:
        raise ValueError("SPARQL query exceeds 50,000 characters.")
    parsed = parseQuery(query)
    if len(parsed) < 2 or parsed[1].name != "SelectQuery":
        raise ValueError("Only read-only SPARQL SELECT is supported.")

    def visit(node: object) -> None:
        if isinstance(node, CompValue):
            if node.name in {"ServiceGraphPattern", "DatasetClause"}:
                raise ValueError(
                    "SPARQL SERVICE and FROM are disabled; only the supplied local graph is available."
                )
            for child in node.values():
                visit(child)
        elif isinstance(node, (list, tuple, ParseResults)):
            for child in node:
                visit(child)

    visit(parsed)
    return parsed


def _sparql_worker(connection: Connection, building: JsonObject) -> None:
    """Keep one indexed RDF graph while bounding each query in a killable process."""
    index_cpu = 0.0
    query_cpu = 0.0

    def measurements() -> JsonObject:
        # The process is created for this context; its CPU clock includes startup.
        return {
            "child_cpu_seconds": process_time(),
            "child_index_cpu_seconds": index_cpu,
            "child_query_cpu_seconds": query_cpu,
        }

    try:
        from rdflib import Literal, URIRef
        from rdflib.plugins.sparql.algebra import translateQuery

        graph = _rdf_graph(building)

        def value(node: object) -> object:
            if node is None:
                return None
            if isinstance(node, URIRef):
                name = str(node)
                if name.startswith("urn:sims:entity:"):
                    return name[len("urn:sims:entity:") :]
                if name.startswith("urn:sims:relation:"):
                    return name[len("urn:sims:relation:") :]
                return name
            if isinstance(node, Literal):
                native = node.toPython()
                if isinstance(native, float) and not math.isfinite(native):
                    return str(node)
                return native if isinstance(native, (str, int, float, bool)) else str(node)
            return str(node)

        index_cpu = process_time()
        connection.send({"ok": True, "ready": True, "triples": len(graph), **measurements()})
        while True:
            command = cast(JsonObject | None, connection.recv())
            if command is None:
                break
            query_started_cpu = process_time()
            try:
                parsed = _safe_sparql(cast(str, command["query"]))
                result = graph.query(translateQuery(parsed))
                rows: list[list[object]] = []
                partial = False
                for row in cast("Iterable[Iterable[Identifier | None]]", result):
                    if len(rows) == command["limit"]:
                        partial = True
                        break
                    rows.append([value(node) for node in row])
                response: JsonObject = {
                    "ok": True,
                    "columns": [str(v) for v in cast("list[Variable]", result.vars)],
                    "rows": rows,
                    "partial": partial,
                }
            except Exception as exc:  # noqa: BLE001 - Return RDFLib/parser failures across the process pipe.
                response = {"ok": False, "error": str(exc)[:2000]}
            query_cpu += process_time() - query_started_cpu
            connection.send({**response, **measurements()})
    except EOFError:
        pass
    except Exception as exc:  # noqa: BLE001 - Report child setup failures through the pipe before exit.
        if index_cpu == 0.0:
            index_cpu = process_time()
        try:
            connection.send({"ok": False, "error": str(exc)[:2000], **measurements()})
        except (BrokenPipeError, EOFError):
            pass
    finally:
        connection.close()


class SPARQLContext(ContextBase):
    def __init__(
        self, building: JsonObject, case: JsonObject, options: JsonObject | None = None
    ) -> None:
        super().__init__(building, case, options)
        self.process: BaseProcess | None = None
        self.connection: Connection | None = None
        self.triples = 0
        self.child_cpu_recorded_seconds = 0.0
        self.child_index_cpu_recorded_seconds = 0.0
        self.child_query_cpu_recorded_seconds = 0.0
        self.child_cpu_complete = True
        self._worker_cpu_values: dict[str, float] = {}
        self._start_worker()
        self.setup_seconds = perf_counter() - self.started
        self.index_parent_cpu_seconds = process_time() - self.started_cpu
        self.index_child_cpu_seconds = self.child_index_cpu_recorded_seconds
        self.setup_cpu_seconds = self.index_parent_cpu_seconds + self.index_child_cpu_seconds
        self.index_measurement_scope = (
            "initial local RDF construction: parent setup plus fresh worker startup/index CPU"
        )

    def _record_worker_cpu(self, response: JsonObject) -> None:
        mapping = {
            "child_cpu_seconds": "child_cpu_recorded_seconds",
            "child_index_cpu_seconds": "child_index_cpu_recorded_seconds",
            "child_query_cpu_seconds": "child_query_cpu_recorded_seconds",
        }
        for source, destination in mapping.items():
            current = response.get(source)
            if not isinstance(current, (int, float)) or not math.isfinite(current) or current < 0:
                self.child_cpu_complete = False
                continue
            previous = self._worker_cpu_values.get(source, 0.0)
            setattr(self, destination, getattr(self, destination) + max(0.0, current - previous))
            self._worker_cpu_values[source] = current

    def _start_worker(self) -> None:
        self._worker_cpu_values = {}
        context = multiprocessing.get_context("spawn")
        parent, child = context.Pipe(duplex=True)
        self.connection = parent
        self.process = context.Process(
            target=_sparql_worker, args=(child, self.building), daemon=True
        )
        self.process.start()
        child.close()
        timeout = max(10.0, float(cast(float, self.options.get("query_timeout_seconds", 10.0))))
        try:
            if not parent.poll(timeout):
                raise ValueError("SPARQL graph construction exceeded its setup time limit.")
            ready = cast(JsonObject, parent.recv())
            self._record_worker_cpu(ready)
            if ready.get("ok") is not True:
                raise ValueError("SPARQL graph construction failed: " + str(ready.get("error")))
            self.triples = cast(int, ready["triples"])
        except (EOFError, ValueError):
            self.child_cpu_complete = False
            self.close()
            raise

    def close(self) -> None:
        connection = getattr(self, "connection", None)
        process = getattr(self, "process", None)
        self.connection = self.process = None
        if connection is not None:
            connection.close()
        if process is not None:
            if process.is_alive():
                process.terminate()
            process.join(timeout=1)

    def __del__(self) -> None:
        self.close()

    def tool_help(self) -> JsonObject:
        return {
            "tool": "lookup",
            "arguments": {
                "query": "read-only SPARQL SELECT; the s:, e:, a:, r: prefixes below are supplied automatically",
                "limit": "maximum returned rows, default 256",
            },
            "prefixes": RDF_PREFIXES,
            "schema": {
                "entity": "e:ID s:entity_id 'ID'; s:kind 'sensor'; s:label 'label'; s:source_ref 'entity:ID'; s:sources_json '[...]'; a:measurement 'temperature'. Other raw attributes use a:<attribute name>.",
                "edge": "e:DOWNSTREAM s:depends_on e:UPSTREAM. e:POINT s:located_in e:ROOM. e:LOCATION s:contains e:ROOM. connected_to is exposed in both directions.",
                "relation_record": "r:ID s:relation_id 'ID'; s:kind 'kind'; s:from_entity e:FROM; s:to_entity e:TO; s:source_ref 'relation:ID'; s:sources_json '[...]'.",
                "metadata": "<urn:sims:map> s:data_as_of 'UTC'; s:scope_complete true; s:building_id 'ID'; s:label 'label'.",
            },
            "examples": [
                {
                    "query": "SELECT ?point ?room WHERE { VALUES ?point { e:POINT_ID } ?point s:located_in ?room }"
                },
                {
                    "query": "SELECT DISTINCT ?room WHERE { e:UPSTREAM_EQUIPMENT_ID (^s:depends_on)*/s:located_in ?room . ?room s:kind 'room' } ORDER BY ?room"
                },
                {
                    "query": "SELECT ?id ?label WHERE { ?id s:label ?label . FILTER(CONTAINS(LCASE(STR(?label)), 'supply branch')) }"
                },
            ],
            "meaning": "Use property paths or joins over all supplied raw facts. No remote SERVICE/FROM, updates or external graph reads. A relation is structural evidence; retain ambiguity and metadata uncertainty.",
        }

    def lookup(self, arguments: JsonObject, elapsed_seconds: int = 0) -> JsonObject:
        started = perf_counter()
        self.query_count += 1
        try:
            query = text(arguments.get("query", "")).strip()
            if not query:
                raise ValueError("query is required.")
            limit = self.limit(arguments)
            # The model may override the customary prefixes explicitly; avoid duplicate definitions.
            prefixes = "\n".join(
                line
                for line in RDF_PREFIXES.splitlines()
                if not re.search(r"\bPREFIX\s+" + re.escape(line.split()[1]), query, re.IGNORECASE)
            )
            query = prefixes + "\n" + query
            if self.process is None or not self.process.is_alive():
                self.close()
                self._start_worker()
            parent = cast(Connection, self.connection)
            parent.send({"query": query, "limit": limit})
            timeout = float(cast(float, self.options.get("query_timeout_seconds", 5.0)))
            try:
                if not parent.poll(timeout):
                    raise ValueError(
                        f"SPARQL query exceeded the {timeout:g} second process timeout."
                    )
                try:
                    result = cast(JsonObject, parent.recv())
                except EOFError as exc:
                    raise ValueError("SPARQL worker stopped before returning a result.") from exc
            except ValueError:
                self.child_cpu_complete = False
                self.close()
                raise
            self._record_worker_cpu(result)
            if result.get("ok") is not True:
                raise ValueError("Read-only SPARQL query failed: " + str(result.get("error")))
            rows = cast(list[list[object]], result["rows"])
            ids, refs = _result_references(
                rows, set(self.entities), {text(r["relation_id"]) for r in self.relations}
            )
            return self.result(
                {"columns": result["columns"], "rows": rows, "returned_rows": len(rows)},
                ids,
                refs,
                elapsed_seconds,
                partial=cast(bool, result["partial"]),
            )
        finally:
            self.query_seconds += perf_counter() - started

    def stats(self) -> JsonObject:
        return {
            **super().stats(),
            "rdf_triples": self.triples,
            "index_lifetime": "one public case-map per context",
            "index_parent_cpu_seconds": self.index_parent_cpu_seconds,
            "index_child_cpu_seconds": self.index_child_cpu_seconds,
            "child_cpu_seconds": self.child_cpu_recorded_seconds
            if self.child_cpu_complete
            else None,
            "child_cpu_recorded_seconds": self.child_cpu_recorded_seconds,
            "child_cpu_complete": self.child_cpu_complete,
            "child_index_cpu_seconds": self.child_index_cpu_recorded_seconds,
            "child_query_cpu_seconds": self.child_query_cpu_recorded_seconds
            if self.child_cpu_complete
            else None,
            "child_query_cpu_recorded_seconds": self.child_query_cpu_recorded_seconds,
            "child_cpu_measurement_scope": "sum of worker process_time snapshots through completed responses, including worker restarts; excludes parent CPU; incomplete when a worker is killed before its final snapshot",
        }
