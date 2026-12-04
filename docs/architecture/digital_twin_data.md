# Digital Twin Data and Queries

**Status:** Draft. The Digital Twin gives the system location and equipment context
when incident evidence is incomplete. It reads a saved graph of entities and
links, and returns only the part allowed by the query and access rules.
First procedure and Digital Twin data contracts sets the base contract.
The code below supports queries with limits and checked context records. The sample
data is synthetic. Real site data, production access policy, and performance
acceptance need separate review.

## 1. Authority and scope

Sources: committed SDP v1.1 §§4.5, 5.4, source register, Find building and equipment context, Write and check standard procedures, [saved data rules](saved_data_formats.md) and the [State/Delta boundary](state_changes.md). This contract supplies the graph and access rules beneath those sources; it adds no physical simulation, risk rule, control command or actuation.

The saved source uses the `building_map` kind. A query result uses
`dt_context`. `ContextService` loads the exact registered source and
checks access before it looks up the target. Only an accepted state change
links the result to incident state. Sections 2–7 define the saved and
in-process shapes. Sections 8 and later explain the implementation and
research checks.

All common Id, Text, UInt, PositiveInt, Time, Set/Seq, SourceList, ArtifactHash, StateBinding and MapReference/DtContextArtifactRef types are exactly [SOP §2](procedure_rules.md#2-shared-wire-types-and-identities). Every field is required unless a tagged union states otherwise; null and unknown extra fields are rejected. The caller supplies the clock, map reference, permissions and search and age limits.

## 2. Saved building data and graph

| Field | Type |
|---|---|
| schema_id | Exactly `building_map` |
| map_id, map_revision | Id; immutable controlled data identity pair |
| data_as_of | Time; source-certified dataset coverage instant, not retrieval/file-modification time |
| sources | SourceList |
| entities | Set<Entity>; entity IDs unique |
| relations | Set<Relation>; relation IDs unique |

Entity = {entity_id:Id, kind:EntityKind, label:Text, attributes:map<Id,Attribute>, sources:SourceList}. EntityKind is building, area, room, asset, device or sensor. Empty attributes is valid. Attribute is exactly {status:"known",value:Scalar} or {status:"unknown",reason:Text}; Scalar is boolean, Text or finite I-JSON-compatible number within the existing safe range. Known null is invalid. A missing attribute is distinct from an explicit unknown attribute. Attribute object keys are IDs, not dynamic executable selectors.

Relation = {relation_id:Id, kind:RelationKind, from_entity_id:Id, to_entity_id:Id, sources:SourceList}. All endpoints resolve in this map; self-loops are rejected for every kind.

| RelationKind | Direction and structural invariant |
|---|---|
| contains | building→area/room or area→area/room; each area/room has at most one incoming contains; global containment is acyclic |
| located_in | asset/device/sensor→building/area/room; multiple authored candidates allowed, no implicit selection |
| depends_on | asset/device/sensor→asset/device/sensor; directed; cycles allowed and visited once in retrieval |
| connected_to | distinct asset/device/sensor pair; undirected; from/to ordered by JCS bytes of their exact ID strings |

Reject duplicate (kind,from,to) assertions after the connected_to endpoint ordering rule, even when relation_id differs. Reject a reversed connected_to record rather than silently rewriting the saved source record. Different relation kinds between the same endpoints remain distinct. Buildings have no containment parent; area/room may be explicit disconnected roots. IDs of entities and relations occupy separate typed namespaces.

The graph describes source assertions. It does not infer control authority, impact severity, failure propagation, a grant, or safety of an action. depends_on cycles are not rewritten into a hierarchy. A relation's existence establishes no SOP necessity.

## 3. Request and trusted scope

`ContextQuery` is a read-only Python record. It has no separate saved format.

| Field | Type |
|---|---|
| query_id | Id |
| state | StateBinding |
| map_ref | MapReference with hash_fields building_map |
| kind | "location", "parents", "dependencies" or "relations" |
| target_entity_id | Id |
| relation_types | Nonempty Set<RelationKind> |
| selected_attribute_ids | Set<Id>; exactly these fields are requested on selected entities |
| max_depth | UInt; edge-hop distance from target |
| max_nodes | PositiveInt; the target counts toward the limit |
| as_of | Time; explicit semantic query instant |
| map_age_limit | {policy_id:Id,max_age_ms:UInt} |

State identity must resolve to the exact kept, revalidated state. The context refers to a checked incident state. Actual request values and source age limit are fixed effective inputs when used in a controlled batch.

The installed permission service supplies the allowed entities, relations and attributes. Its query must match the request, including the map reference and the state. The model can request a query. The application decides what it may read.

PermissionIdentity = {caller_id:Id, decision_id:Id, policy_id:Id, scope_id:Id, scope_hash:ArtifactHash}. scope_hash uses hash_fields map_access_scope over exactly {allowed_query,permitted_entity_ids,permitted_relation_ids,permitted_relation_types,permitted_attribute_ids,scope_complete}, all four arrays sets. The trusted policy provider checks and saves this record. It supplies the permission the application uses.

The trusted policy must attest whether this target, query kind and map is complete, independently of hidden graph contents. scope_complete attests only the exact allowed_query target, query kind, incident state and map; it is not a universal grant. The result keeps the identity and a scope_complete boolean computed by the provider. A forged/mismatched identity or unavailable policy verification is a rejection. An incomplete but valid authorized scope returns SCOPE_INCOMPLETE, never an assertion of full resolution.

Filter permission before traversal, attribute selection and issues. A target not allowed by the verified scope is an authorization rejection with no indication of its existence. Requested attributes outside the permitted attribute set or relation types outside permitted_relation_types are authorization rejections. Visible entities expose their ID, kind, label and sources; other attributes appear only when both requested and permitted. No hidden IDs/counts/paths or matching guesses are returned.

No policy or grant data is supplied by this document. Tests supply a trusted sample policy for synthetic data only. Production authorization must provide an approved policy source and integration; these fields do not implement it.

## 4. Query limits and results

| kind | Allowed relation_types and traversal |
|---|---|
| location | Exactly {located_in,contains}; follow located_in from target, then reverse contains from each candidate toward roots |
| parents | Exactly {contains}; follow reverse contains from target |
| dependencies | Exactly {depends_on}; follow outgoing depends_on |
| relations | Nonempty selected subset of all four kinds; return incident one-hop edges, connected_to treated as undirected |

parents requires building/area/room target; dependencies requires asset/device/sensor; relations accepts any kind. location accepts every kind: a building, area or room can be an initial location candidate; other kinds use authored located_in. Incompatible known target kind is INVALID_DT_QUERY, not a fabricated missing entity.

max_depth may be zero for parents/dependencies and for location on a location entity; location on other kinds and relations require max_depth≥1. relations requires max_depth exactly 1. Empty results are never replaced by a default node.

Traverse breadth-first. Inspect neighbors in ascending JCS ID-byte order, relation ID breaks equal-node ties; keep a visited set. Include the target if it exists/permitted, then each first visited node until max_nodes. Include permitted qualifying relations only when both endpoints were selected and the edge lies within the requested hop scope. Cycles never repeat nodes or manufacture extra depth.

For parents/dependencies, max_depth defines the requested scope, not unlimited transitive closure. A zero-depth result contains only the target. Relations traverses the stated one-hop scope. Hitting max_nodes before exhausting the in-depth eligible neighbors emits PARTIAL_RESULT; it cannot claim completeness even if all returned nodes look valid.

location must include every in-scope authored candidate and enough permitted containment ancestry to establish its unique most-specific location. If needed ancestry/candidates are cut by max_depth, emit DEPTH_INSUFFICIENT; max_nodes emits PARTIAL_RESULT. Incomplete proof cannot be called resolved or ambiguous merely from a truncated prefix. If the complete candidates lie on one containment chain, resolved_location_id is its unique most-specific candidate. Complete incomparable candidates produce AMBIGUOUS_LOCATION. Its issue lists only the most-specific proven candidates: remove an authored candidate only when returned, permitted, in-budget containment edges prove it is an ancestor of another candidate. Keep every authorized authored assertion in the selected graph. Incomplete ancestry/scope cannot prove incomparability or justify pruning. No candidate produces MISSING_LOCATION. A missing target produces MISSING_TARGET and no invented location.

A valid policy that cannot attest complete relevant scope adds SCOPE_INCOMPLETE independently; do not inspect outside that scope to discover or disclose hidden alternatives. Results limited by the query or by missing data keep visible data as consulted context but never support a known fact or permitted plan.

These finite app-controlled queries are not arbitrary graph/SQL/LLM queries. They do not infer an action's operational safety. A later action-validation consumer may request the declared relation scope and must apply separately approved semantics.

Python callers can use `build_permitted_graph` and then `search_graph` to run
one approved query. `select_graph` calls both for callers that need the whole
result in one step. `select_entities_by_kind` and `select_relations_by_kind`
read any checked result and keep its item order. For example, search every
permitted link in an equipment dependency path, then take just the sensors.
The filters leave the full result and its evidence available for checks.

## 5. Saved Digital Twin query result

| Field | Type |
|---|---|
| `schema_id` | `dt_context` for a context result based on incident state. |
| context_id | Id |
| query | Complete ContextQuery from §3, echoed without reinterpreting effective values |
| permission | PermissionIdentity from verified provider |
| scope_complete | boolean, whether the checked query scope is complete |
| retrieved_at | Time from explicitly injected service clock, never a hidden domain default |
| map_data_as_of | Time, exactly the source map's data_as_of |
| entities | Set<SelectedEntity> |
| relations | Set<Relation> from §2 |
| location | LocationResult |
| issues | Set<MapReadIssue> |
| source_age | SourceAge |
| resolution_status | "resolved", "unresolved", "ambiguous" or "stale" |

SelectedEntity has exactly Entity's shape, with attributes restricted to requested/permitted IDs. It keeps source label, kind, source list and attribute values exactly. The result never changes the source map. All selected entity IDs, relation endpoints, attribute names/values, source times and permission identities are verified against their saved records before trusted consumption.

LocationResult is exactly {status:"not_requested"} for non-location queries, {status:"resolved",entity_id:Id} for a proven unique location, or {status:"unresolved"|"ambiguous"}. A unique structural location may be kept while overall context is stale; only overall resolved context provides a usable known context fact.

SourceAge = {status:"within_age_limit"|"stale"|"future",age_ms:ExactMilliseconds}. ExactMilliseconds is a signed decimal string with one allowed spelling per value matching ^-?(0|[1-9][0-9]*)[.][0-9]{3}$, with only the exact negative-zero spelling -0.000 forbidden (negative fractions such as -0.001 are valid). It encodes exact microseconds as milliseconds without rounding. Compute age = query.as_of − map.data_as_of using exact integer microseconds. Use `within_age_limit` for 0≤age≤max_age_ms×1000 μs, `stale` for an older source and `future` for a negative age. No binary-float duration or truncation is allowed. A new lookup time does not change the source date. Data dated after the query time cannot be used.

MapReadIssue has common fields {code:Text,message:Text} plus exactly the fields specified below; no arbitrary detail map or extra fields:

| code | Additional fields / trigger |
|---|---|
| MISSING_TARGET | entity_id:Id; permitted requested target absent |
| MISSING_LOCATION | entity_id:Id; complete location search has no candidate |
| MISSING_ATTRIBUTE | entity_id:Id,attribute_id:Id; requested/permitted attribute absent |
| UNKNOWN_ATTRIBUTE | entity_id:Id,attribute_id:Id; selected attribute explicitly unknown |
| AMBIGUOUS_LOCATION | entity_id:Id,candidate_entity_ids:Set<Id> of ≥2 most-specific complete visible incomparable candidates |
| STALE_SOURCE | None; `source_age.status` is `stale` |
| SOURCE_FROM_FUTURE | None; `source_age.status` is `future` |
| PARTIAL_RESULT | limit:"max_nodes"; eligible in-depth nodes cut off by the limit |
| DEPTH_INSUFFICIENT | limit:"max_depth"; location proof cut by hop limit |
| SCOPE_INCOMPLETE | None; valid trusted policy cannot attest requested-scope completeness |

Issues are independent, all triggered cases kept, with no duplicate code/subject pair. Missing/unknown attribute issues apply to every returned entity and requested/permitted attribute. A missing target does not invent per-attribute issues on absent entities. Incomplete location proofs do not invent MISSING_LOCATION or AMBIGUOUS_LOCATION.

Primary status precedence is stale > ambiguous > unresolved > resolved. Stale means the source age exceeds the limit; ambiguous means complete AMBIGUOUS_LOCATION remains after stale priority. Unresolved includes missing target/location/attribute, unknown attribute, future source, partial/depth-limited result or incomplete scope. Otherwise resolved requires a kept target entity and a complete valid requested result. A known empty dependency set can be resolved with its target kept. Text messages never override status calculation.

Keep the map ID and revision, selected entity and relation IDs, and the lookup status in the incident state. Keep query time, source citations, all orthogonal issues and policy identities in the immutable context artifact and accepted delta audit. No timestamp or source field is inserted into the published State v1 hash. The state engine enforces the existing current-plan/resolution-basis temporal rules; the context service reads the map. The state engine applies accepted changes.

## 6. Check requests and report errors

Strict parsers use the shared rules for exact JSON formats and revalidate immutable objects at export. Parsing a result verifies structure; trusted use additionally recomputes source selection, permissions, source age, issues and result status against saved sources and the verified policy provider. A serialized scope_complete or permission hash never authorizes itself.

Domain rejection uses {schema_id:Text,violations:nonempty Seq<{code:Id,loc:Seq<Text or UInt>,message:Text}>}. Codes are INVALID_DT_REFERENCE, DUPLICATE_COMPONENT_ID, DUPLICATE_RELATION_ASSERTION, INVALID_DT_RELATION, CONTAINMENT_CYCLE, MULTIPLE_CONTAINMENT_PARENTS, INVALID_DT_QUERY, DT_PERMISSION_DENIED, UNTRUSTED_DT_PERMISSION, DT_IDENTITY_MISMATCH and DT_RESULT_MISMATCH. Existing envelope/shape/numeric/Unicode errors keep their established codes.

Malformed source/query, wrong version/hash, unsupported topology, incompatible query kind and untrusted permission are rejections. Missing permitted data, unknown attributes, stale/future source and searches cut short by limits or missing data are reported as context outcomes. No auto-repair, latest-version selection or first-ambiguous-match fallback is allowed.

## 7. Graph hashes and saved formats

Use schema validation → declared normalization → RFC8785 UTF-8 → SHA-256. The names of the field sets used for hashing are building_map and context_record, each covering the entire serialized artifact with no exclusions/self-digest. Context identity includes query, run/state binding, permission, retrieval time, source time, selected values, issues and messages; it is an artifact identity, not a claim that two retrieval attempts have the same experiment fingerprint.

Map entities and relations are sets; their source lists are sequences. Context entities, relations, issues, every candidate_entity_ids, query.relation_types and query.selected_attribute_ids are sets. The permission lists are sets. Scalar object/map keys use JCS ordering; nested StateHash/ArtifactHash objects do not change the rules for which fields the hash covers. No ordered array is sorted because of its key name alone.

Duplicate component IDs reject even with unequal payloads. Check the order of connected endpoints before writing RFC 8785 JSON. Keep the saved source and result used by each run. Review changes to the fields or hash rules before using the new records in a comparison.

## 8. Acceptance and downstream gates

Future tests should cover rejected endpoints, versions and sources; containment parent/cycle rules; dependency cycles; undirected edge order/duplicates; all query kinds and their limits; missing and incomparable locations; incomplete ancestry; selected attributes; source time versus retrieval time; exact age boundary/future data; independent stale+ambiguous/missing issues; forged/insufficient scopes; cross-run/state context reuse; StateDelta/replay parity; original State hashes/readers.

SDP §5.4 acceptance requires reviewed seed with ≥1 building/campus, ≥3 high-level areas, ≥20 rooms/zones and ≥30 asset/device/sensor entities, all approved queries with fixed expected answers correct, and measured scoped/exact query p95<500 ms on that seed in the acceptance environment. Synthetic fixtures, schemas or mock timings do not establish those results. NF6's broader <1 s target does not replace the tighter WP3 target.

The SOP evaluator may consume only a verified resolved context under its exact source/state identity. Tool transport, production policy sources, real seed content, persistence and action/authority semantics remain separate implementation/content gates. The B1 reply can record a null state revision. A separately tagged raw-evidence evaluation basis needs follow-on design before B1 #117/#120 integration, within the authority the project approver granted; no null StateBinding or hidden incident state as reasoning input is introduced here.

### Reading and checking saved building data

`incident_platform.digital_twin` checks the kind, the JSON fields and the graph. It checks the whole document before writing it or calculating its hash. The writer treats entities and relations as sets; each source list stays in order. The synthetic tests include hostile/unchecked models, typed namespace/reference checks, dependency cycles and iterative deep containment validation. Linux CI measures this package with the existing 90% coverage threshold and an explicit 90% actual-branch gate.

These functions read and check source data. The query and context services
below perform checks of access and source age. The source reader needs no shared
state, network, model, or control connection.

### Finding part of the graph within the query limits

`incident_platform.digital_twin.query.select_graph` implements pure graph selection, the four query modes, breadth-first search that checks permissions and visits links in a fixed order within its search limits, location completeness, selected-attribute issues and exact source-age/status computation. `GraphQuery`/`GraphScope`/`GraphSelection` are read-only Python values. `ContextQuery` and `dt_context` have separate saved formats. Every input is revalidated; the checked query and the recalculated map hash must match the application provider's specific approved scope. Declared set ordering is normalized, while source citations remains ordered. The existing Digital Twin CI coverage/actual-branch gate includes the synthetic query tests.

The application supplies `GraphScopeProvider` through composition; request data cannot select it or mark the result as trusted. An unavailable scope rejects, denied requests reveal no target existence, and incomplete scope cannot yield resolved context. Provider integration, independently verified permission identity and source, kept StateBinding, context artifacts/readers and SOP fact consumption remain follow-on gates. The pure core performs no clock/I/O/State mutation and reports no operational seed or p95 acceptance result. Its returned values must be recomputed through the future verified context service before trusted downstream use.

### Building and checking a result

`digital_twin.context` checks the `dt_context` fields and hashes the complete
RFC 8785 JSON document. It hashes the six access fields separately using
`map_access_scope`. The reader checks the graph, limits, attributes, source
age, issues and status together. The application checks the source and the
reader's permission separately.

`digital_twin.context_service.ContextService` receives application-selected saved-source/policy ports and explicit clock/ID factories. `retrieve` authorizes before target lookup, verifies the saved incident state and map IDs and computes a result within the limits with the existing graph core. The application keeps that artifact. `check_saved_context` accepts its exact reference, independently resolves the actual saved artifact and recorded historical permission, verifies State/source/scope identities and recomputes the result. The saved artifact binds historical `context_id`/`retrieved_at`; recomputation alone cannot authenticate them. Current read authorization remains the application's/ports' separate concern, and unavailable/denied dependencies have no grant fallback.

Common artifact hash/reference classes are in `contracts.artifact_references`; the earlier SOP import paths still return the same class objects and wire shapes. `StateBinding` stays in the State module. This component reads context. The application handles any state changes, storage and permissions. Synthetic service tests demonstrate the usable retrieval→application retention→independent verification path and adversarial rejections. Digital Twin and SOP CI scopes both explicitly keep neutral-reference coverage with the unchanged coverage/actual-branch thresholds.


### Linking a checked result to incident state

The application-selected ContextService independently verifies an exact reference to saved context before the pure apply_dt_context_delta consumer maps it to G_k. The context query StateBinding must equal the complete input State. The explicit existing StateDelta must contain exactly one set_digital_twin_context change, matching the map ID and revision, selected entity/relation sets and all four resolution statuses exactly; unrelated or altered changes reject. The unchanged State Engine remains authoritative for run/incident/version, references and accepted replay semantics. Stale, ambiguous and unresolved contexts may be recorded as consulted context without becoming resolved facts or uncertainty-resolution authority.

The returned immutable State/delta plus full context and exact DtContextArtifactRef keep the typed audit association for application retention. Query/retrieval/source times, policy identity, issues and source citations stay in that context artifact. No published State/Delta v1 fields or fields included in hashes change. This is a pure integration boundary, not a production policy adapter, committed receipt, atomic store, current read grant or physical action. PERSIST-01 must persist the accepted delta and its linked full context atomically; a Python result type or hash cannot establish which source was saved.


### Sample building, query checks, and timing

The [sample campus map](../../digital_twin/seed/campus_buildings.json) contains
written building data for research. It contains one building, three areas,
twenty rooms and zones, thirty assets, twenty-four sensors and two devices.
The case reports use these locations. The question set checks an unrelated
location, an ambiguous sensor location, a sensor without a location, and a
missing maintenance value.

[The thirteen sample questions](../../digital_twin/query_cases/campus_questions.json) cover four query kinds. They check missing or ambiguous targets, old data, unknown values, search limits and limited access. The question set names the map by its SHA-256. Each named case gives the full query, the allowed scope and the expected answer. `review_status: waiting_for_review` means the answers still need review. The saved timing reports refer to the earlier question file from commit `905ef5ea1094bbb173a1796c76bcdaf8bcf5063f`.

`incident_platform.evaluation.time_digital_twin_queries` times saved sample queries without a model call or an operational permission check. Its private scope adapter is installed by this composition and only represents the declared access limits for the sample data. It cannot authenticate a real permission or context. The tool checks all expected answers before timing starts and again outside each measured interval. The check binds the map and test inputs to their exact bytes; initial loading, scope construction, correctness assertions, JSON output and process startup are **excluded** from timing. Each measured `select_graph` invocation includes source/model revalidation, hashing the source with RFC 8785 JSON bytes, query/scope checks, graph traversal, checks of attributes, location and source age, and result construction. It does not measure ContextService persistence, network/tool transport, provider inference, complete incident latency or production throughput.

Use a clean checkout and explicitly name its implementation revision:

```sh
# From the repository root; select the installed Python environment.
set -e
git diff --quiet && git diff --cached --quiet
PYTHONPATH=apps/api/src python -m incident_platform.evaluation.time_digital_twin_queries \
  digital_twin/seed/campus_buildings.json digital_twin/query_cases/campus_questions.json \
  --implementation-revision "$(git rev-parse HEAD)" --warmup 10 --samples 100 \
  > /tmp/campus_query_times.json
```

The benchmark uses real [`time.perf_counter_ns`](https://docs.python.org/3/library/time.html#time.perf_counter_ns) elapsed-time differences, not modeled or mocked latencies. Default protocol: ten warmup executions per query, then one hundred measured executions per query, sequentially in fixture order, no concurrent queries within this process. Host isolation and background load are not controlled; a cloud measurement runs on a shared runner. Nearest-rank p95 is sorted sample index `ceil(0.95*n)-1` (integer arithmetic); there is no interpolation or pooled percentile that can hide a slow query. Each query must have p95 **strictly below 500 ms** for `below_limit=true`. Raw nanosecond samples, per-query p95/results and aggregate status are kept even when the threshold fails; the CLI returns 1 on a timing failure. CI tests correctness and timing mechanics without asserting a machine-dependent speed target.

`map_query_timings` saves the map identity and data time, the question set ID and SHA-256 of both original files, caller-supplied implementation revision, actual UTC measurement time, Python/Pydantic/RFC8785 versions, platform and logical CPU count, explicit unmeasured CPU quota, post-run 1/5/15-minute load averages where the platform exposes them (otherwise null), uncontrolled-host/background-load disclosure, clock implementation/resolution, query order, warmup/sample counts, quantile definition, threshold and all per-query samples. Its exact reader recomputes percentiles/counts/threshold consistency; it does not attest that an arbitrary submitted timing artifact was genuinely measured. The implementation revision must be checked against the actual checkout by the operator. Measurements apply only to that source, code, timing method and test machine; independent content review and independently reproduced acceptance remain separate gates.


Recorded query timing: [saved query measurement](https://github.com/Thien-lee-44/smart-incident-management-system/blob/d16e7418e6306ff210699061c7dbfb696669137c/digital_twin/benchmarks/campus_query_times.json) at implementation `0587e5b634af8cddb07cba5916c99526543a368c`, 2026-10-25 UTC. All thirteen query checks passed; 130 warmups and 1,300 measured queries yielded per-query p95 **7.574160–11.095364 ms**, each below 500 ms. Environment: Linux 6.18.55 x86_64/glibc 2.41, nine visible logical CPUs, post-run 1/5/15-minute load 1.3037/1.4487/1.2437. The shared host's external load/isolation was not controlled; repository heavy tests were paused for this short measurement. The measurement covers graph queries on this host. Source approval and model timing are separate checks.

Independent reproduction: [independent query measurement](https://github.com/Thien-lee-44/smart-incident-management-system/blob/d16e7418e6306ff210699061c7dbfb696669137c/digital_twin/benchmarks/campus_query_review_times.json), produced by the independent `assess_state_activation_gates` reviewer at implementation `8319218362cb6ded9132f3465572164ea96af492`, 2026-10-25 UTC. The same thirteen sample queries, 130 warmups and 1,300 samples yielded per-query p95 **8.044517–12.963158 ms**, all below 500 ms. Its source and fixture byte digests match the original run; the saved artifact SHA-256 is `29edf9952e4a88782a219c3846140e97647ba04f145bbb368c2af0a47fc287d8`. This is an independently executed measurement on the same shared-host class, not independent hardware, operational certification or a model-quality experiment; external load/isolation remained uncontrolled. Both original artifacts are kept byte-for-byte.
