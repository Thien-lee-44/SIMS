# Incident State Contract

**Status:** Draft. Evidence, conflicts, and open questions can change during an
incident. `IncidentState` gives all parts of the system one record of what is known
at a given step. This document sets the `incident_state` format,
the checks for reading it, and the rules for its hash. See the
[StateDelta contract](state_changes.md) for how state changes.

## 1. Scope and authority

`incident_platform.state` provides the strict, immutable Python representation and reader for a single authoritative IncidentState. Its shape follows the research model `I_k = (H_k, E_k, C_k, M_k, S_k^SOP, G_k, O_k, ρ_k, ν_k)` and SDP v1.1 §4.3–§4.4/WP2.

Authority: the committed research report §3.2, SDP v1.1 §4.3–§4.4 and §5.3, the decision on one state record per incident, the schema/versioning conventions, and the EvidenceRecord contract §5.1. This contract contributes to F2/F3. The [StateDelta contract](state_changes.md) defines the transition engine and domain replay integration. This component contract does not define a durable state store, SOP evaluator, Digital Twin service, or B4 router.

An open incident state carries `schema_id: "incident_state"`. The reader checks its fields directly. Each accepted change adds one to the incident’s `state_version`. A state is scoped to exactly one `run_id`; all Evidence references must carry that same run identity. This prevents cross-run experiment leakage while keeping the current `(run_id, evidence_id)` Evidence identity.

## 2. Incident state fields

| Research component | Field | Rule |
|---|---|---|
| `H_k` | `hypotheses` | Each hypothesis has a stable ID, statement, explicit `unknown`/`supported`/`contradicted` assessment, and run-scoped evidence references. |
| `E_k` | `evidence_refs` | Each reference is exactly `{run_id, evidence_id}`. Evidence IDs are not assumed globally unique. |
| `C_k` | `conflicts` | A conflict has at least two incompatible propositions, evidence references, `unresolved`/`resolved`, and a resolution basis when resolved. |
| `M_k` | `mandatory_missing_information` | Each entry keeps the unanswered question, why it is required, and candidate source/tool IDs. |
| `S_k^SOP` | `sop_applicability` | SOP step result tied to the saved procedure: `applicable`, `not_applicable`, or `unknown`, with its reason. |
| `G_k` | `digital_twin_context_refs` | Saved Digital Twin map and revision plus selected entity/relation IDs and `resolved`/`unresolved`/`ambiguous`/`stale` status. |
| `O_k` | `current_plan`, `recommendation_verification` | Ordered proposed plan steps plus the optional latest recommendation and independent `supported`/`unsupported`/`uncertain` verification status. Plan steps cite evidence for the case and exact SOP and Digital Twin references; they do not authorize execution. |
| `ρ_k` | `risk_severity` | The reader accepts the explicit value `unknown`; risk levels and thresholds await an approved business-rule contract. |
| `ν_k` | `routing_metadata` | A rules version and nonnegative retrieval/replan counters. It sets no routing limits or B4 policy. |

Absent fields, JSON `null`, and explicit values such as `unknown` remain distinct. `recommendation_verification: null` means that no recommendation has been recorded; it does not mean an unknown verification result.

## 3. Invariants and boundaries

- Models are read-only and reject unknown fields. Export revalidates any Pydantic object so unsafe copy/construct APIs are not a validation route.
- IDs use the existing shared stable-ID contract. Component IDs are unique in a state. All required prose is non-blank and contains only Unicode scalar values; values are kept without trimming or normalization.
- A conflict ID identifies an explicit record within its incident state. The state stores explicit conflicts. A conflict ID alone does not tell whether two reports describe the same conflict.
- A resolved conflict requires a typed, auditable basis: a full run-scoped Evidence reference, a step in the exact SOP, an entity in the saved Digital Twin, or an operator decision ID. An unresolved conflict cannot carry a resolution basis.
- An Evidence basis with kind `evidence` must be new to the conflict rather than one of the conflicting records. A `duplicate_or_invalid_record` basis must identify one of those conflicting records.
- A supported or contradicted hypothesis requires Evidence; a supported recommendation requires Evidence; resolved Digital Twin context and every plan Digital Twin reference require at least one entity or relation. A mandatory missing-information item may have no known candidate source yet.
- Missing-information `question` and `required_by` are required non-blank prose, kept exactly. `required_by` records why the answer is needed; This text explains the need. Use the actual source and requirement IDs for lookup. Review any change to the source or requirement fields separately. Record which procedure facts are still needed approves SOP-first identity, explicit targets and links in the saved evaluation. The existing state and reply fields keep their meaning.
- Every Evidence reference used by a hypothesis, conflict, resolution basis, current plan, or recommendation must be present in the state's `evidence_refs`. Exact SOP and Digital Twin references in a resolution basis or plan must resolve to the corresponding state context. Validation collects all dangling references with their real document paths.
- Every current plan cites only SOP steps currently evaluated `applicable` and Digital Twin context currently marked `resolved`. Resolution bases have different temporal semantics: whether a SOP basis was applicable or a Digital Twin basis was resolved is checked when the resolution transition is accepted, not re-evaluated as a state invariant. A later SOP and Digital Twin re-evaluation therefore does not invalidate a valid saved state that records an earlier checked decision.
- State documents use the shared strict JSON decoder, including duplicate-key rejection. Export is JSON-ready only; it is not RFC 8785 JSON bytes or a state hash.
- This model has no mutating API. STATE-02 provides `StateDelta` and the state update rules in the [StateDelta contract](state_changes.md); WP9 covers durable storage and recovery integration.

### Collection semantics

The following arrays are semantic sets: every `evidence_refs`, `sop_refs`, `digital_twin_refs`, `entity_ids`, `relation_ids`, `candidate_source_or_tool_ids`, `propositions`, top-level `hypotheses`, `conflicts`, `mandatory_missing_information`, `sop_applicability`, and `digital_twin_context_refs`. Duplicate identities or members are invalid. `current_plan` is an ordered sequence; changing step order changes its meaning. Python model equality keeps tuple order and is not semantic equality for set fields; STATE-01D defines semantic equality through RFC 8785 JSON bytes and the state hash.

## 4. Creating state and reading a view

`create_initial_incident_state` creates only a constrained version-zero root: routing counters are zero, hypotheses and SOP applicability remain `unknown`, conflicts remain unresolved, and no plan or recommendation is present. The reader and exporter check these same rules whenever they read or write a version-zero document. Later saved states follow the usual state rules. The constructor requires every component explicitly and supplies no clock, evidence, risk, recommendation, or routing default. `view_incident_state` checks the state and returns a read-only view for use in memory. Apply later changes through `StateDelta`.

The [state recovery contract](saved_state.md) defines how to
read a saved state and rebuild the state at an explicit target. The saved
state reader checks content. Recovery also checks it against a separately
saved record of what was committed. The application can supply this record through
the [PostgreSQL store](save_incident_history.md). Final changes use the
separate format below.

## 5. How state is written for hashing

`incident_state_json_bytes` revalidates a complete `incident_state`, normalizes its semantic sets, and serializes the full resulting document with RFC 8785 JSON Canonicalization Scheme (JCS). It returns UTF-8 bytes. `hash_incident_state` returns the lowercase hexadecimal SHA-256 digest plus `hash_algorithm: "sha-256"` and `json_format: "rfc8785"`.

The hash covers the complete saved incident state. Semantic sets are selected by their declared schema paths, never by a field name found at arbitrary depth. Their normalized members are sorted by JCS bytes, and members with identical JSON bytes are rejected rather than silently deduplicated. `current_plan` remains ordered, while its Evidence/SOP and Digital Twin reference collections and their entity/relation IDs are sets. Any future array must be classified before it is included in the hash. The incident state has no timestamp fields.

Unsafe Pydantic copying cannot bypass this boundary because the JSON writer uses the same export revalidation as ordinary serialization. A JCS document may reorder semantic-set members; parsing it keeps its state semantics and produces the same state identity.

The tests check the exact JSON bytes and SHA-256 for a sample state.

## Updating saved data

The open state, state binding and change reader check their fields directly.
A record with an old format field fails this check. Hashes are calculated from
the current record. A database that contains committed states or changes stops
at upgrade. Save and verify a backup before planning a separate conversion.
Existing histories keep their original bytes and digests.

## Shared nested StateBinding integrity boundary

The shared [StateBinding](procedure_rules.md#2-shared-wire-types-and-identities)
names an incident, its run, its state revision and its hash. SOP, Digital Twin,
trace and recovery checks use the same binding. The functions in `state.binding`
recompute the hash from the supplied state. The caller checks where the state
came from and what access is allowed.

## Saved final decisions

A final decision with later operator actions uses `incident_decision_state`.
A handoff based on a workflow rule uses `policy_handoff_state`. A saved run
completion uses `run_completion_state`. Each has a separate reader, evidence and
change rules. They link back to the original open incident state and advance its
state revision as changes are saved. The [storage guide](save_incident_history.md)
describes which commands are available.
