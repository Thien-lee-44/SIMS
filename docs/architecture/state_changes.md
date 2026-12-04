# State Change Contract

**Status:** Draft. A role can propose a change to an incident, and the state
engine checks and applies it. This contract defines the approved
`state_delta` operations, the `update_open_incident` rules, and how to replay
saved changes against `incident_state`. Decision and handoff changes use the separate formats described below. Changes to these rules require the
[format and impact review](saved_data_formats.md).

Code: `incident_platform.state`:
- `delta.py`: the delta model and reader;
- `transition.py`: `apply_state_delta`;
- `replay.py`: `replay_state_deltas`.

Persistence is WP9 work (save the change and log entry together): the atomic commit, the append-only delta log and restart recovery. This contract defines no storage.

## 1. Mutation boundary

A `StateDelta` is the only way to change an `IncidentState` (the rule for changing state). Agents and services **propose** deltas. Only the state update rule `I_(k+1) = F(I_k, δ_(k+1); change_rule)` produces the next state, and it returns a new immutable state. The transition reads no clock and has no I/O, randomness or hidden state.

Research report (3.2) defines `δ_(k+1) = (u, κ, J, ΔI, τ)`, applied under rules Γ. Each element maps to a delta field:

| Report | Delta field |
|---|---|
| u, the component that created the update | `actor` |
| κ, the update type | the `op` of each change |
| J, the referenced evidence, steps and entities | `references` |
| ΔI, the content of the change | `changes` |
| τ, the recording time | `created_at` |
| Γ, the version, schema and linking rules | `change_rule` and the envelope |

**Trust boundary.** The engine cannot authenticate `actor`. The trusted command layer sets it: an authenticated operator session or the orchestrator. It is never parsed from model output. Checking an operator decision ID against the decision store is WP9/API work.

## 2. `state_delta`

| Field | Rule |
|---|---|
| `schema_id` | `state_delta` identifies a change to an open incident. |
| `delta_id` | Stable ID, unique within a history |
| `run_id`, `incident_id` | Must equal the target state's |
| `from_state_version`, `to_state_version` | `to = from + 1` (`NON_ADJACENT_STATE_VERSIONS`) |
| `actor` | `{kind: agent \| service \| operator, actor_id, role \| null}` |
| `cause` | Non-blank reason |
| `created_at` | UTC timestamp supplied by the proposer, normalized to microseconds. Recorded for audit only: the order of application is the version order, and proposers' clocks may differ |
| `change_rule` | The rules the delta was proposed under; the engine must implement them (`UNSUPPORTED_TRANSITION_RULES`) |
| `references` | Evidence, SOP-step and Digital Twin references behind the delta. All must resolve in the resulting state (`UNRESOLVED_DELTA_REFERENCE`) |
| `changes` | At least one (`EMPTY_DELTA`). Applied in order, all or nothing |

Every evidence reference a delta adds or cites must belong to the delta's run (`CROSS_RUN_EVIDENCE_REFERENCE`).

**Authority** (approved rule). The actor is recorded for audit. Only an `operator` actor may cite an operator decision to resolve a conflict (`OPERATOR_BASIS_REQUIRES_OPERATOR`). Per-role permissions wait for the B3/B4 role contracts.

## 3. Operations (12)

| Component | `op` | Rule | Rejection codes |
|---|---|---|---|
| E_k | `add_evidence_ref` | Registers run-scoped evidence; evidence is never removed | `DUPLICATE_EVIDENCE_REFERENCE` |
| H_k | `add_hypothesis` | New hypothesis ID | `DUPLICATE_HYPOTHESIS` |
| H_k | `assess_hypothesis` | Sets the assessment and its evidence set together | `UNKNOWN_HYPOTHESIS`, `MISSING_ASSESSMENT_EVIDENCE` |
| C_k | `add_conflict` | Added `unresolved` | `NEW_CONFLICT_MUST_BE_UNRESOLVED`, `DUPLICATE_CONFLICT` |
| C_k | `resolve_conflict` | Needs a checkable basis (report §3.3). An `evidence` basis must be **new** evidence, outside the records involved in the conflict. A `duplicate_or_invalid_record` basis must be one of them. A resolved conflict is never resolved again or reopened; a new conflict is added instead | `UNKNOWN_CONFLICT`, `CONFLICT_ALREADY_RESOLVED`, `CIRCULAR_RESOLUTION_BASIS`, `INVALID_RECORD_NOT_IN_CONFLICT`, `SOP_BASIS_NOT_APPLICABLE`, `DT_BASIS_NOT_RESOLVED` |
| M_k | `add_missing_information` | New item ID | `DUPLICATE_MISSING_INFORMATION` |
| M_k | `resolve_missing_information` | Needs a basis, then removes the item. Accepted bases are evidence, SOP, Digital Twin or operator; declaring a record invalid does not answer a question (report §3.4). The basis is kept in the delta, which is the audit record, and must resolve in the state like a conflict basis | `UNKNOWN_MISSING_INFORMATION`, `INVALID_MISSING_INFORMATION_BASIS`, `UNRESOLVED_RESOLUTION_BASIS`, `SOP_BASIS_NOT_APPLICABLE`, `DT_BASIS_NOT_RESOLVED` |
| S_k | `set_sop_applicability` | Insert or replace by (`sop_id`, `step_set`, `step_id`) | — |
| G_k | `set_digital_twin_context` | Insert or replace by (`map_id`, `map_revision`) | `AMBIGUOUS_DIGITAL_TWIN_CONTEXT` |
| O_k | `replace_current_plan` | Replaces the whole ordered plan | — |
| O_k | `set_recommendation` | Replaces the latest recommendation; never cleared | — |
| ν_k | `increment_routing_counter` | `retrieval` or `replan`, +1; the caller applies any limit | — |

A change keeps the run ID, incident ID and `routing_metadata.rule_set`.
Risk severity stays `unknown`.

**Conflict retention.** The state rules create a new conflict or resolve an existing one. Adding an existing conflict ID is rejected. Resolving a conflict keeps its ID, propositions and evidence references in the current resolved record and leaves the earlier immutable state unchanged. These structural checks record the proposed resolution; semantic adjudication and broader authority policy remain the separate open items in §7.

**Permitted plan steps.** A plan may cite only SOP steps evaluated `applicable` (`PLAN_STEP_NOT_PERMITTED`). This follows report §3.3.2, where 1 lets a step be considered, 0 removes it from the plan and ⊥ asks for information. The engine never edits the plan itself, so a delta that withdraws a cited step must also replace the plan.

**SOP resolution bases.** An `sop` basis that resolves a conflict or answers missing information must also be a step evaluated `applicable` in the state the delta produces (`SOP_BASIS_NOT_APPLICABLE`). A step evaluated 0 does not apply to the incident, and ⊥ is itself unresolved, so neither is a checkable basis. The check runs when the resolution is accepted; a later re-evaluation of the step does not reopen the recorded resolution.

**Digital Twin status.** A `digital_twin` basis must name an entity of context that is `resolved` in the state the delta produces (`DT_BASIS_NOT_RESOLVED`): `unresolved`, `ambiguous` and `stale` context is itself uncertain. It is checked when the resolution is accepted, like an SOP basis. A plan may cite only resolved context (`PLAN_CONTEXT_NOT_RESOLVED`), so a delta that makes cited context unresolved, ambiguous or stale must also replace the plan. The `references` on a delta may still cite context in any status, because they record what was consulted.

**Resulting state.** The resulting state must satisfy every `incident_state` invariant. Its violations are reported under `resulting_state`, and the whole delta is rejected. Examples:
- undeclared evidence;
- a resolution basis that does not resolve;
- a counter beyond the safe integer range.

## 4. Transition results

`apply_state_delta(state, delta)` returns the state at `to_state_version`, or raises an error. Both inputs are revalidated first, so a `model_copy`/`model_construct` result is not a way around validation.

Errors:
- **`StateVersionConflictError`** (`STALE_STATE_VERSION` / `FUTURE_STATE_VERSION`). This follows the rule for checking the state revision. It carries `current_state_version`; the caller re-evaluates against the latest state, and nothing is rebased silently.
- **`StateTransitionError`**. It reports every violation found, each at its document path (`changes.<i>…`, `references…`, `resulting_state…`). The input state is unchanged.
- **`IncidentStateValidationError` / `StateDeltaValidationError`**. An input is itself invalid.

## 5. Rebuild state from saved changes

`replay_state_deltas(initial, deltas, expected_state_hash=None)` starts from the initial state or a saved state at revision `s` and applies changes `s+1…k` in order. It returns the final state, its SHA-256 hash using RFC 8785 bytes, and the number of changes applied.

**The root.** No transition produced the root, so replay first holds it to what a transition guarantees, and reports every problem at `initial…`, even with no deltas:
- **State rules (every state).** These hold for every state, whatever its history: a plan cites only SOP steps evaluated `applicable` and only `resolved` Digital Twin context, and a resolved conflict's evidence basis is not circular and an invalid record cited as the basis belongs to that conflict. Every transition enforces them by constructing its result through the shared IncidentState model. The shared IncidentState model enforces these rules for artifacts, exports, transitions and replay inputs. The transition and replay modules do not keep a separate copy.
- **Version 0.** The root must be a constrained initial state, exactly as `create_initial_incident_state` builds one (for example, no resolved conflict and no plan).
- **Saved state after a change.** Check the current state rules. The record of changes shows whether the SOP applied and the Digital Twin result was resolved when the system accepted the decision. A later check can change those results. Storage verifies the saved state against the committed changes.

The history is checked before anything is applied, and every problem is reported:

| Code | Meaning |
|---|---|
| `STATE_VERSION_GAP` | No delta starts from an expected version |
| `DUPLICATE_STATE_VERSION` | Two deltas start from the same version |
| `DUPLICATE_DELTA_ID` | A delta is repeated |
| `STALE_DELTA` | A delta precedes the starting state |
| `DELTA_OUT_OF_ORDER` | A delta is listed after one that starts from a later version |
| `REPLAY_HASH_MISMATCH` | The final state differs from the recorded hash |

An invalid delta or a transition failure during replay is reported at `deltas.<i>…`. Invalid deltas, the root's problems and the sequencing problems of the valid deltas are reported together, at the deltas' original positions, and no check hides another: a duplicate or gap does not suppress an inversion. An invalid delta still takes part in every sequencing check through the fields it states readably: a string `delta_id` counts for duplicate IDs, and an integer `from_state_version` counts for staleness, duplicate versions, gaps and order. An unreadable field is never trusted. When any version is unreadable, no gap is reported, because the missing version cannot be told apart from the unreadable one. No partial state is returned.

Each input is validated once at the transition/replay boundary. An input that fails the shared IncidentState model raises `IncidentStateValidationError`; version-zero initial-only constraints are aggregated with replay-history problems under `initial`. Direct transition application also checks those shared initial-only constraints before accepting a version-zero input. A malformed `expected_state_hash` (not 64 lowercase hex characters) is a caller error (`ValueError`).

**Uncertainty audit.** Report §3.3 keeps the detection time and creating version of a conflict in ν_k; `incident_state` has no such fields. So `ReplayResult.uncertainty_audit` reads them from the saved state changes. For each conflict or missing-information item it records:
- the version and time it was detected;
- the version, time, actor and basis of its resolution.

A re-added ID gets a new entry. For items already present in the starting state, `detected_in_version` is null, since their history lies before the replayed window. Adding these fields to a later state revision is proposed to the person responsible for STATE-01.

Equal initial state plus equal ordered deltas give the same state hash (NF2). Adding semantic-set members in a different order gives the same identity. Replaying from a saved state gives the same identity as a full replay.

The committed history `apps/api/tests/test_data/state_delta/fire_with_conflicting_reports/` provides the saved change records and the expected final state:
- 6 deltas over the `fire-smoke-room-01` conflicting evidence;
- a conflict and a missing-information item, both later resolved by an operator.

## Changes that save decisions

A change to an open incident uses the `state_delta` kind. The reader checks
the fields and rejects an old format field. The transition rules still check
the actor, run, incident and next state revision before applying changes.

The `incident_decision_change` kind saves a final decision or adds an operator
decision to its history. The `policy_handoff_change` kind records a handoff
based on a workflow rule or a later operator decision. The `run_completion_change`
kind records a completed run. Each reader checks the input state and fields it
needs. A change to an open incident cannot reopen a finished decision.

The [storage guide](save_incident_history.md) explains how the command saves
the decision, receipt and delivery event together.
