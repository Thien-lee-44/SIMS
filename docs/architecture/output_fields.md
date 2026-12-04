# Structured Output Contract

**Status:** Draft. Model output is a proposal. The application checks
the fields, source links and decisions before using a reply.

| Record name | Data it carries | Reader |
|---|---|---|
| `report_output` | A decision with links to the reports given to the model | `parse_structured_output` |
| `state_output` | A decision with references for the state and its sources | `parse_full_output` |
| `output_with_context` | A decision with separately selected sources for a report or state | `parse_common_output` |
| `output_with_source_findings` | A decision with findings from the run's source reads | `parse_observed_output` |

Each reader checks the fields for its record kind. B1–B4 use the same
output kind for every case in the same comparison.

## 1. Scope and sources

A controlled batch uses one exact output format, one validator, and the
same decision rules for B1–B4. The following sections explain each
kind and the checks it runs. See [how runs are compared](compare_runs.md). The common field list follows the Software Development Plan §4.7.
- incident assessment;
- evidence references;
- recommended actions;
- SOP step references;
- Digital Twin entity/relation references;
- unresolved conflicts;
- mandatory missing information;
- final state.

This contract covers **structure only**:
- the schema;
- identity binding to the executing run;
- existence of cited evidence in that run's delivered evidence.

It does **not** cover:
- SOP and Digital Twin reference resolution, applicability, authority or loop limits (VAL-01);
- semantic support of claims (VAL-02).

A structurally valid output is therefore not an accepted recommendation (claim and recommendation checks). The artifact carries no reference answer data and no case labels used for scoring: unknown fields such as `evidence_variant` are rejected.

## 2. Envelope and reader

- The report output uses `schema_id: "report_output"`. The reader checks the named kind and its fields.
- Raw model text, `str` or `bytes`, is decoded with the strict decoder (`strict_json_loads`). Its rejection codes (`INVALID_JSON`, `DUPLICATE_JSON_KEY`, `NON_FINITE_NUMBER`, `UNSAFE_INTEGER`, `INVALID_UNICODE`, `JSON_TOO_DEEP`) become validation violations.
- Models are read-only and reject extra fields (`extra="forbid"`). Text is kept as written: no trimming, no Unicode normalization.
- Set-declared collections keep author order and reject duplicates (`DUPLICATE_SET_ELEMENT`).
- Component IDs are unique within their collection (`DUPLICATE_COMPONENT_ID`, located at the repeating component).

## 3. Fields

"Text" means a non-blank string of Unicode scalar values. Violations: `string_type`, `BLANK_TEXT`, `INVALID_UNICODE`. IDs are `StableId`s (`string_pattern_mismatch`). The last column is the **proposed** use in the first sample case evaluation (#77) and the SDP §7.4 metric it feeds; it is not approved until #77's metric decisions are.

| Field | Type and rule | Specific violation codes | Proposed scoring use (#77) |
|---|---|---|---|
| `schema_id` | `report_output` | `missing`, `literal_error` | — |
| `run_id` | ID; must equal the executing run | `RUN_ID_MISMATCH` | Joins the output to its RunRecord |
| `incident_id` | ID; must equal the run's incident | `INCIDENT_ID_MISMATCH` | — |
| `state_version` | Integer 0…2⁵³−1 or `null`; must equal the run's state revision, `null` when the configuration has no IncidentState input (B1) | `STATE_VERSION_MISMATCH` | — |
| `assessment.summary` | Text | — | Not scored |
| `assessment.claims[]` | At least one claim | `too_short`, `DUPLICATE_COMPONENT_ID` | Claim IDs for semantic verification (VAL-02) |
| `…claims[].claim_id`, `.statement` | ID, Text | — | — |
| `….evidence_refs[]` | Set of `{evidence_id}` citations, on claims, actions, conflicts and missing items | `UNDELIVERED_EVIDENCE_REFERENCE` | Traceability completeness (TC) |
| `recommended_decision` | `recommend_action` \| `request_information` \| `human_handoff` | `UNKNOWN_DECISION_VALUE` | Decision correctness; handoff precision/recall |
| `proposed_actions[]` | `action_id`, `description` (Text), `evidence_refs`, `sop_refs`, `digital_twin_refs`. At least one for `recommend_action` | `MISSING_PROPOSED_ACTION`, `DUPLICATE_COMPONENT_ID` | Action constraints (later, with SOP reference answers) |
| `…sop_refs[]` | Set of `{sop_id, step_set, step_id}`; structural only | — | SOP conformance (SCR), after VAL-01 |
| `…digital_twin_refs[]` | Set of `{map_id, map_revision, entity_ids[], relation_ids[]}`; structural only | — | TC, after VAL-01 |
| `unresolved_conflicts[]` | `conflict_id`, `propositions` (set of ≥ 2 Texts), `evidence_refs` | `too_short`, `DUPLICATE_COMPONENT_ID` | Conflict handling recall (CHR) |
| `mandatory_missing_information[]` | `missing_information_id`, `question` (Text), `required_by` (Text), `evidence_refs`. At least one for `request_information` | `MISSING_MANDATORY_INFORMATION`, `DUPLICATE_COMPONENT_ID` | Missing information recall (MIR) |
| `outcome` | Required object | `MISSING_REPLY_OUTCOME` (absent or `null`) | VDCR; stability (final equivalence) |
| `outcome.status` | `final_recommendation` \| `information_required` \| `human_handoff`, matching the decision (§4) | `UNKNOWN_REPLY_STATUS`, `DECISION_OUTCOME_MISMATCH` | As `outcome` |
| `outcome.reason` | Text | — | Not scored |
| `outcome.operator_decision_requested` | Text for `human_handoff`, otherwise `null` | `MISSING_HANDOFF_DECISION_REQUEST`, `UNEXPECTED_HANDOFF_DECISION_REQUEST` | Not scored |

`EvidenceCitation` (`{evidence_id}`) is not IncidentState's evidence reference, which also carries `run_id`. Here the run is the `run_id` on the output, which the validator checks against the execution.

## 4. Decisions and final outcomes

| `recommended_decision` | `outcome.status` | Structural requirements |
|---|---|---|
| `recommend_action` | `final_recommendation` | ≥ 1 proposed action; no mandatory missing information and no unresolved conflict (§6, D3) |
| `request_information` | `information_required` | ≥ 1 mandatory missing-information item |
| `human_handoff` | `human_handoff` | `operator_decision_requested` states the operator decision (SDP §4.10) |

## 5. Validator

`validate_structured_output(candidate, context)` takes:
- `candidate`: raw text, a decoded mapping, or a `StructuredOutput`. Instances are revalidated, so a `model_construct`/`model_copy` result cannot bypass validation.
- `context`: an `OutputContext` with `run_id`, `incident_id`, `state_version` and the `delivered_evidence_ids`. It comes from the runner, never from the model. `delivered_evidence_ids` must be a `frozenset`; a `str` is never read as a set of characters.
- `context.max_raw_output_chars`: an limit checked before start on raw text, checked before strict JSON decoding (`OUTPUT_TOO_LARGE`). It must be stated explicitly. `None` is allowed only when the caller already limits the text, as the inference port's `max_output_chars` does on the B1 path.

It returns an `OutputValidationResult`:
- `violations`, each with a code, a document path (`loc`) and a message;
- `failure_class`: `invalid_output` exactly when there is a violation;
- `output`: set only when the output is valid, so a rejected output cannot be used downstream (NF3).

Every rejection of the candidate is a result, including undecodable text, so a runner records every invalid attempt with `invalid_output` and keeps its raw output (#75 AC3; the RunRecord side is B1-01, #78). Only an invalid `context` raises (`InvalidOutputContextError`), because that is a caller error. The validator never repairs output.

The rules use the ID `BASIC_OUTPUT_CHECK_ID` (`check_basic_output`), recorded with every score. When a rule changes, record the exact rules used so comparisons can check that both runs used the same checks.

Sample outputs for the scorer and runner for the early check are in `apps/api/tests/test_data/structured_output/`, one per reply status.

## 6. Decision record

Approved by @lehoangluan1 and confirmed by @Thien-lee-44 on 2026-10-22 (#75). Changing any item later is a contract change (the saved data guide, §3).

| ID | Decision | Source | Status |
|---|---|---|---|
| D1 | Three reply statuses. | SDP v1.1 §4.7: "recommendation accepted, more-information required or handoff". #75 says two (final recommendation or handoff); the SDP ranks higher (`docs/README.md`). | Approved; supersedes #75's two-status wording |
| D2 | Closed decision vocabulary `recommend_action` / `request_information` / `human_handoff`, one per reply status. | Follows reply status | Approved |
| D3 | A final recommendation is rejected while mandatory missing information or an unresolved conflict remains. | SDP v1.1 §4.9 rule 7 (finish only when no mandatory missing information or conflict remains); fixed output checks "mandatory-unresolved-information invariants" | Approved |
| D4 | A handoff must state the operator decision, but needs no unresolved item: authority or limits that have been reached can trigger it with nothing unresolved. A typed trigger field is left to the handoff package (WP7, B4-04). | SDP v1.1 §4.9 (D_k), §4.10 | Approved |
| D5 | Citations carry only `evidence_id`, scoped by the output's `run_id`. | Evidence identity is (`run_id`, `evidence_id`); @Thien-lee-44 confirmed one-run IncidentState scope during PR #80–#85 remediation. | Approved |
| D6 | The field list of §3. | SDP v1.1 §4.7, rule to use the same output format | Approved |

## 7. Output with state and source references

The `state_output` reader checks the three decisions and their final result. A recommendation requires the missing facts and conflicts to be resolved.

The top fields are schema_id, run_id, incident_id, basis, assessment, recommended_decision, proposed_actions, unresolved_conflicts, mandatory_missing_information and outcome. basis is {kind:"state",state:StateBinding} or {kind:"raw_evidence",run_id:Id,incident_id:Id,evidence_sources:ordered Seq<EvidenceSourceRef>}. Both bind the expected run/incident even with no evidence. Raw evidence never creates an IncidentState. Evidence citations use exact EvidenceSourceRef, SOP citations {evaluation:EvaluationRef,step_ref:StepRef}, and Digital Twin citations {context:DtContextArtifactRef,entity_ids:Set<Id>,relation_ids:Set<Id>}. Assessment claims carry claim_id, statement and all three citation arrays. Actions carry action_id, globally unique claim_id, description and those arrays, including at least one citation to the exact SOP. Every assessment/action claim is material and must be independently verified; `assessment.summary` is an additional implicit material claim with reserved ID `assessment-summary` and exactly the assessment-claim source union (never action-only sources). User-authored claim IDs cannot collide with that ID; the model cannot mark one optional. Other conflict, missing information and outcome fields keep their meanings with exact evidence citations.

The full validator receives application-selected saved sources, complete evidence/SOP-evaluation/Digital Twin context catalogues, expected basis and recorded source read, plan change and agent call counts and limits plus a raw-output limit checked before start. It independently recomputes current SOP findings and Digital Twin contexts through the accepted services, rejects source/version/scope drift, checks actual unresolved State items and all newly checked required information, and permits operational actions only through applicable source-backed SOP steps. Counts cannot exceed the supplied limits; future-loop policy remains the orchestrator's responsibility. Existence and applicability do not establish semantic support. A raw-evidence handoff can cite the evidence the app received. This format rejects raw-evidence claims about procedures, the map, actions, or required information until a separate checker can verify those claims against the source.

The installed `SopEvaluationReader` may read a candidate SOP result for the current state. The caller checks the source list, reference, hash and state, then repeats the evaluation against the source data. Missing or invalid data stops that check. The reader treats saved run history as read only. A result tied to an earlier state stays tied to that state. Callers that use saved history continue to check their results through that reader.

The separate executable verifier driver invokes an independently application-selected assessor for every material claim and requires one result per material claim in `claim_checks`. Each result gives `supported`, `unsupported` or `uncertain`, the reason and supporting references. Imported model self-approval is never an assessor. Common asynchronous acceptance runs rule checks first and accepts a final recommendation only when every material claim is supported. Unsupported/uncertain findings produce an application handoff result; failure/cancellation cannot accept. Cancellation is recorded and propagated. These are application results, not a new state with a final decision schema, role, operator grant, router policy or operational corpus approval. Production assessor/source/policy selection and budgets remain explicit application inputs.

## 8. Output checks with fixed run settings

The `state_output_policy` record holds these required fields:
- `policy`: the complete existing `OutputValidationPolicy` (policy ID/version and all four limits).
- `assessor`: `kind` (`in_process` or `verification_role`), stable `implementation_id`/`implementation_version`, and a JSON object `settings` containing all effective non-secret settings. A declared kind is not permission to call a provider.
- `assessor_timeout_ms`: positive integer; `handoff_decision_requested`: nonblank text.

All declared fields, including the envelope and nested settings, are written using RFC 8785 and included in the SHA-256 hash. No fields are excluded or default-filled. `acceptance_policy_hash` yields `sha256-<digest>`; readers revalidate original model attributes and accept only the exact registered schema. No wire policy object chooses which service performs these checks.

`run_paired_attempt(..., acceptance=FullAcceptanceBinding(...))` is the opt-in direct one-shot composition. Before IDs/ingestion/provider dispatch it checks the installed descriptor and immutable bundle against fixed output/validator refs. The runner builds the evidence scope from its registered evidence and counts exactly one reasoning call, zero tool/retrieval/replan calls. B1 never constructs or reads State; B2 binds its exact current State. It supplies an `output_context` beside the existing reasoning input, and keeps the test condition and reference answer with scoring. The common gate receives the same context and evidence collected by the app. The assessor supplies support claim checks.

Only `in_process` assessment is admitted here; model/role verification requires separately traced and counted inference. A failed output rule check records `invalid_output`; a source/assessor dependency failure is kept, then raised as a sanitized runner error to prevent automatic re-dispatch of the reasoning call. Unsupported/uncertain claims produce a kept handoff, not an accepted recommendation. External cancellation keeps its outcome and propagates; the explicit assessor timeout is a dependency failure. The assessor runs in a separately supervised, shielded task: even if it suppresses cancellation, the supervisor stops when its time limit expires or the task is cancelled, requests assessor cancellation and discards/retrieves any late outcome. It never waits indefinitely for an uncooperative assessor; in-process Python cannot forcibly terminate a coroutine that refuses cancellation. Validation and verification actions keep their actual success/error/cancellation outcomes. The direct result keeps the complete bundle even on provider/scenario failure. Its context is absent if input preparation never completed; its acceptance result is absent if the gate did not complete. These are in-memory observations, not a durable acceptance receipt.

This profile supplies an empty procedure and Digital Twin selection. It rejects operational claims that need those sources.

## 9. Shared output for runs with evidence or state

Read `output_with_context` and its `output_context_policy` with `parse_common_output` and `parse_common_policy`. The application selects sources in `output_context`. `validate_common_output` and `assess_common_output` check a reply.

The output with context keeps the run/incident, assessment, action, final and State-unresolved fields. It replaces the raw basis with `{kind: raw_evidence, scope: RawEvidenceScope}` and adds required `raw_source_findings`. Citation references are discriminated by their schema IDs; cross-basis families are rejected. State output requires an empty raw-finding list. Raw output requires empty State-conflict/missing-item lists and exactly the recomputed unresolved raw requirement observations. Source findings are not persisted State, and independent semantics remain mandatory for every assessment/action plus the summary.

The context contains its exact envelope, run/incident/basis, complete evidence-source list, selected SOP evaluations/Digital Twin contexts, execution counts and the policy for checking them. Its SHA-256 covers the complete policy in RFC 8785 JSON. The application supplies the authorized source readers and assessor.

## 10. Output with source findings

The comparison runner reads `output_with_source_findings` and checks it
with `validate_observed_output`. It uses `source_checked_output_context` to
match the reply to its run, source reads and check policy. The independent
verifier then checks the supported sources for each claim. The application
checks the original data before saving an accepted result.

### Operator response presentation

Final-output producers share presentation guidance without changing stored role
definitions or the JSON output contract. The three decisions remain
recommend_action, request_information and human_handoff. The summary can use
Context and Main finding lines; cited action descriptions can use Next action
and Required result lines when the procedure supports that result. Questions
come from registered mandatory missing information, and handoffs use the saved
operator decision request. Controls and missing information are included only
when supported. Existing replies are not regenerated by a display change.

The application supplies Vietnam time labels from explicit source timestamps.
A simulation clock, wall-clock collection time and receipt time remain separate.
The display uses the accepted answer when available and identifies an unaccepted
model proposal separately from the saved operational outcome.
