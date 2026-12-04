# Action Trace Contract

**Status:** Draft. An action trace shows what a run did, in what order, and where it
stopped. Record when an action starts and ends defines the
shared start and finish records. Inference, tools, role steps, state changes, output
checks, routing, and final proposals use them (§§9–12). Saved traces are read
using the exact format used to write them. Full action coverage across B1–B4
campaigns still needs evidence. Archive and release checks are separate.

## 1. Sources, code that uses traces, and what is ready

Sources: the source register,
How agents use models and tools,
Repeat and compare experiment runs,
[experiment records and export rules](../architecture/compare_runs.md#5-reproducibility-metadata-and-export-contract),
[saved data formats](saved_data_formats.md),
[model calls](model_calls.md), and the
[First B1 checks](check_b1_runs.md).

`TracedInferencePort` and `tools.ToolExecutor` record model and tool calls.
The fixed and adaptive workflows also record role steps, state changes, and
output checks. Run and archive code read the exact trace format written by the
runner. The first format belongs to the original First B1 checks. Later formats record
state-aware runs, fixed roles, source tools, and the common benchmark. To prove
a provider result, commit, source permission, or final command, check the saved record for that operation.

An action trace keeps the history for checking and recovering one run.
[Operational logs](save_incident_history.md#operational-logs) help the team
find warnings and errors across runs. A log event can point to a run and trace.
Keep the saved action and source records when reviewing a decision.

Implementation stages are separate acceptance milestones:

1. Exact schema/serialization and detached revalidation; pure session/lifecycle validation and metadata adapters.
2. Narrow actual inference hooks, including independently scoped malformed-request rejection and cancellation/recorder-failure integration tests.
3. Role, tool, State, validation/verification, router and hooks in the services that save the final decision are implemented for the commands that record traces today (§§11–12). Issue #123 tracks how exports and saved-run checks find their records. Measured totals and complete action coverage over actual comparison campaigns remain evidence gates consumed by #97/#98.

Schema support is not a dispatch capability. A sealed trace is not evidence of 100% action coverage, provider delivery, trusted sources, durable State or final acceptance. Those require independently observed runtime integrations and sources.

## 2. Common types, references and exact record

Use the existing Id, UInt, PositiveInt, Time, Seq and StateBinding from [SOP §2](procedure_rules.md#2-shared-wire-types-and-identities). JSON booleans are not integers. Time follows the format rule for UTC with six fractional digits. All new objects contain exactly their listed fields; every field is required unless a tagged variant excludes it. Null is allowed only where explicitly listed. Unknown fields, duplicate JSON keys, nonfinite/unsafe numbers, invalid Unicode, unchecked model copies and unknown record kinds are rejected. There are no generated IDs, clocks, policies or defaults in parsing.

StateBinding is the ONE shared State-layer primitive: {schema_id:"incident_state", run_id:Id, incident_id:Id, state_version:UInt, state_hash:StateHash}. Do not create a competing trace/SOP binding implementation. Recompute its existing full-State hash against actual saved State when the binding is trusted. Future State schemas require separately reviewed exact support. The [rules for checking saved state](saved_state.md) is an explicit contract dependency. Shared StateBinding inspection/integrity support is implemented, and the state recovery service reads and checks saved states.

Each trace type checks the settings reference for that trace. The reference has a `config_id`
and a `config_hash` when available. Resolve and check the saved settings before
comparing runs.

InputRef = {input_id:Id, representation:"raw_evidence_sequence"|"inference_request"|"structured_output"|"tool_arguments"|"tool_result"}. input_id is an application-assigned audit identity scoped to this run, NOT a new field asserted to exist inside those payloads. The service that supplies trusted input must keep and independently resolve the exact referenced value. This first schema specifies no new input fields included in the hash, request schema, archive path or content-authentication mechanism. #123 must define and verify the concrete immutable input-ID-to-artifact/content mapping before claiming readers can find the saved input; labels alone do not establish it.

InputAvailability = {status:"available", reference:InputRef} or {status:"unavailable", reason:"not-assembled"|"invalid-request"|"not_saved"|"not-applicable"}. Available means assembled and saved or available from its source at the point where the app checks the input, not adapter-dispatched or provider-delivered. A missing reference is not replaced by planned scenario data or a fabricated empty request.

RoleRef = {role_id:Id, role_version:Id}. Actor = {kind:"agent", agent_id:Id, role:RoleRef|null} or {kind:"component", component_id:Id}. Role IDs/versions resolve through the actual orchestration declaration; this document supplies no new role instructions, selected role input fields or sixth domain role. B1 may explicitly have role=null.

| Record field | Exact meaning |
|---|---|
| schema_id | `basic_run_trace` for this record. The other readers require the kind they read. |
| run_id, trace_id, incident_id | Id; exact attempt scope |
| config | Link to the settings used for this run |
| retry_of_run_id | Id or null; checked against the linked actual RunRecord |
| trace_status | "open" or "sealed" |
| limits | TraceLimits from §7; effective recording resource configuration |
| events | Seq<Event> in recorder append order; may be empty while open |

The trace keeps safe metadata and references. The run keeps source files and model replies separately. Each trace kind checks the settings and basis for that type of run.

## 3. Event records and what starts an action

Every Event contains {event_id:Id, sequence:UInt, run_id:Id, trace_id:Id, incident_id:Id, config_id:Id, action_id:Id, parent_action_id:Id|null, retry_of_action_id:Id|null, actor:Actor, basis:ExecutionBasis, phase:"started"|"finished", recorded_at:Time, details:StartDetails|FinishDetails}. phase selects the details variant. Event IDs are unique; sequence is contiguous beginning at zero. IDs match the containing trace/config. Action IDs are unique logical invocation identities within that run and are distinct from State proposed-action IDs and provider call IDs.

ExecutionBasis is exactly:

- {kind:"incident_state", state:StateBinding}. State run/incident must match the trace. It is the relevant immutable input state revision, not a claim that it remains current during concurrent work.
- {kind:"raw_evidence", state_version:null, input:InputAvailability}. This is B1's explicit absence of incident state as reasoning input. An available basis input has representation raw_evidence_sequence or inference_request. Do not smuggle an incident state or its hash into this branch or call the full planned scenario stream the actual assembled B1 input.

A finished event repeats EXACTLY the started event's action context: run/trace/incident/config, action/parent/retry IDs, actor, basis and operation identity. It cannot replace an unavailable start input with a later value or silently advance its input State. Later input/model/State observations belong to the typed finish result or to a separately started related action.

An action has one started event and at most one later finished event. Unknown/duplicate finishes reject. Parents must have started earlier in the same run and remain open while a child starts/finishes; a parent cannot finish with an open child. No cross-run parent or cycle is permitted. Siblings may overlap. Append sequence, not UTC timestamp sorting, establishes event order. A wall-clock correction cannot reorder history.

An action retry names an earlier finished rejected/error/timeout action in the same run, with the same operation kind, actor and fixed config link. It is a distinct new action and cannot name a currently running or successful action. Attempt-specific call/input IDs may differ; do not require literal equality of descriptors containing a new call ID. The recorder checks structural lineage, not retry eligibility, input equivalence or limits. The actual executor must independently resolve kept inputs and enforce the fixed per-operation retry policy, including applicable model/settings/tool/source equality and State re-evaluation rules. Unavailable input labels cannot establish that equivalence. Cross-run retries use retry_of_run_id and new action identities. Keep the existing B1 sequential run-retry rules; this schema creates no new automatic retry policy.

## 4. Closed operation descriptors and finish results

StartDetails = {operation:Operation, source_links:Seq<SourceLink>}. Source links are immutable ordered causal/audit references; duplicates reject. SourceLink is one of {kind:"action", action_id:Id}, {kind:"input", reference:InputRef}, {kind:"evidence", reference:EvidenceSourceRef}, {kind:"sop", reference:SopSourceRef}, {kind:"building_map", reference:MapReference}, {kind:"dt_context", reference:DtContextArtifactRef}. The last four reuse exact shapes/versions from SOP §2. Evidence keeps (run_id,evidence_id); all run-scoped links must match this trace. Action links point to an earlier action that started in the same run. Source links are not claims that cited facts support an operation or permissions to retrieve content. The installed source reader checks the cited records and their hashes independently.

FinishDetails = {operation:Operation, status:"succeeded"|"rejected"|"error"|"timeout"|"cancelled", duration_ms:UInt, result:OperationResult, issues:Seq<ActionIssue>}. Repeat the exact start Operation. The result discriminator matches its operation kind. Generic failure/timeout/cancellation uses {kind:<matching kind>, observation:"unavailable", reason:"rejected-before-result"|"operation-error"|"timeout"|"cancelled"}; it cannot claim a successful observation. Successful results use the exact table below. LLM results use their special observed-result branch, including rejected/timed-out/cancelled results.

| Operation kind | Other exact Operation fields | Successful result fields, in addition to kind and observation:"available" |
|---|---|---|
| role_action | role:RoleRef, agent_id:Id | result_input:InputAvailability |
| llm_call | request:RequestObservation | inference:InferenceObservation; request_observation:RequestObservation |
| tool_call | tool:{name:Id,source_kind:"incident_sources"\|"case_sources"\|null}, input_contract:{schema_id:Id}, output_contract:{schema_id:Id}, arguments:InputAvailability, requesting_call_id:Id|null, request_ordinal:UInt|null, policy:{allowlist_id:Id,allowlist_version:Id,permission_policy_id:Id,permission_policy_version:Id} | handler_invoked:boolean, output:InputAvailability |
| state_transition | operation:"evaluate_delta"|"commit_delta", delta:{schema_id:"state_delta",delta_id:Id,change_rule:"update_open_incident"} | after:StateBinding, commitment:CommitmentObservation |
| validation | validator_id:Id, validator_settings_hash:Id, candidate:InputRef | verdict:"valid"|"invalid", finding_action_ids:Seq<Id> |
| verification | verifier_id:Id, verifier_version:Id, candidate:InputRef | verdict:"supported"|"unsupported"|"uncertain", finding_action_ids:Seq<Id> |
| routing | policy_id:Id, decision_id:Id | decision:"invoke_role"|"retrieve"|"replan"|"finish_candidate", reason_codes:nonempty Seq<RoutingReason>, related_action_ids:Seq<Id> |
| output_decision | candidate:InputRef, validation_action_id:Id, verification_action_id:Id | disposition:"proposal"|"accepted", decision_status:"final_recommendation"|"handoff", acceptance_action_id:Id|null |

The taxonomy declares metadata shapes, not installed tools, role instructions, router predicates, final values accepted by a new output version or operational policy. Operation identities/contracts must resolve against the approved services. input/output contract schema IDs/versions pass the shared naming rules and resolve to a registered format; Id is not permission to accept an arbitrary version. No wildcard support is granted. role_action requires actor.kind=agent, matching agent_id and role. tool_call requesting_call_id and request_ordinal are either both null or both present; a model-proposed request resolves to its exact recorded call and position in its tool requests. Arguments/output references must use tool_arguments/tool_result representations. A disallowed/unregistered attempt can be recorded as rejected but must not dispatch a handler. Read-only allowlists and the executor, not event fields, forbid actuation.

RequestObservation is {status:"available", call_id:Id, model:ModelIdentity, prompt:PromptReference, settings_id:Id, input:InputRef, allowed_tools:Seq<ToolDeclaration>} or {status:"unavailable", reason:"not-assembled"|"invalid-request"|"not_saved"}. The input reference identifies the saved inference request. Copy `settings_id` from that request. Read the requested values from the request or its run settings and the applied values from the model result.

InferenceObservation contains exactly {call_id:Id, status:<existing CallStatus>, requested_model:ModelIdentity, resolved_model:ModelIdentity|null, effective_settings:Seq<EffectiveSetting>, adapter_invoked:boolean, usage:Usage, error_code:<existing ErrorCode>|null}. All kept fields are checked against the actual revalidated InferenceResult; its existing status/error, invocation, setting and availability invariants remain authoritative. No completion_text, tool arguments, finish-reason text or exception/provider messages are copied. Map completed to succeeded, provider_error to error, and other existing statuses to their same-named trace status. InferenceObservation is allowed on every observed LLM outcome, including pre/post-call rejection, timeout and cancellation. A malformed request with no valid InferenceResult uses the generic unavailable rejection instead; it never fabricates call/model/dispatch IDs. request_observation may keep a later available request only when immutable start request/basis was unavailable; it cannot replace or contradict an already available request. Available start, finish and observed call IDs/model/context/settings must match the saved request and result.

Tool handler invocation is an observed dispatch boundary distinct from a model's request. Generic rejected-before-result is permitted only before handler dispatch. If dispatch occurred before tool failure, its result uses {kind:"tool_call", observation:"available", handler_invoked:true, output:InputAvailability} with matching error/timeout/cancelled status and safe issues. This records dispatch without fabricating output. For a pre-dispatch rejection the available branch may explicitly record handler_invoked=false and output unavailable/not-applicable. A succeeded tool outcome requires handler_invoked=true and available output; rejected pre-dispatch outcomes require handler_invoked=false. Post-dispatch error/timeout/cancelled output remains explicitly unavailable when absent. Check actual tool outcomes and counters in the executor integration; these fields alone prove neither execution nor permission.

State transitions require a saved incident state; raw-evidence input cannot create hidden State transition authority for B1. For evaluate_delta success, independently revalidate actual before State/delta/result, require same run/incident and adjacent version, recompute both State hashes, and use commitment={status:"not-committed"}. This checks a candidate against the rules. The save step runs separately. For commit_delta success, commitment={status:"receipt", receipt_id:Id} must independently resolve to a trusted storage receipt binding the same scope, exact delta/rule and after State. A receipt reference or parsed trace does not authenticate that claim. The concrete receipt contract/production resolver remains #119 and is required before a supported commit_delta producer. Uncertain commit outcome uses the generic unavailable result with reason operation-error and a COMMIT_OUTCOME_UNKNOWN issue; it must not claim rollback, commitment or an authoritative after State. Tracing failure after a genuine commit cannot undo or conceal the committed authoritative history.

Validation/verification success means that the service returned a verdict, not that its candidate passed. finding_action_ids reference earlier finished actions in the same run producing the saved findings; an empty list does not prove there were no findings. Candidate representation is structured_output. Verification's aggregate supported verdict requires all required claim verdicts supported under the independent verifier contract; a trace declaration cannot establish that. RoutingReason is exactly uncertainty, conflict, missing_information, verification_needed, risk, policy_limit or policy_handoff, recording which declared category was observed without selecting a predicate/threshold or claiming research validation. related_action_ids must already exist; future invocation is traced when it actually starts and links back to this decision, not invented as completed here.

A final proposal has acceptance_action_id=null. Accepted disposition requires an independently resolved successful validation with verdict valid, verification with verdict supported and a distinct authoritative acceptance action, linked by acceptance_action_id. Those three actions must already have finished, refer to this exact candidate/input basis and satisfy actual final policy; they cannot refer to the final event itself. A State-backed acceptance resolves the real final delta and, if durable acceptance is claimed, its trusted storage receipt. Current State/Delta v1 do not implement a final mutation; a final event cannot add one or bypass the future reviewed lifecycle contract. B1's raw-evidence validation/acceptance basis needs its separate approved contract before accepted disposition is producible. Trace parsing validates references/shapes only, not these independent gates. Unknown/unsupported/uncertain findings never become accepted because a trace says so.

## 5. Timing, measurements and totals

recorded_at is captured with an injected timezone-aware UTC clock and normalized with existing Time rules. Start/finish duration_ms is measured from an injected finite monotonic clock, using the inference port's current round(elapsed_seconds * 1000) convention; require nonnegative elapsed time and safe integer output. A naive wall clock, nonfinite/decreasing monotonic value or unrepresentable duration is a structured recording failure. Use the monotonic clock for duration and keep events in recorded order. A clock failure may leave an accepted start open; do not synthesize a finish.

Usage reuses the existing input_tokens/output_tokens/provider_latency_ms Measurement values: reported integer, including a genuinely reported zero, or null with unavailable reason. Provider latency remains different from operation duration; run elapsed duration is different from the sum of concurrent/nested action durations. A start without a finish leaves adapter/handler invocation and usage unknown. Do not count it as zero, success or confirmed dispatch.

The trace checks compare recorded values with the saved settings, requests, results and service records. LLM dispatch totals use observed adapter_invoked, keeping pre-call versus post-call rejection. adapter_invoked does not prove provider receipt, billing or completion. Unknown token totals remain unavailable rather than summing only reported subsets into a complete total. Reported charges and estimated costs remain separately governed by the comparison rules; this schema introduces neither a rate card nor a new cost estimate.

role_action records actual orchestration invocation; it does not define agent_calls. Count agent calls and source reads from their own events. Existing B1 count semantics stay unchanged; later #97/#98/#122 integrations must specify their actual observed count mapping and compare it with the run record. Proving all four baseline totals/100% action coverage is a later integration acceptance gate, not a schema unit-test claim.

## 6. Allowed issue details

ActionIssue is exactly {code:ActionIssueCode, location:Seq<LocationToken>, exception_kind:"timeout"|"cancelled"|"validation_error"|"provider_error"|"runtime_error"|"other"|null}. ActionIssueCode is the existing finite inference ErrorCode set or INVALID_REQUEST, INVALID_ARGUMENTS, INVALID_RESULT, UNREGISTERED_OPERATION, DISALLOWED_OPERATION, PERMISSION_DENIED, STATE_VERSION_CONFLICT, STATE_TRANSITION_REJECTED, COMMIT_OUTCOME_UNKNOWN, VALIDATION_FAILED, VERIFICATION_UNSUPPORTED, VERIFICATION_UNCERTAIN, POLICY_REJECTED, OPERATION_ERROR, TIMEOUT or CANCELLED. This finite taxonomy summarizes failure categories; it does not invent concrete service acceptance rules. Successful actions may carry verdict-category issues, but generic failures need at least one matching failure issue. Raw external/provider error codes are not accepted as new ActionIssueCode values.

LocationToken is exactly {kind:"field", name:RegisteredFieldToken}, {kind:"index", value:UInt}, or {kind:"unrecognized"}. RegisteredFieldToken is a fixed implementation registry consisting only of literal field names declared by this trace contract and its explicitly supported nested request/result schemas; token acceptance cannot depend on untrusted document keys. Any unknown source key/location component becomes unrecognized. Never copy an unknown input key, rejected value or arbitrary exception attribute into a trace path. Fixed public category codes and numeric positions keep useful issues without echoing content.

The trace accepts the listed issue fields and checked references. Safe summaries use the closed categories above; arbitrary exception class names/provider codes are not copied. References identify exact kept inputs without embedding them. Services that provide trusted input must prevent secret-bearing IDs/model metadata from entering traces; an Id pattern, matching hash, wrapper type or in-memory recorder cannot prove sanitization or authentic execution.

The parser checks the fields and links in the trace. A separate check compares the trace with the saved records. Authenticated application boundaries independently establish which source was used, which permission applied, and whether the state was saved. These are separate stages. A caller who forges a complete mutually consistent trace/config/result collection still has not proved that the application executed it. This design supplies no production verifier stub, new signing infrastructure, grant source or external authority.

## 7. Recorder lifecycle, limits and failure handling

TraceLimits has exactly {max_actions:PositiveInt, max_events:PositiveInt, max_total_bytes:PositiveInt, max_event_bytes:PositiveInt, max_issues_per_action:PositiveInt, max_source_links_per_action:UInt, max_parent_depth:PositiveInt}. Values are explicitly supplied finite application recording limits, not new experimental retry/loop policies or production numerical defaults. Require 2 * max_actions <= max_events within safe arithmetic, and sufficient total-byte capacity for the record envelope plus each admitted action's start and finish reservations. The final serialized UTF-8 artifact, including delimiters/envelope, must fit max_total_bytes. Existing strict JSON depth/numeric/string-type limits still apply.

Before dispatch, validate the separately supplied application scope, operation/context and start; reserve one finish event slot and max_event_bytes finish capacity alongside the actual start bytes and envelope overhead. Admission accounts for all existing events and all outstanding finish reservations; an exhausted budget rejects the new start before dispatch. Finishing an action uses the reservation for that action, not a later action's capacity; unused reserved bytes become available after successful append. Require each serialized event to fit max_event_bytes. A supplied result exceeding its declared event/issue/source limits rejects recording, propagates and leaves that action open; never truncate it into a fabricated success/error ending. The session must not admit starts that lack a finish reservation, drop events, overwrite older events or evade limits by resetting counters.

Use a single app-controlled append session per trace; append/ID/parent/reservation checks are atomic within that session. Async siblings may overlap, but event-loop callbacks do not block on network/disk. Caller-provided ID/clock sources and pure validated metadata enter the recorder; no process-global run memory, implicit new IDs or cross-run conversation state is added. The recorder keeps trace buffers. The state engine keeps IncidentState or policy authority. Durable queues/storage, cross-process coordination and restart behavior require their actual integration contracts.

Start-recording failure prevents dispatch. Finish-recording failure propagates and prevents sealing; on cancellation the original CancelledError still propagates, with only a safe recording-failure category note. When an original operation exception already exists, keep it and attach the safe recording failure rather than replacing it. Never swallow either failure to report success. A pure operation may have completed, or storage may already have committed, before finish recording fails: keep that distinction and mark the trace incomplete. Do not retry a State commit solely because its trace finish is missing.

Sealing checks every started action has exactly one finish, closed parent/child and retry linkage, no unknown/duplicate finish, consistent scope/config/basis/operation, limits and contiguous sequence. Open captures keep interrupted work without inventing finish timestamp, status or measurements. Sealing does not claim every runtime dispatch passed through these hooks. Independent integration tests must compare real dispatched actions to recorder events, including boundary rejection and cancellation, before making a 100% claim.

## 8. Rejections, compatibility and future evidence

Use existing strict JSON/envelope errors before domain interpretation. Planned domain/recorder rejection codes are TRACE_SCOPE_MISMATCH, TRACE_SEQUENCE_INVALID, TRACE_DUPLICATE_EVENT, TRACE_ACTION_LIFECYCLE_INVALID, TRACE_PARENT_INVALID, TRACE_RETRY_INVALID, TRACE_CONTEXT_CHANGED, TRACE_SOURCE_LINK_INVALID, TRACE_RESULT_MISMATCH, TRACE_INPUT_UNRESOLVED, TRACE_CLOCK_INVALID, TRACE_LIMIT_EXCEEDED, TRACE_UNFINISHED_ACTION and TRACE_CALL_MISMATCH. Unsupported exact State/config/source pairs keep their existing schema/version errors. Recorder/reader errors are exactly {code:<one of these fixed trace/envelope codes>, location:Seq<LocationToken>}; operation issue details keep the separate closed taxonomy in §6. Neither boundary echoes rejected content/unknown keys through a generic Pydantic message.

The typed readers check settings references, event order, and action start and
finish. The artifact store reads `action_trace`, `basic_run_trace`, and
`raw_and_state_trace` by record kind. The role, tool, model test and campaign
archives use `role_run_trace`, `tool_run_trace`, `model_test_trace`, and
`comparison_trace` with a typed reader for each kind. Open earlier experiment files
with the Git revision that created them.

Settings, incident state, SOP and Digital Twin references still need separate
content checks. An archive checks every file against its saved hash.

Implementation acceptance must demonstrate rejection of unsupported kinds, unknown fields, invalid JSON and unsafe copies; detached immutable values; begin/end, open/sealed, parent/retry/concurrency and scope invariants; reserved finish limits; clock/recorder failures; malformed and caps-rejected requests; cancellation and pre/post-adapter rejection; input availability versus dispatch; unchanged earlier bytes/readers and measured totals; no secret/unknown-key echo; State evaluation versus authentic commit receipts; and final gates that trace claims cannot bypass. Use stub providers and sample service data that cannot be used in operations. Then real integration coverage must verify every applicable role/LLM/tool/State/router/final action, failed/cancelled attempts and totals checked against saved records. No actual provider, numerical research limits, production permissions, approval of reference answers or empirical gain is selected by this document.

## 9. Bounded pure inspection implementation

The first #118 slice exposes incident_platform.tracing.parse_basic_run_trace, load_basic_run_trace_json, dump_basic_run_trace and basic_run_trace_json_bytes with immutable BasicRunTrace claims and closed TraceValidationError outputs. Parsing checks source attributes before serialization, strict JSON and the expected record kind, shared StateBinding/source-reference shapes, closed issues, ordered lifecycle, scoped parent/retry/reference consistency, observed result/status consistency and declared resource limits. The trace reader checks model details before copying the source fields. Subclass serializers and aliases cannot replace actual registered source values. State, SOP and Digital Twin references remain claims until independently resolved and recomputed; no State/history/source authentication is added.

The reader and runtime session in §10 share one incremental lifecycle inspector. Its linear action/call/request indexes check prior source/finding/routing references and internal final-gate claims. When its referenced request is available, an observed dispatched model-linked tool must match the exact name/version in request.allowed_tools. Unavailable request data remains unknown: inspection keeps the observation without claiming a declaration or interpreting unknown as forbidden. The trace can record attempts still in progress and requests rejected before dispatch. These checks cover trace structure. Verify the tool request’s position and arguments, provider call, permissions, receipt, and final acceptance from their separate records. Successful/failed service verdicts remain observations; available assembled input never implies dispatch. Unmatched starts remain open with no invented invocation, usage or outcome.

The byte writer emits compact UTF-8 JSON using fixed model-field order, ensure_ascii=false, separators comma/colon and no nonfinite numbers; this is a resource-accounting representation, separate from the fields covered by the hash. Inspection checks actual record/event bytes and each admitted-event prefix plus one max_event_bytes finish reservation and its separator for every open action, including the extra envelope bytes needed to change open to sealed. Empty open traces remain readable without an admitted action. This shows that a supplied stream obeys the declared reservation rules; it does not prove a runtime recorder reserved them before dispatch. The runtime session in §10 uses this same accounting and enforces admission atomically before dispatch.

Tests check the saved format, exported sources, metadata, limits, retries and concurrent work. They also check observed failures and links to state, receipts and decisions. The manually started [Full checks workflow](../../.github/workflows/check_all.yml) requires at least 90% combined statement and branch coverage and at least 90% branch coverage for `incident_platform.tracing`. Real campaign runs across B1 to B4 still need their own acceptance evidence.

## 10. Recording model calls in the app

The trace runtime uses incident_platform.tracing.TraceSession(template, new_id, clock, monotonic) with `begin`, `finish`, `read_trace`, and `seal` and a compositional TracedInferencePort(adapter, limits, session, recorder, clock, monotonic). All injected sources/limits are explicit; the template must be empty and open. begin returns an opaque ActionHandle that identifies an action in that session. context_ids exposes the immutable run/trace/incident tuple for request checks against saved records. InferenceTraceScope contains actor, basis, request_input availability, parent_action_id and retry_of_action_id. It is an in-process application value, not a new independently stored wire artifact or a source/policy selector. The trusted application supplies scope, configured adapter, limits and optional existing recorder; model/request data cannot select them.

invoke(request, scope=...) validates original scope attributes independently of request IDs and checks the run IDs, state revision and role before the call. For an assembled valid request, request_input is either an available inference_request reference or explicitly not_saved; contradictory availability is a rejected request. A malformed request is recorded only under the separately validated scope and never supplies trace/run/incident IDs. The wrapper validates scope independently of request IDs. It inspects original request attributes to obtain safe metadata; invalid requests use an unavailable observation under that independent scope. Start admission/finish reservation occurs before actual inference dispatch. Available request references come explicitly from the application service that keeps the model input, and never imply provider delivery. Start context remains immutable; subsequent observations enter the result.

Each invocation constructs the existing inference port with a recorder that writes to both outputs. The recorder saves allowed fields from the actual InferenceResult before forwarding to the optional existing recorder. Separate buffers for each call prevent concurrent calls or cancellation from consuming another call's result. Original recorder exceptions are kept and raised after saving the result; a downstream recorder cannot mutate the detached observation. Cancellation/original errors take precedence over recording failures, with fixed safe notes. If request rejection and admission failure coincide, the original safe request rejection survives with a fixed start-failure note. An actual result that fails source/context checks against saved records leaves its action open and is never replaced by fabricated generic observations. Unexpected operation failure without a valid result can end with explicitly unavailable invocation/usage; it does not infer false dispatch. A failed finish leaves an open span, and no fallback fabricates dispatch, timing, usage or outcome. Calls that use the port without this wrapper keep their existing behavior.

The session keeps trace data within its limits and injected ID/UTC/monotonic sources. Its append operation and lifecycle/reservation checks are atomic; failed admission cannot dispatch. `read_trace` and `seal` recheck the record before export. Generic metadata support covers the eight existing kinds without invoking their services. This original slice integrates actual inference only; the later service hooks and archives below do not turn trace metadata into a production receipt/grant or an all-four runtime-coverage claim.


A non-waiting in-process lock makes append, ID generation, parent checks and finish reservations atomic; concurrent or reentrant access that would wait is rejected. The shared incremental lifecycle index commits no reference/count/byte changes on rejection and is reused by the exact reader. Admission/finish inspect the current event rather than revalidating all prior events. `read_trace` and `seal` copy and check the full record. A failed `seal` leaves the trace open. Injected clock/ID callback failures use closed recording errors (cancellation still propagates); no callback message enters issues.

Tests use scripted replies to check calls through `InferencePort`. They cover rejected requests, provider errors, timeouts, cancellation, concurrent calls, reported usage, and trace limits. Full checks includes both inspection and runtime tests in its coverage checks.

## 11. Shared read-only tool execution

`ToolExecutor` looks up the tool by name and the source kind set by the app.
It checks permission, arguments and replies and applies time and size limits.
`TraceSession` records each call and its result. The app links any retry to
its earlier call.

The registry offers `sop.read` and `dt.graph.read`. The first checks the
saved SOP ID and hash. The second checks permission for the request, then
returns the selected parts of the building map. The app checks and saves
a `dt_context` separately. Both tools can use reports or incident state.

When source tools share a name, the app sets `incident_sources` for
sources installed for an incident or `case_sources` for a checked case
profile. The adapter gets that value from the allowed declaration.

Trace output references resolve to standard bytes held by the tool executor within size limits via `get_saved_input`; durable export remains the caller's responsibility. Untrusted argument text is not saved in the trace. A provider-linked invocation additionally requires an app reader for saved results and an exact completed match for the call, context, and tool request position before dispatch; missing or mismatched source results fail closed. Applications install actual source/permission adapters and numerical limits; no operational grant, model, budget, or actuation tool is supplied.

### 11.1 Record state changes when B2 receives evidence

The single-agent runner passes its `TraceSession` to
`EvidenceStateSession` for automatic evidence-registration deltas. Each actual transition
evaluation starts before the state engine is invoked and finishes with the existing
before/after State bindings and `not-committed` observation. Duplicate/rejected
ingestion that attempts no transition creates no State action. A failed start blocks
evaluation; a failed finish keeps the actual accepted delta and an open span.
Original transition failures/cancellation survive secondary recording failure, and
issues never contain exception text. The scenario runner continues to keep
exceptions from the evidence receiver as failed ingestion attempts.

The raw and state reader compares the actions with the ordered changes and the
resulting state, including interrupted runs. Choose the recording limits before
starting a run.

This is automatic registration instrumentation only: explicit changes proposed by SOP, Digital Twin or other incident rules,
durable B2 recovery, complete shared acceptance, and all-four action coverage remain
separate integration work. B1 still has no incident state.

## 12. Recording shared, fixed-role, and adaptive steps

The later common and role implementations reuse `TraceSession` rather than creating a
second trace authority. `agents.record_actions` records actual role boundaries, inference,
candidate StateDelta evaluation, validation, semantic verification and final
proposal observations. `agents.adaptive` records the installed routing decision and
accepted routing-counter transitions. `tools.ToolExecutor`, the common tool loop and
State tool application keep model-selected tool lineage, actual handler dispatch and
the observation saved by the state command separately. The common acceptance recorder emits
validation, verification and final-proposal actions without treating a trace event
as publication of the final decision.

The writer selects the trace kind that matches the run. B1 records its report
input and rejects state actions. State-based runs link to their actual saved
state, sources and decisions. The adaptive workflow records its choice of next
role. A controlled comparison is needed to evaluate those choices.

The inspectors compare counts of calls, tools and state changes with the saved records. They also compare model use. The model test reader also
joins tool selection, policy, dispatch, result/error status and output references to the
original provider/tool observations. It joins validation, verification and final
proposal actions to the saved output check record from the service, including installed
component identities, candidate linkage, verdicts and proposal outcome. These are
repeatable checks with scripted replies, not measured coverage of every action in an actual
B1–B4 campaign. Failed, cancelled, open and unavailable observations remain explicit
rather than being zero-filled or repaired.

## 13. How to check trace coverage

Coverage is evaluated against records saved separately by the services, never by counting a
sealed trace alone. The table shows which saved records each check uses and what still needs a measured run:

| Action family | Independent kept basis | Check of saved records | Remaining acceptance evidence |
|---|---|---|---|
| LLM | original request/result prefix | request, actor, basis, parent, result and usage checked against saved records | all planned B1–B4 attempts, including failure and cancellation |
| Tool | observations from the tool handler and result references | action identity, selected declaration, dispatch status and kept output join | all installed tool paths and unavailable measurements |
| Fixed role | fixed five-role profile and order | completed B3 requires the exact five role spans, identities and finishes | matched B3 campaign records and per-stage totals |
| State | checked state changes, state history and confirmations from the service | B1 rejects State actions; State-aware archives keep delta and receipt joins | complete accepted/rejected/unknown-commit coverage |
| Validation and verification | common acceptance record and neutral verifier call | candidate, policy, claim check and final-outcome joins | all final classes across the four configurations |
| Router | installed adaptive policy, facts and counter transitions | bounded trial decisions and State counter transitions are kept | reviewed #97 signal evidence and matched B3/B4 records |
| Final | common acceptance plus separate final command/outbox records | proposals cannot substitute for a saved final decision | final publication and recovery evidence for each applicable path |

This ledger is an acceptance map, not a metric definition or a claim that the campaigns
have run. A future coverage percentage must declare its expected action inventory and
count of planned attempts. Include missing, unfinished and unexecuted attempts in that count under the benchmark contract.

## 14. Reading benchmark archives

`experiments.storage.benchmark_archive.write_benchmark` saves a model test.
`inspect_benchmark` checks its `model_test_manifest` and the files it lists. The immutable inventory keeps the
complete effective configurations and selected source bytes; run/execution records;
action and ingestion traces; recovery selectors; exact kept inference, tool-result
and candidate inputs; original planner payload and observed output when present;
ordered final-command companions; and the state saved for that step, its ordered changes and
target binding for State configurations. B1 rejects those hidden State companions.

Inspection requires the independently installed fixed plan and source selector,
verifies every indexed byte digest, rejects missing/unknown/case-colliding paths and
wrong-run/config/trace joins, keeps the counts of retries and unfinished reservations, and
checks the saved call, tool, validation, verification, proposal, decision and state records without redispatch or a new assessment of the output. Parsed archives and
matching hashes remain inspection claims, not portable execution, source, permission,
persistence or final authority.

`result_refs` intentionally remains empty in the runtime archive until the separate
The analysis and export process for #99 publishes approved metric results. Final independent release
verification remains #110 work. Actual B1–B4 campaigns, empirical trace coverage and
exact-commit verification are therefore still required before closing #123.
