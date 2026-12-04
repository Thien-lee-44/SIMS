# SOP Rules and Step Checks

**Status:** Draft. A Standard Operating Procedure (SOP) explains when an action is
allowed and what evidence or authority it needs. This contract defines how the
application reads those rules and checks one step against the available evidence.
First procedure and Digital Twin data contracts sets the base format.
Sections 9–13 describe the code. Real operating procedures, production access
rules, and end-to-end acceptance need separate review.

## 1. Authority, impact and scope

Sources: committed SDP v1.1 §§4.6–4.7, 5.5; source register; Write and check standard procedures, Check the output and its evidence, Record which procedure facts are still needed, and [saved data rules](saved_data_formats.md). The following fields and rules define how the project stores procedure data.

Sections 9–13 cover how the code reads procedure definitions, finds
required sources, and checks the selected step against saved evidence.
The evaluation reader checks the saved format. To use that result, the
evaluator reads and checks the underlying state, evidence, procedure, and
history again. A configured adapter can also check Digital Twin facts.
Operator grants need a reviewed source. Only the state engine can accept
a proposed state change.

The app reads `sop_definition` to check procedure steps and saves its findings as `sop_evaluation`. Source access and permission to act are checked separately.

## 2. Shared wire types and identities

Every object below has exactly the listed fields; fields are required unless a tagged variant expressly forbids or permits them. Null is rejected everywhere in these new shapes. JSON booleans are never integers. There are no generated defaults.

| Name | Exact meaning |
|---|---|
| Id | Existing StableId: 1–128 ASCII characters, alphanumeric ends, interior alphanumeric or . _ : -; kept exactly |
| Text | Existing nonblank Unicode-scalar text, kept without trimming or Unicode normalization |
| UInt / PositiveInt | Strict integer 0…2^53−1 / 1…2^53−1 |
| Time | RFC 3339 with a timezone, normalized UTC with exactly six fractional digits; finer precision rejected |
| Set<T> / Seq<T> | JSON array with unique semantic members / ordered JSON array; empty allowed unless stated otherwise |
| SourceCitation | {source_id:Id, source_revision:Id, record_ref:Text}; not a grant or proof of factual support |
| SourceList | One or more source citations in the order recorded |
| ArtifactHash | {value:64 lowercase hex, hash_algorithm:"sha-256", json_format:"rfc8785", hash_fields:Id} |
| StateHash | Existing {value:64 lowercase hex, hash_algorithm:"sha-256", json_format:"rfc8785"}; includes the full state |
| StateBinding | {schema_id:"incident_state", run_id:Id, incident_id:Id, state_version:UInt, state_hash:StateHash} |
| StepRef | {sop_id:Id, step_set:Id, step_id:Id} |
| RequirementRef | {kind:"sop_requirement", sop_id:Id, step_set:Id, step_id:Id, requirement_id:Id} |
| SopSourceRef | {schema_id:"sop_definition", sop_id:Id, step_set:Id, artifact_hash:ArtifactHash} |
| MapReference | {schema_id:"building_map", map_id:Id, map_revision:Id, artifact_hash:ArtifactHash} |
| DtContextArtifactRef | {schema_id:"dt_context", context_id:Id, artifact_hash:ArtifactHash} |
| EvaluationRef | {schema_id:"sop_evaluation", evaluation_id:Id, artifact_hash:ArtifactHash} |
| EvidenceSourceRef | {schema_id:"evidence_record" or "evidence_with_source", run_id:Id, evidence_id:Id} |
| OperatorSourceRef | {operator_decision_id:Id, authority_id:Id, policy_id:Id, policy_version:Id} |
| Truth | "true", "false" or "unknown"; distinct from a boolean requirement's value |
| Path | Nonempty Seq<Text or UInt>; string selects an exact object key, integer selects an array element |

An ArtifactHash identifies the complete normalized artifact using the [hash rules for a building map or query result](digital_twin_data.md#7-graph-hashes-and-saved-formats) or the rules in section 8. Hashes are returned/stored beside artifacts, never inserted into the documents they identify. Saved source IDs plus hashes must resolve to identical immutable content; caller-supplied hash labels are recomputed.

StateBinding is checked against the kept, revalidated actual state and its existing hash. The state must have the same run/incident/version. Source refs are not capabilities: approved app-controlled resolvers independently retrieve/revalidate their content. Independently transmitting any nested request or reference later needs a separate saved record; this document defines no public endpoint or authentication implementation.

## 3. Procedure definition

| Field | Type |
|---|---|
| schema_id | Exactly `sop_definition` |
| sop_id, step_set | Id; immutable source identity pair |
| incident_family | "fire_smoke" or "equipment_utility"; classification, not an applicability shortcut |
| title, description | Text |
| sources | SourceList |
| steps | Nonempty Seq<Step>; keep the order written in the procedure |

Step = {step_id:Id, description:Text, requirements:Set<Requirement>, applicability:Predicate, action_templates:Set<ActionTemplate>, transitions:Set<Transition>}. Step IDs are unique within the step set. Empty requirements/templates/transitions are explicit, valid values; no action or transition is inferred.

ActionTemplate = {action_template_id:Id, description:Text}. IDs are unique within the step. It is recommendation text, never executable instructions or physical tool permission.

Transition = {transition_id:Id, target_step_id:Id, condition:Predicate}. IDs are unique within the step that defines them and targets resolve inside this SOP source. Cycles are allowed; a cycle never executes itself. A transition result cannot authorize an unevaluated destination step.

Requirement = {requirement_id:Id, kind:"evidence"|"context"|"authority", question:Text, required_by:Text, mandatory:boolean, value_type:ValueType, source_specs:nonempty Set<SourceSpec>, candidate_source_or_tool_ids:Set<Id>}.

ValueType is exactly {kind:"boolean"} or {kind:"enum", allowed_values:nonempty Set<Text>}. Requirement IDs are unique/stable within the exact step set. A RequirementRef must resolve to the actual declaration, not merely pass an ID pattern. Requirements declare necessity; hypotheses/actions/Digital Twin subjects do not (decision on required procedure facts).

SourceSpec is exactly one tagged variant:

| kind | Additional fields |
|---|---|
| evidence_field | source_id:Id, payload_path:Path, value_encoding:"scalar" or "tagged_fact" |
| dt_attribute | entity_id:Id, attribute_id:Id |
| operator_grant | authority_id:Id |

Evidence requirements accept evidence_field only; context accepts dt_attribute only; authority accepts operator_grant only and must be mandatory with boolean value_type. Within one requirement, the same evidence source/path cannot be listed with conflicting encodings. Actual source IDs, enum meanings, authority policy and procedures require reviewed content; these types do not supply them.

Predicate is exactly one variant: {op:"literal", value:boolean}; {op:"equals", requirement_id:Id, expected:boolean or Text}; {op:"all"|"any", operands:nonempty Seq<Predicate>}; {op:"not", operand:Predicate}. An equals reference resolves inside the step that defines the requirement and expected must match the declared boolean/enum type. A literal expresses authored unconditional logic; a missing or empty all/any rule never means true.

ASTs are finite JSON trees subject to the existing strict decoder's depth limit. No numeric comparison, arbitrary expression, regex, model confidence, implicit existence test or prose interpretation is supported. Each transition uses the requirements from the step that defines it.

## 4. Source resolution and bindings

The evaluator accepts independently verified app-controlled source context, not wire claims of trust. A serialized binding/result may be parsed for inspection but must pass source revalidation/recomputation before entering a validation, planning or StateDelta proposal gate. Source/grant/permission records do not authenticate themselves. A resolver implementation ID alone is not authorization.

EvaluationInput is the in-process record {state:StateBinding, resolver_id:Id, source_rules:Id, evidence_sources:Set<EvidenceSourceRef>, sop_sources:Set<SopSourceRef>, map_refs:Set<MapReference>, dt_contexts:Set<DtContextArtifactRef>, operator_sources:Set<OperatorSourceRef>, targets:nonempty Set<Target>, item_bindings:Set<ItemBinding>}. The same shape is saved in the evaluation artifact.

Target = {kind:"step", step_ref:StepRef} or {kind:"requirement", requirement_ref:RequirementRef}. A step target activates all its declared requirements and evaluates its step/transitions. A requirement target evaluates only that requirement and emits no step result. Reject duplicate targets and overlapping step/requirement targets rather than silently broadening scope. Unrelated loaded SOP declarations are never activated.

evidence_sources must enumerate exactly the saved state's evidence_refs with their exact record kinds. The resolver considers every declared matching source within that scope, not a model-selected favorable subset. sop_sources contains exactly the distinct step sets addressed by targets. map_refs has zero or one member; every dt_context must reference that map revision and has exactly this input StateBinding. Context queried for another state must be explicitly reevaluated/rebound through the context service, not relabelled. No implicit “latest” selection occurs.

SourceRef is exactly one variant:

| kind | Additional fields |
|---|---|
| evidence_field | run_id:Id, evidence_id:Id, payload_path:Path, value_encoding:"scalar" or "tagged_fact" |
| dt_attribute | context:DtContextArtifactRef, entity_id:Id, attribute_id:Id |
| operator_grant | operator_decision_id:Id, authority_id:Id, policy_id:Id, policy_version:Id |

A source ref must match an actual source specification, input source and immutable saved value. Evidence payload traversal never reads metadata, invokes code or follows a wildcard. scalar reads the exact boolean/enum scalar. tagged_fact reads exactly {status:"known", value:boolean or Text} or {status:"unknown", reason:Text}; this encoding must be authored explicitly in SourceSpec. Null, a malformed tag or a wrong known type is rejected, not converted to unknown. An absent path/source is missing. An enum string has its declared literal meaning; an arbitrary string such as "unknown" never becomes an unknown marker implicitly.

Digital Twin fields use the [Digital Twin attribute contract](digital_twin_data.md#2-saved-building-data-and-graph). A non-resolved context or unknown selected attribute cannot produce a known fact. All consulted Digital Twin results must use the selected building map. operator_grant requires an independently audited decision and approved policy adapter; until those exist, authority is unknown/missing. A verified explicit denial is known(false); lack of a grant is not a denial.

FactBinding = {status:"known"|"unknown"|"missing"|"conflicted", source_refs:Set<SourceRef>, conflict_refs:Set<Id>, reason_code:BindingReason, reason:Text}, plus value only for known:

- known requires ≥1 valid source, the exact typed value, empty conflict_refs and reason_code KNOWN_VALUE.
- unknown has reason_code SOURCE_EXPLICIT_UNKNOWN or CONTEXT_UNUSABLE and ≥1 corresponding source_ref; SOURCE_POLICY_UNAVAILABLE may have empty source_refs when the trusted resolver has no approved source/grant adapter. No fabricated decision/context ID is added.
- missing has reason_code SOURCE_MISSING: the source/field was not obtained. source_refs may keep an attempted Digital Twin context proving the matching target/attribute is absent; they do not turn an explicit unknown into missing.
- conflicted has reason_code SOURCE_CONFLICT, no selected value and requires at least two independently verified known SourceRef witnesses with incompatible typed values for this exact RequirementRef. Each witness must match an actual SourceSpec of that declaration; duplicates or sources of another requirement do not form a pair. No State conflict ID, proposition prose, evidence overlap, resolver identity or similarity can substitute for that typed contradiction.
- All non-known variants forbid value. conflict_refs are audit links only, empty outside conflicted, and never establish the binding status.

BindingReason is exactly KNOWN_VALUE, SOURCE_EXPLICIT_UNKNOWN, CONTEXT_UNUSABLE, SOURCE_POLICY_UNAVAILABLE, SOURCE_MISSING or SOURCE_CONFLICT. Digital Twin absence of this target/attribute is missing; other unusable context outcomes are unknown. A declaration with no approved adapter yields SOURCE_POLICY_UNAVAILABLE rather than granting authority.

Collect verified values separately for each exact RequirementRef and compare them using its declared ValueType. An incompatible pair yields conflicted even if further witnesses agree with one side, another matching source is unknown, or no State conflict exists. All matching known values must agree before known is possible; true differs from 1, and a wrong declared type is rejected before comparison. With no incompatible typed pair, precedence is unknown > known > missing: an unknown matching source prevents complete known agreement; missing alternatives do not invalidate a valid known answer. No State conflict alone changes this calculation. Digital Twin staleness/scope incompleteness remains unknown/missing, not a fabricated competing value.

For a conflicted binding, emit in conflict_refs exactly the unresolved conflicts in the state selected for the check whose evidence_refs contain at least two distinct (run_id,evidence_id) identities belonging to an incompatible pair of this requirement's verified evidence_field witnesses. Each pair's payload path/encoding must match its declared SourceSpec; matching record IDs alone is insufficient. A pair drawn from two paths of one record may establish a typed contradiction but has only one evidence identity, so it creates no State audit link. State proposition prose is never parsed to infer requirement/path association. A conflict whose evidence_refs do not contain such an incompatible two-identity witness pair is not linked.

Verified Digital Twin or operator witnesses can establish a typed contradiction under the same value rule, but do not acquire a State audit link without a future approved typed association. An unassociated State conflict remains unresolved in State and continues to block the shared final-recommendation gate under output v1 D3. A known SOP fact neither resolves that conflict nor authorizes final acceptance.

Material source mismatches reject evaluation; source absence/explicit uncertainty returns findings that explain what remains unknown. No source preference, majority vote, inferred reliability or model confidence resolves a conflict.

For the first evidence-backed evaluator, the application selects the saved-source reader directly; request fields, resolver IDs, hashes and wrapper types cannot choose or authenticate it. It supplies exact kept SOP/Evidence JSON and a complete kept evaluation-history view for the run/incident, with no implicit empty-history fallback. The evaluator reads every evidence record named in the incident state. It checks the declared ID and kind against the saved record for that run. A missing, invalid, or different record stops the evaluation. Only absence of a declared source or path within this completely verified scope produces SOURCE_MISSING. An absent object key or out-of-range array index is an absent path; a wrong intermediate container type, including null, rejects with FACT_TYPE_MISMATCH. The initial evidence-only entry points reject nonempty Digital Twin/operator source catalogues with UNTRUSTED_SOURCE_CONTEXT. Requirements needing those unavailable adapters yield unknown/SOURCE_POLICY_UNAVAILABLE with empty refs; no grant, denial or context is fabricated.

## 5. Exact applicability and transition calculation

equals on a known binding compares strict typed values; unknown/missing/conflicted produces Truth unknown. literal maps its boolean to Truth. all/any use strong Kleene logic; not(true)=false, not(false)=true, not(unknown)=unknown.

| a | b | all(a,b) | any(a,b) |
|---|---|---|---|
| true | true | true | true |
| true | false | false | true |
| true | unknown | unknown | true |
| false | false | false | false |
| false | unknown | false | unknown |
| unknown | unknown | unknown | unknown |

Operators are symmetric; n-ary operands fold this table. Evaluate and record every node in authored order; do not hide results from child rules through short-circuiting.

For each step target, first find any mandatory answer that is missing, unknown, or in conflict. If there is one, the result is `unknown`, even when a separate condition is already false. Keep both findings so the operator can tell what failed and what still needs an answer.

When all mandatory answers are known, combine the step condition with the check for each required grant. A false condition or a verified denial gives `not_applicable`. The result is `applicable` only when the condition and all required grant checks are true. Any remaining doubt gives `unknown`. A known false answer counts as an answer. An absent grant leaves authority unresolved. Both `unknown` and `not_applicable` block use of the step in a proposed action.

These rules describe the order used in the application. Equation (2.10) in the project report lists overlapping cases when the condition is unknown and authority is denied. Use the recorded findings and the order above when checking a run.

For each transition, record its raw predicate. The same mandatory guard overrides its result to unknown; otherwise conjoin it with the step's final Truth and all authority truths. No target-step evaluation or action execution is implied; a planner must separately have a current permitted target evaluation.

## 6. Saved SOP step check

| Field | Type |
|---|---|
| schema_id | `sop_evaluation` |
| evaluation_id | Id |
| input | EvaluationInput from §4 |
| requirement_results | Set<RequirementResult> |
| step_results | Set<StepResult> |
| missing_item_links | Set<ItemLink> |
| missing_item_proposals | Set<MissingProposal> |

RequirementResult = {requirement_ref:RequirementRef, binding:FactBinding}. It exists exactly once for each requirement that the target selects.

PredicateResult = {node_path:Seq<UInt>, result:Truth, requirement_refs:Set<RequirementRef>, source_refs:Set<SourceRef>, reason_code:PredicateReason, reason:Text}. node_path is [] at the root, appends an operand index for all/any, and 0 for not. Results are emitted in preorder; referenced requirements/sources are exactly the union consulted by that node. Literal nodes have empty reference sets.

PredicateReason is LITERAL_VALUE, KNOWN_EQUAL, KNOWN_NOT_EQUAL, UNKNOWN_FACT, MISSING_FACT, CONFLICTED_FACT, ALL_RESULT, ANY_RESULT or NOT_RESULT. The code must match the node and binding/result; free text never substitutes for a code.

StepResult = {step_ref:StepRef, predicate_results:nonempty Seq<PredicateResult>, predicate_result:Truth, authority_results:Set<AuthorityResult>, mandatory_guard:Set<RequirementRef>, applicability:"applicable"|"not_applicable"|"unknown", reason_code:StepReason, reason:Text, transition_results:Set<TransitionResult>}.

AuthorityResult = {requirement_ref:RequirementRef, result:Truth}; it lists every authority requirement and uses equals(true). mandatory_guard is exactly the non-known mandatory set. StepReason is MANDATORY_UNKNOWN when the guard is nonempty, otherwise PREDICATE_UNKNOWN, NOT_PERMITTED or APPLICABLE. Individual node/authority results keep every cause; an unknown authority is already covered by the mandatory guard. NOT_PERMITTED requires a false guarded conjunction; APPLICABLE requires true.

TransitionResult = {transition_id:Id, predicate_results:nonempty Seq<PredicateResult>, predicate_result:Truth, result:Truth, reason_code:"MANDATORY_UNKNOWN"|"STEP_NOT_PERMITTED"|"CONDITION_RESULT", reason:Text}. MANDATORY_UNKNOWN takes priority; otherwise STEP_NOT_PERMITTED when the step Truth is false, otherwise CONDITION_RESULT. All transitions in each step target are represented.

ItemBinding is {requirement_ref:RequirementRef, missing_information_id:Id, kind:"proposed"} or {requirement_ref:RequirementRef, missing_information_id:Id, kind:"existing", prior_evaluation:EvaluationRef}. The caller provides one binding for every for the selected target mandatory requirement; no hidden ID generator exists. An existing binding must match kept prior evaluation linkage and a still-open item in the input state. Never infer a earlier item's identity from required_by prose. A proposed ID must not collide with an unrelated current item or kept linkage.

ItemLink has exactly the same fields as ItemBinding. Emit a link for every non-known mandatory requirement, plus every still-open existing linked item even if its answer is now known. One RequirementRef maps to one ID per run/incident; an ID cannot represent two requirements. Earlier untyped items remain valid v1 items and are not silently matched.

MissingProposal = {requirement_ref:RequirementRef, missing_information_id:Id, question:Text, required_by:Text, candidate_source_or_tool_ids:Set<Id>}. Emit it exactly for proposed links currently mandatory/non-known; copy declaration prose/candidate IDs exactly. There is no proposal to remove or resolve an item. #71 must apply accepted delta/lifecycle rules with recorded basis; an applicability change alone never closes an item.

The saved history view establishes the run/incident-wide RequirementRef/item-ID bijection and exact prior references; artifact parsing/hashing alone does not prove that this view is authoritative or complete. An existing binding references a different evaluation_id at the same or an older state revision, never a future version. After an explicit accepted resolution removes the item from current State, a later need for the same requirement may use proposed with the same historically linked ID. This creates only a new proposal; it neither re-adds nor reopens an item automatically. A current unrelated item or a historical linkage to another requirement is still a collision. The existing StateDelta add/resolve boundary remains authoritative and unchanged.

All result scopes, references, guard values, codes, links and proposals are recomputed against verified input. Import fails if a result is repeated, missing or extra at the verified-consumption boundary.

## 7. Errors, edge cases and verification obligations

Strict JSON/envelope/shape errors use the shared contract errors. Domain rejection is {schema_id:Text, violations:nonempty Seq<{code:Id,loc:Seq<Text or UInt>,message:Text}>}; loc points into the rejected document. Codes for this contract are INVALID_SOP_REFERENCE, INVALID_REQUIREMENT_REFERENCE, DUPLICATE_COMPONENT_ID, INVALID_SOURCE_SPEC, INVALID_PREDICATE, FACT_TYPE_MISMATCH, SOURCE_VALUE_MISMATCH, UNTRUSTED_SOURCE_CONTEXT, INPUT_IDENTITY_MISMATCH, EVALUATION_SCOPE_MISMATCH, EVALUATION_RESULT_MISMATCH and INVALID_MISSING_ITEM_LINK. These are failures, never unknown facts. An unavailable source returns an explicit binding result only when its identity/scope remains valid.

Required future tests: all truth-table rows; explicit literal; mandatory override over a false all/true any; optional unknown; known false versus unknown/missing/conflicted/null/absent; tagged versus scalar encoding; dangling source/step/version; forged grants/bindings; scoped run/state mismatch; target overlap; complete checks; source disagreement; kept missing links; old State/output hashes/readers; no code execution or actuation.

A required known false predicate can make a step not_applicable; an unselected unknown cannot create a need. A requirement-only target cannot claim step applicability. A later not_applicable result neither erases an open item nor retroactively invalidates an audited resolution.

Concrete non-operational verification examples (IDs/fields illustrate source matching, not a procedure):

- Two saved evidence records both give scalar door_open=true while disagreeing on smoke_detected. For a door_open requirement whose SourceSpec selects that path, the binding is known(true) with empty conflict_refs even if an unresolved State conflict cites both records for smoke. That State conflict remains unresolved and still blocks final recommendation.
- For a smoke_detected requirement selecting that path, independently verified true/false values produce conflicted. An unresolved conflict in the checked incident state containing both distinct witness evidence identities is kept as an audit link; deleting that conflict record from a separate valid input State does not turn the typed contradiction into known.
- A State conflict that cites only one contradictory evidence witness plus an unrelated record is not an audit link. Overlap with one record, matching words in propositions, or changing a resolver ID never supplies the missing typed witness.
- Two incompatible selected fields of one evidence record, or verified non-evidence witnesses, may produce conflicted but do not satisfy the two-distinct-evidence-identity rule for a State audit link.
- If door_open is absent in every matching record, its binding is missing/SOURCE_MISSING; an explicitly tagged unknown door_open is unknown/SOURCE_EXPLICIT_UNKNOWN. The unrelated smoke conflict does not change either to conflicted. Null is rejected and known(false) remains an answered value.

Regression tests should cover each example at the verified-consumption boundary, including rejection of forged audit links and recomputation after independently changing the door/smoke values, selected SourceSpec or the state selected for the check. These obligations add no runtime code or new State mapping contract.

## 8. SOP hashes and saved formats

Apply schema validation → declared normalization → RFC8785 UTF-8 → SHA-256. The hash covers the full saved record, including envelope, IDs, reasons, source identity and bindings, with no exclusions or embedded self-digest. hash_fields is procedure_definition or procedure_check. They are content identities, not experiment shared-factor fingerprints; changing evaluation_id legitimately changes evaluation artifact identity.

For sop_definition, steps, every Predicate operands array, every payload_path and source list are sequences. requirements, action_templates, transitions, source_specs, enum allowed_values and candidate_source_or_tool_ids are sets.

For sop_evaluation, targets and every source catalogue, item_bindings, requirement_results, step_results, missing_item_links and missing_item_proposals are sets. Within results, source_refs, conflict_refs, requirement_refs, authority_results, mandatory_guard, transition_results and candidate_source_or_tool_ids are sets; predicate_results and node_path are sequences. Every nested ArtifactHash/identity is an object; no arbitrary array is reordered by matching a key name.

Component identity duplicates reject even if their payload differs. Set members sort by normalized JCS bytes; authored input order remains available before the writer sorts the sets. Ordered SOP steps remain semantic even when the explicit transition graph is identical.

The readers check the procedure and the saved step check separately. The
evaluator reads evidence and recalculates the check. Sections 12 and 13
explain missing information and Digital Twin checks. Keep the procedure
and results that were used in a run. Review changes to the rules before
using them in another comparison. A saved check does not grant permission.

SDP acceptance still requires reviewed two-family procedures with ≥8 steps each and ≥30 approved evaluator cases. Synthetic examples check the rules and cannot establish approval for use in real operations. The B1 reply can record a null state revision. A separately tagged raw-evidence evaluation basis must be designed before B1 #117/#120 integration; it must not create a hidden incident state as reasoning input. The existing raw-output state field remains optional.


## 9. Implemented source-reading slice

The bounded package [incident_platform.sop](../../apps/api/src/incident_platform/sop/__init__.py) reads and writes the current `sop_definition` shape:

- parse_sop_definition validates the kind and fields, finite JSON value tree, read-only source models, finite predicate AST, source-kind/authority declarations, typed predicate references within the same step and transition targets. It also revalidates existing SopDefinition instances from detached data.
- load_sop_definition_json uses the shared strict decoder before that same reader; it rejects unknown fields, duplicate JSON keys and excessive nesting.
- dump_sop_definition revalidates a copy of the original fields of nested values built with unchecked model_construct/model_copy before returning a detached JSON-ready document. Unknown model attributes and permissive-model extras are rejected before serialization can discard them, including on nested AST/source/declaration objects; the same boundary protects parse_requirement_ref and declaration lookup. The reader limits nesting and rejects cycles. Error messages leave out rejected values. Authored steps, predicate operands, paths and source lists keep their sequence order.
- parse_requirement_ref validates the nested identity shape. resolve_requirement_ref checks the named step set, step and requirement; existence does not establish mandatory activation, source truth or authority.
- sop_definition_json_bytes and hash_sop_definition hash the full definition and return its SHA-256 and JSON format beside the source, with no source mutation.

[test_sop_definition.py](../../apps/api/tests/sop/test_sop_definition.py) and [test_sop_json_and_hash.py](../../apps/api/tests/sop/test_sop_json_and_hash.py) cover strict shapes/references, unsafe-object export, immutability, exact reads using the current fields, source/path scope, declared set-versus-sequence identity and an expected RFC 8785 byte string written by hand. [sop_definition_test_data.py](../../apps/api/tests/sop_definition_test_data.py) contains explicitly non-operational synthetic data, not either reviewed eight-step procedure corpus.

The source-reading slice itself adds no SOP fact resolver, applicability evaluator, grant adapter, State mutation, Digital Twin query, tool/API endpoint, operational source data or benchmark result. The subsequent evaluation inspection slice is described below; all verified-consumption and corpus acceptance gates remain open. No published state, evidence, output, state change or expected answer contract or historical fixture is modified.


## 10. Implemented evaluation inspection and shared StateBinding slice

The [evaluation reader](../../apps/api/src/incident_platform/sop/evaluation.py) reads and writes `sop_evaluation` and checks SHA-256 over the complete document in RFC 8785 JSON. Its public entry points are parse_sop_evaluation, load_sop_evaluation_json, dump_sop_evaluation, sop_evaluation_json_bytes and hash_sop_evaluation. The [fixed wire models](../../apps/api/src/incident_platform/sop/evaluation_model.py) and [source-claim shapes](../../apps/api/src/incident_platform/sop/evaluation_sources.py) implement §§2, 4 and 6 without nullable values, generated identities, self-declared trust flags or implicit source/version selection.

Inspection checks exact schema/hash metadata, explicit target/catalogue namespace consistency, nonoverlapping target scope, unique scoped component identities, tagged binding shapes, step/transition result scope, the order of rules and their results and parent/child structure, claimed strong-Kleene arithmetic, mandatory-guard/status priority, authority truth versus its claimed boolean binding and immutable missing-item link/proposal identities. A predicate tree's reference sets must equal its child unions; equality checks must refer to a requirement result from the step that defines it and keep that binding's source refs. For a conflicted claim, two distinct source refs are necessary; an attached State conflict ID also requires two distinct evidence witness identities in the claim. These checks do not verify the witnesses' values or the actual conflict record. Known, unknown, missing and conflicted remain distinct, and non-known variants have no value field.

The reader has no actual SOP declarations, kept State/Evidence, Digital Twin context contents, prior evaluation documents or grant policy adapter. Catalogue hashes and resolver IDs are kept inspection claims. They are not a substitute for independently recomputed identities, target expansion, source-spec matching, source truth, actual mandatory/authority declarations or trusted sources. In particular, inspection cannot prove that every requirement or transition selected from the procedure is present, that proposal prose/candidate IDs match a declaration, that a State conflict has the required incompatible witnesses, or that an existing missing item remains open. The inspection reader itself supplies no declaration-consistency checker or source-recomputation entry point; §11 provides the separate evidence-backed calculation. Its results must not authorize StateDelta creation, final recommendation acceptance or an action.

The one [StateBinding implementation](../../apps/api/src/incident_platform/state/binding.py) belongs to the State package; SOP imports it and the Digital Twin context and state recovery use it too. parse_state_binding/dump_state_binding inspect that nested shape. bind_incident_state and verify_state_binding require an explicitly supplied, detached/revalidated saved State and recompute the existing three-field StateHash to establish identity integrity only. A matching digest establishes neither trusted sources nor source/grant authority. These checks read the incident state and its hash without changing the record. A hash alone never reveals saved State contents.

The [source copy function](../../apps/api/src/incident_platform/contracts/source_copy.py) keeps the original fields so the SOP reader can check them. It checks for added fields, invalid model details, loops and nesting that is too deep. Errors report the reason without printing the rejected values. Each reader checks the format it reads.

[test_sop_evaluation.py](../../apps/api/tests/sop/test_sop_evaluation.py), [test_links_to_saved_state.py](../../apps/api/tests/state/test_links_to_saved_state.py) and [test_source_data_copy.py](../../apps/api/tests/contracts/test_source_data_copy.py) cover inspection roundtrips, forged/model-copy claims, conflicting counts, access scopes, and links, namespace/version mismatches, rejection that leaves source data unchanged, and complete-document set/sequence identity. They use [synthetic evaluation claims](../../apps/api/tests/sop_evaluation_test_data.py), not approved operating procedures, verified grants or evidence-backed evaluator results. The focused CI gate measures these modules with the existing SOP source regressions at the unchanged ≥90% policy, including an explicit actual branch fraction check. The evidence-backed evaluator follows in §11. The pure verified Digital Twin and explicit missing-information consumers follow in §§12–13. Production source/policy adapters, operator verification, the raw-evidence B1 basis and reviewed procedure corpus remain follow-on work; the output check separately runs the required evaluations for the current saved state.


## 11. Implemented evidence-backed evaluator

Sections 4 and 6 explain how the procedure check treats source facts and findings.

[evaluate_sop](../../apps/api/src/incident_platform/sop/evaluator.py) takes an explicit evaluation_id, EvaluationInput, saved_state and mandatory app-controlled [SopSourceReader](../../apps/api/src/incident_platform/sop/source_interfaces.py). It revalidates the original input/State before serialization, verifies StateBinding, reads exact kept SOP/Evidence JSON bytes with the existing strict readers, recomputes SOP hashes, expands explicit targets against actual declarations and checks complete State evidence scope. No source adapter is selected or authenticated by a wire resolver ID or Python result type. The application must establish the source and how it was obtained and the Evidence run association independently. Source-access exceptions remain failures.

The [fact resolver](../../apps/api/src/incident_platform/sop/evidence_facts.py) examines each matching saved value and its source path with strict declared types and encodings, keeping missing, explicit unknown, known false and typed contradiction. It builds links to conflicts in the state only from incompatible selected evidence witnesses with distinct evidence identities. The [predicate engine](../../apps/api/src/incident_platform/sop/predicates.py) evaluates every authored node in preorder, including unshortened branches. Mandatory guards, all declared authority results and all transition results are recorded. Without an installed Digital Twin service, context/authority requirements keep SOURCE_POLICY_UNAVAILABLE and nonempty Digital Twin/operator catalogues reject. The optional verified Digital Twin path is implemented in §13; authority remains unavailable. Transition cycles are represented, never followed or executed.

[SavedEvaluationHistory](../../apps/api/src/incident_platform/sop/source_interfaces.py) is an explicit app-controlled complete namespace index over every saved evaluation's input item_bindings. for_requirement and for_missing_id return all matching saved JSON artifacts; evaluation_json retrieves the exact prior reference. The application must keep the history of evaluations checked against sources, not promote inspection imports or request-provided complete/trusted flags. [Linkage checks](../../apps/api/src/incident_platform/sop/item_links.py) cache/index each retrieved artifact, verify namespace, exact prior hashes/IDs, nonfuture versions, historical bijection and current open-item existence. Same-version reevaluation requires the identical StateBinding because a run/incident/version cannot denote different State content. Proposed recurrence keeps its historical ID and remains a proposal only. No missing-item store or state lifecycle is added.

recompute_sop_evaluation parses an imported candidate, reruns the entire calculation with explicitly supplied kept State/application sources, then compares the whole imported and recomputed records. A matching wire shape, digest, source wrapper or return type never authorizes itself; future consumers must invoke the recomputation boundary with their independently selected sources. The separate inspection reader remains useful without claiming any source truth.

[test_sop_evaluator.py](../../apps/api/tests/sop/test_sop_evaluator.py), [test_sop_evidence_resolution.py](../../apps/api/tests/sop/test_sop_evidence_resolution.py) and [test_sop_item_linkage.py](../../apps/api/tests/sop/test_sop_links_to_open_questions.py) use explicitly non-operational [application source fixtures](../../apps/api/tests/sop_evaluation_test_setup.py). They cover present, missing or mismatched registered records, both supported kinds of evidence, exact types/encodings, all strong-Kleene rows, mandatory override, complete checks, requirement-specific conflicts, imported tampering, history failures/collisions/recurrence and unchanged State. The existing focused CI gate includes them without weakening either coverage threshold. No operational SOP corpus, production source/history/policy adapter, Digital Twin grant, B1 basis, endpoint, output semantic gate, accepted StateDelta integration or acceptance performance result is claimed.


## 12. Explicit SOP missing-information delta integration

The evidence-backed lifecycle integration accepts an explicitly proposed existing StateDelta, an evaluation candidate, the saved State and an application-selected SopSourceReader. It independently recomputes the complete evaluation before consuming it. Only add_missing_information and resolve_missing_information are admitted: additions must match a verified mandatory/non-known proposal exactly (candidate IDs keep set semantics); resolutions must name an existing typed link with a known answer and cite one of that binding's verified evidence witnesses. Known false is an answered fact. Unknown/missing/conflicted status or applicability drift alone cannot resolve an item. One item cannot receive two changes in this integration call. Unsupported or inconsistent selections reject with INVALID_MISSING_ITEM_LINK and a delta.changes path; ordinary delta/version/basis errors keep the authoritative State Engine checks.

The pure integration invokes the existing apply_state_delta and returns a new immutable State only after both gates pass. It neither chooses actions automatically nor mutates the supplied State, authenticates an actor, writes storage, resolves unrelated conflicts or grants final acceptance. The full evaluation and its exact EvaluationRef are returned alongside the accepted delta so the application can keep typed requirement/source linkage separately; The change uses the existing incident state rules and keeps the original required_by text. The evidence-backed resolution path remains unchanged. Section 13 adds optional verified Digital Twin backed resolutions; operator/SOP-policy resolution adapters still require independently approved source contracts. #119 covers saving the accepted result and linked evaluation together.

When the history includes the evaluation under review. the complete namespace index may include the candidate currently being recomputed. Such an entry is indexed normally and its full artifact hash must equal the independently recomputed result; it is not a prior reference merely because it appears in history. An explicit existing-item prior_evaluation must still name a different evaluation ID. Same-ID different content, future State, scope drift and historical bijection collisions continue to reject. This fixes saved-candidate consumption without filtering the registered evaluation history or promoting an inspected import to authoritative history.


## 13. Installed verified Digital Twin adapter and explicit lifecycle

The implemented optional application-only context_service parameter on evaluate_sop, recompute_sop_evaluation and apply_sop_missing_information_delta selects the already installed ContextService directly. It is not a wire selector, request trust wrapper or grant. When it is absent, the evaluator uses only evidence as described in §11, including rejection of nonempty Digital Twin/operator catalogues. Nonempty operator catalogues still reject with an installed Digital Twin service; authority remains unknown/SOURCE_POLICY_UNAVAILABLE.

Before using a fact, the source reader checks each context with `ContextService.check_saved_context`. The reader checks the saved hash and the context's link to the requested state and map revision. A map reference alone does not establish those links. If the required context is absent, the evaluator returns `SOURCE_MISSING`.

A DtAttributeSourceSpec consults a verified context only when that query explicitly selected its attribute and either returned its entity or queried that exact entity as target. Unrelated contexts remain independently verified catalogue entries but do not supply invented matching witnesses. All matching contexts are considered without source preference or favorable filtering. For each match, an absent target/attribute records that the field was not obtained, never physical nonexistence. An explicit UnknownAttribute is SOURCE_EXPLICIT_UNKNOWN. A known attribute is type-checked against the exact declared boolean/enum before checking usability; integers do not answer booleans. Its value contributes a known witness only when the complete context is resolved; otherwise it is CONTEXT_UNUSABLE. All orthogonal context checks remain in the saved referenced artifact.

Incompatible independently verified known values yield conflicted/SOURCE_CONFLICT even alongside unknown observations. Otherwise unknown dominates agreeing known, which dominates missing alternatives. If unknown observations include CONTEXT_UNUSABLE, that reason takes precedence over SOURCE_EXPLICIT_UNKNOWN. Known source_refs contain only the matching known witnesses; unknown/conflicted keep obtained matching witnesses; missing keeps attempted matching context refs. Missing alternatives do not become known witnesses. Digital Twin conflict_refs are always empty; no State conflict audit association is inferred.

The explicit missing-information consumer recomputes with the same installed service before accepting a selected delta. A Digital Twin resolution requires an ExistingItemBinding, its recomputed KnownFactBinding and a matching DtAttributeRef entity in the selected map revision, matching the unchanged DigitalTwinResolutionBasis. The existing State engine must still find that entity in resolved G_k for the same map revision. Applicability never closes an item automatically, and no SOP/operator resolution policy is added. After an add-M or set-G_k delta changes State, subsequent evaluation requires a context actually retrieved and independently verified for that exact new StateBinding; an old query is never relabelled or transplanted. Storage/actor authority and approved operational source content remain separate obligations.


The bounded [Digital Twin fact index](../../apps/api/src/incident_platform/sop/dt_facts.py) verifies each catalogue entry once per evaluation and indexes only explicitly requested attribute/entity observations for targeted resolution. It does not access private ContextService ports or modify published models/fields included in hashes. [Synthetic adapter tests](../../apps/api/tests/sop/test_sop_use_of_digital_twin.py) cover strict values, all source statuses, precedence, unused/tampered/cross-State/hash references, original-attribute revalidation, unchanged behavior for earlier records and real saved-context → evaluation → explicit lifecycle → replay with honest State rebinding. They extend the existing SOP combined/actual-branch coverage gate at its unchanged ≥90% thresholds. No production storage, grant verifier or approved operational procedure/graph is supplied.

## 14. Sample procedures and expected results

The additive [fire/smoke](../../sops/sample_procedures/fire_smoke/review_steps.json) and [equipment/utility](../../sops/sample_procedures/equipment_utility/review_steps.json) sources use `sop_definition`. Each has eight ordered steps and uses the `general_steps` set. These are research decision-support procedures, **not a site's approved emergency or maintenance plan**, expert operational certification, executable control or final EVAL material. Content review remains separate from passing schema/evaluator tests. Existing SOP, reference answers and reviewed Digital Twin source bytes are unchanged. The comparison also loads the case-specific source rules for [fire/smoke](../../sops/sample_procedures/fire_smoke/steps_for_source_checks.json) and [equipment/utility](../../sops/sample_procedures/equipment_utility/steps_for_source_checks.json). Those files select an intake and location check before the first model call and keep the later review questions. Saved source profiles still resolve their recorded paths to these exact bytes.

Safety context is briefly adapted from official [OSHA emergency-action-plan guidance](https://www.osha.gov/laws-regs/regulations/standardnumber/1910/1910.38) (reporting, evacuation/accountability and responsible contacts) and [hazardous-energy guidance](https://www.osha.gov/control-hazardous-energy/) (equipment-specific controls and trained authorized personnel). These references explain conservative review/handoff boundaries; they do not establish which legal rules apply at a site, certify the synthetic procedure or grant permission. No firefighting, entry, switching, lockout, servicing or restart instructions are issued. An immediate real emergency must follow the applicable site process, not await this software.

Fire/smoke steps cover intake, location context, reporting review, occupancy information, route-plan information, specialist hazard review, authority-gated response review and handoff. Equipment/utility steps cover intake, asset context, service impact, dependency information, hazard escalation, authority-gated maintenance review, restoration review and handoff. A positive evidence predicate allows only its written review recommendation, never the physical action being discussed. Restoration review is explicitly not restart permission. Transitions record candidate review order; they neither execute nor authorize the destination, and independent handoff must not wait on a blocked intermediate step.

Each evidence requirement names a source and a Boolean report field to read. The sample reports use source IDs `smoke_response-report` or `equipment_fault_response-report`. These are synthetic report assertions, not sensor-to-fact conversions. Mandatory missing/unknown/conflicted answers force unknown; known false answers remain answered and may yield not_applicable. Context requirements use two alternative synthetic registry observations of the **same** incident/asset-scope proposition on a reviewed entity (`bldg-a.fl-2.rm-201` or `bldg-a.fl-3.ahu-3`). Obtained disagreeing values conflict; they are not competing unrelated asset conditions. The context-step predicate permits only review of obtained verified context. Missing, unknown or contradictory context does not permit that action: information requests belong to the evaluator's unknown/missing-item and independent handoff paths. Neither path licenses an invented evacuation route or a safe equipment intervention. The reviewed Digital Twin seed does not contain these attributes, so the actual seed honestly yields missing. The explicitly named `synthetic-sop-test-only` map copies supply known/unknown/contradictory cases with separate versions and per-entity sample source citations; they do not amend the accepted seed or become operational facts. The source-backed evaluator and installed ContextService revalidate exact State/source bindings in all such cases.

Authority requirements use mandatory `operator_grant` declarations. The current evaluator has no installed verified grant adapter: these cases remain unknown/SOURCE_POLICY_UNAVAILABLE, even if a report claims authority. There are no fabricated approved-grant fixtures or operational permissions. The graph read scope in tests gives access only to sample graph data.

[58 named applicability cases](../../apps/api/tests/sop/test_sample_sop_cases.py) specify expected applicable/not_applicable/unknown answers independently of evaluator outputs. They cover every step with known/missing evidence, both families' explicit uncertainty and contradiction, context known/absent/unknown/conflicted/unavailable cases and authority-report non-substitution. Assertions verify mandatory guards, missing-item proposals, transition results, source checks, exact-reader round trips, source-backed recomputation and unchanged State. The fixture composition is [test-only](../../apps/api/tests/sample_sop_test_setup.py), not a new wire schema or production resolver. Original source-byte SHA-256 values are pinned in tests and exact paths disable checkout newline conversion. Independent content review must examine both procedure text and expected case answers; passing these tests is not self-approval.
