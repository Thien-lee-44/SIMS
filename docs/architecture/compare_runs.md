# Rules for comparing B1–B4

## 1. Purpose and comparison principles

The project compares four incident-reasoning configurations under imperfect evidence: B1 (single agent over evidence records), B2 (single agent over structured IncidentState), B3 (fixed five-role multi-agent workflow), and B4 (adaptive orchestration of the same five roles). The comparison examines the effects of structured incident state, functional role specialization, and adaptive routing on decision quality, groundedness, SOP compliance, conflict/missing-information handling, stability, and execution efficiency.

An experiment batch compares configurations on the **same scenario instances with the same controlled resources and evaluation rules**. Only the configuration differences explicitly identified in Section 3 are permitted. A documented design specification does not constitute experimental evidence; B4 routing signals remain candidates until supported by B1–B3 runs on sample cases and failure analysis.

This contract defines controlled factors and permitted differences. Section 5 defines the run details, settings hashes, and rules for exporting results.

## 2. Shared experimental factors

The following factors must be fixed within a comparison batch. The batch's chosen values must be identifiable and consistent for every paired B1–B4 run; no model, dataset, tool, or version is selected by this document.

| Factor | Required common policy | Comparability evidence |
|---|---|---|
| Foundation model | Use the same provider, resolved model identifier, model family/revision, and API/model-version policy for all configurations in the batch. Do not silently switch to another model or provider when a run fails. | Provider/model identifiers and resolved version, or an explicit provider limitation if an immutable revision cannot be obtained. |
| Inference settings | Apply the same supported generation settings (for example, temperature, top-p, per-call output-token limit) and timeout/retry policy. Record whether seed control is supported. Paired seeds or a documented repeated-run seed schedule must be applied consistently rather than silently introducing a seed advantage. | Generation policy and effective parameter values; unsupported or provider-managed settings must be explicitly identified. |
| Available tool set | Use one registry with the same tool names, code, interfaces, permissions and source access rules. No configuration receives an additional information source or a more capable implementation. | Tool registry identity and the access rules used. |
| SOP source | Use the same SOP files and revision, saved copy, rules for when a procedure applies, and retrieval interface across configurations. | SOP data or saved-copy identity, revision, and retrieval contract. |
| Digital Twin source | Use the same operational entity/relation dataset, saved graph revision, and context-query interface. Do not substitute a richer Digital Twin dataset for a particular configuration. | Digital Twin source and saved graph identity and version; shared query contract. |
| Scenario instance | Use the same incident family, scenario ID, input set, evidence condition, event payloads, and observed/received chronology. Keep the sample and evaluation sets separate. | Scenario instance ID, input set ID, evidence condition and event sequence hash. |
| Output and final contract | Require the same structured assessment/recommendation fields, evidence, SOP and Digital Twin references, constraint checks, unresolved-information representation, and final recommendation/handoff outcomes. Apply the same output rule checker and final acceptance rules. | Exact output format, validator settings and final decision rules. |
| Evaluation rules | Apply identical reference answers, metric definitions and implementations, failure-classification policy, and comparison procedure to paired runs. | The scoring rules, the expected answer set and the evaluation policy. |

### 2.1 What equality means

- **Equal availability is not equal usage.** All configurations have access to the same approved tools and underlying SOP and Digital Twin information; the number, timing, and sequence of tool calls are observed outcomes, not values forced to match.
- **Equal scenario information is not equal input representation.** B1 receives the normalized evidence sequence. B2–B4 use a structured IncidentState built from that evidence under the common state-building contract. No configuration may receive additional scenario facts or reference answers unavailable to the others.
- **Configuration-specific prompts are declared differences.** B1/B2 single-agent instructions and B3/B4 role-based instructions must be documented and fixed for the batch. Differences required by input representation or role structure are allowed; unrelated instructions, extra knowledge, or changes made for individual test cases are not.
- **B3/B4 role parity is stricter.** B4 must reuse B3's five role definitions, role-specific views of state, allowed tools, and role instruction versions. The router and its orchestration controls are the intended additional mechanism in B4.
- **Independent runs.** Start each scenario/configuration run without hidden conversation carryover, unreported memory, or prior-run state. Any cache, failure-retry, or provider policy that could affect results must be consistent and disclosed.

### 2.2 Establishing a comparison batch

Before a batch runs, check and save the settings every run will use. The model, tool implementations, saved SOP and Digital Twin data, scenarios, output contract, and evaluation implementations are specified by their actual controlled identifiers when those artifacts exist. A missing implementation or unresolved version remains an explicit dependency; it is not silently treated as fixed.

A repeated-run study may use different declared seeds across repetitions. Pairing and comparison must follow a single predeclared seed schedule and the same shared-factor policy; the reports show where sampling or the provider may vary replies for the same input.

## 3. Controlled configuration differences

| Dimension | B1 — Evidence baseline | B2 — State baseline | B3 — Fixed multi-agent | B4 — Adaptive multi-agent |
|---|---|---|---|---|
| Primary reasoning input | Normalized evidence-record sequence | Incident state at a recorded revision | Incident state at a recorded revision | Same incident state fields as B3 |
| Reasoning architecture | One agent | One agent | Five specialized functional roles | Same five specialized functional roles as B3 |
| Saved incident state as reasoning input | Not used as a persistent structured input | Used | Used | Used |
| Workflow policy | Single-agent processing | Single-agent processing | Predetermined role sequence, not selected from the current state | State-driven selection of the next role or action |
| State views for each role | Not applicable | Not applicable | Declared role-specific views | Same role-specific views as B3 |
| Additional retrieval and replanning | May occur through the declared single-agent/tool policy | May occur through the declared single-agent/tool policy | Only where prescribed by the fixed workflow | Chosen by the adaptive router, subject to explicit set limits |
| Early finish/human handoff | Common final contract | Common final contract | Common final contract within the fixed workflow | Same final contract, with state-driven decision/handoff selection |

### 3.1 B1: single agent over evidence

B1 reasons over the time-ordered, normalized evidence-record sequence and may invoke the approved shared tools. It must not read persistent incident state as its reasoning input. "Raw evidence" distinguishes the evidence sequence from structured IncidentState; it does **not** mean unrecognized camera pixels or sensor signals, and it does not require new perception models. B1 must produce the common structured output for evaluation.

### 3.2 B2: single agent over structured state

B2 uses the current incident state as its primary reasoning input, including available evidence references, conflicts, mandatory missing information, SOP state, and retrieved context when available. Its foundation model, tool registry, scenario facts, output validator, and final contract are held equal to B1. The intended B1→B2 difference is the structured state representation, not access to additional evidence or an upgraded model.

### 3.3 B3: fixed five-role workflow

B3 consists of the following roles in a declared, fixed sequence: **situation assessment → evidence checking → SOP/context retrieval → planning → verification**. Each role has a declared view of state and permitted tools. State mutations pass through the same checks for state changes and revision order; agent-to-agent conversation is not an alternative authoritative incident state.

The workflow executes its prescribed stages rather than adaptively skipping or selecting roles according to incident-state signals. B3 uses the same output, validation, and final contract as the other configurations.

### 3.4 B4: adaptive orchestration over the B3 roles

B4 uses the **same five roles, role instructions, state representation, role input views, permitted tools, source data, and output/verification contract as B3**. The controlled difference is the state-driven orchestration policy: choose the next role/action, request additional retrieval, replan, terminate early when justified, or hand off to a human operator. Retrieval and replanning loops have explicit configuration limits and termination rules.

Uncertainty, unresolved conflict, mandatory missing information, risk, and verification need are **candidate** routing signals. Their eventual selection and validation depend on B1–B3 results from sample cases and failure traces. This contract neither fixes the router's predicates nor claims B4 has been experimentally validated.

## 4. Comparability and drift-control rules

1. **Define the comparison key.** A paired comparison is indexed by experiment suite/batch, scenario instance and evidence-condition variant, with a declared repetition/seed policy. Run configuration (B1–B4) is the compared dimension, not part of the equality key for shared factors.
2. **Compare the saved settings that must match.** The execution/benchmark system must keep the effective identifiers and values listed in Section 2 for each run. Paired runs must have matching copies of shared settings, or equivalent checked identifiers under one documented version policy.
3. **Reject unaccounted drift.** Any mismatch in required common factors—such as provider/model, tools, saved SOP and Digital Twin data, scenario/evidence sequence, output/validator version, or evaluation implementation—must be reported and the runs excluded from a controlled paired comparison unless a separately defined comparison batch is established.
4. **Permit only specified variation.** Differences in reasoning input, agent structure, fixed/adaptive workflow, tool-call count/order, number of agent invocations, latency, and resource use are allowed only as specified in Sections 2–3. Configuration-specific prompt and router policies must be recorded and kept stable within the relevant batch.
5. **Keep role parity for B3/B4.** A role prompt, view of state, allowed-tool list, or verifier change affecting only B4 is an additional intervention and invalidates a claim that the sole experimental difference is orchestration.
6. **Save failures and run each case independently.** Record provider errors, timeouts, retries, and handoff outcomes rather than deleting unsuccessful runs. Retries follow the same declared policy and keep the original failure record. Do not reuse hidden state across runs.
7. **Use common scoring.** Compare the same final constraints and metric implementations. The shared evaluation suite may report SOP conformance, reference traceability, conflict/missing-information handling, valid decision completion, handoff accuracy, stability, agent/tool calls, tokens, latency, and estimated cost separately; no configuration receives a different grading standard.
8. **Keep evaluation cases separate from tuning.** Use the B1–B3 failure analysis before reporting that a proposed B4 routing rule has been validated. The Software Development Plan sets the final data, models, tools, output rules and routing rules, and describes how to repeat the benchmark.

### Expected drift detection

| Mismatch observed in two paired runs | Required treatment |
|---|---|
| Same scenario label but different event sequence or evidence variant | Not comparable; investigate scenario-instance identity. |
| Different model/provider, tool implementation, saved SOP data, or saved Digital Twin data | Not comparable; restore identical shared factors or create a distinct batch. |
| Different output validator, final constraints, or metric implementation | Not comparable under the same scoring contract. |
| Different tool-call counts but identical approved tool registry | Comparable; counts are measured efficiency outcomes. |
| Different B3/B4 role definitions or tool permissions | Not a valid orchestration-only comparison. |
| Different configuration-specific input prompts for B1/B2 as declared and fixed | Permitted representation-dependent difference; keep prompt identity for traceability. |

## 5. Reproducibility metadata and export contract

Every B1–B4 run must be linked to an saved copy of its effective inputs and configuration. The metadata must support paired comparison, shared-factor drift detection, trace lookup, failure accounting, and benchmark export without reconstructing settings from application defaults or mutable source files.

Three logical records are required:

- **ExperimentConfig:** the effective fixed configuration and input references for one run, including the shared factors and the configuration-specific differences defined in Sections 2–3.
- **RunRecord:** a unique execution attempt, its linked configuration, execution status, timing, trace, output/artifact references, and observed resource usage.
- **ExportManifest:** an index of all intended/completed/failed attempts and the corresponding configuration, run, trace, raw-output, and result artifacts.

The tables below define logical JSON fields and responsibilities. They do not define a final machine-enforced schema, storage model, or exact JSON byte format; those must remain compatible with the saved data rules.

### 5.1 Field presence and missing-value rules

- **R (required):** present for every applicable record. Required references must be resolvable to an unchanging version, saved copy, or content identity before a run can be accepted as a reproducible comparison.
- **C (conditional):** required when its stated condition applies. A nonapplicable field may be left out or set to `null` according to the final schema field rules.
- **P (provider-dependent):** record the actual provider-supplied value when offered; otherwise use an explicit unavailable status/reason. Do not substitute `0`, an invented revision, an inferred token count, or an estimated provider-reported cost.
- **Recorded zero versus unknown:** `0` means a known measured count; an unavailable measurement is `null` with an availability/reason marker. Times use explicit units, and timestamps identify their timezone.
- **Independent attempts:** each retry that executes the experiment is a distinct `run_id` linked to the original attempt and its failure/retry reason. Failures and timeouts remain in the exported dataset; no attempt is overwritten.

### 5.2 ExperimentConfig: inputs fixed for one run

`ExperimentConfig` is a JSON-serializable object with the following logical structure.

| Field / group | Presence | Required content and interpretation |
|---|---|---|
| `suite_id`, `batch_id` | R | Identities of the experiment suite and controlled comparison batch. |
| `configuration` | R | One of `B1`, `B2`, `B3`, `B4`; the compared experimental dimension. |
| `common_factors.model` | R | Provider, model ID/family, effective model revision/version policy. When an immutable revision cannot be obtained, mark the revision unavailable/provider-managed rather than claiming it is pinned. |
| `common_factors.inference` | R | Effective supported generation parameters (including temperature/top-p/token limits where applicable), timeout/retry policies, and declared handling of unsupported settings. |
| `common_factors.tool_registry` | R | Controlled registry identity/version and versions of available implementations, interfaces, access permissions and data-source policies. |
| `common_factors.sop` | R | SOP source identity, saved document version, and identity of the lookup and applicability interface. |
| `common_factors.digital_twin` | R | Digital Twin source identity, saved graph revision, and identity of the query interface. |
| `common_factors.output` | R | Named reply kind, applicable reply checks, and common finish and handoff rules. |
| `common_factors.evaluation` | R | Expected answer set and scoring rule IDs and versions, plus scoring/failure-classification policy. Reference answers must **not** be provided as agent input. |
| `common_factors.replay` | R | Explicit fixed UTC replay origin and origin policy, shared by paired attempts and all reruns/retries of the fixed config; Identify planned inputs and set their start time and the [Draft identity contract](../architecture/run_inputs_and_ids.md) §3. |
| `scenario` | R | Scenario ID, input set ID, instance ID, evidence condition and stable identity of the complete validated planned semantic event stream before ingestion, including every delivery and relative chronology (Identify planned inputs and set their start time; [Fields used for the hash](../architecture/run_inputs_and_ids.md) §2). |
| `randomness` | R | Repetition/seed policy, seed support status, and effective seed when supported. A provider-managed/unsupported seed is explicitly identified. |
| `configuration_specific` | R | Reasoning-input contract, agent/workflow identity, and the exact instructions and settings for the configuration. |
| `configuration_specific.fixed_roles` | C | B3/B4: identical five-role definitions, role instructions, views of state and allowed-tool policies. Not applicable to B1/B2. |
| `configuration_specific.orchestration` | C | B3: fixed workflow identity/sequence. B4: router policy/config version, limits for retrieval/replanning and decision/handoff policy. B1/B2: declared single-agent policy. |
| `config_hash` | R, calculated | Digest of the effective run configuration as specified in Section 5.4. |
| `comparison_inputs_hash` | R, calculated | Digest/fingerprint of the comparison-invariant factors and scenario instance; permits parity checks across B1–B4. |

Identify planned inputs and set their start time records the decision
on input hashes and the fixed start time. The
[run settings guide](run_inputs_and_ids.md) describes the named records and
the fields used to check their hashes.

The saved configuration must keep actual references and effective parameter values **in addition to** their hashes. Matching hashes alone do not provide sufficient audit evidence. Record the exact model, tools, SOP, Digital Twin source and metrics used by each batch.

A model with a provider-managed alias rather than a pinned immutable revision must be identified as such, and the limitations on exact reproduction must be disclosed. It must not be reported as a strictly revision-pinned comparison.

### 5.3 RunRecord: execution, trace and usage

One `RunRecord` represents one executed attempt, including an unsuccessful attempt.

| Field / group | Presence | Required content and interpretation |
|---|---|---|
| `run_id` | R | Unique identifier for this execution attempt. |
| `suite_id`, `batch_id`, `configuration` | R | Repeated comparison identity and B1–B4 variant, consistent with the referenced `ExperimentConfig`. |
| `config_hash`, `comparison_inputs_hash` | R | Join to the fixed configuration and equality check for common factors; raw factor values remain accessible through the saved configuration. |
| `scenario_id`, `scenario_input_id`, `scenario_instance_id`, `evidence_variant` | R | Exact input identity; the corresponding event sequence must resolve through `ExperimentConfig`. |
| `repetition_index` | R | Repetition within the declared scenario/configuration batch; retries receive separate attempt IDs. |
| `seed`, `seed_support` | C / R | Effective seed when supported; seed-support status is always required. Unsupported seed is not fabricated. |
| `trace_id`, `incident_id` | R | IDs joining the run to agent/tool/router traces and its incident context. |
| `started_at`, `finished_at`, `duration_ms` | R / C | Start time always required; finish time and measured wall-clock duration required for finished attempts. Use timezone-qualified timestamps and milliseconds for duration. |
| `execution_status` | R | Distinguish `completed`, `failed`, `timeout`, or `cancelled`; do not represent provider errors as successful final results. |
| `final_outcome` | C | For completed runs: distinguish a final recommendation, human handoff, or another final result allowed by the common contract. |
| `failure_class`, `failure_details` | C | Required when the attempt failed, timed out or was cancelled; keep the original failure record and relevant provider error reference when available. |
| `retry_of_run_id` | C | References the preceding attempt when this run is a retry; retry policy is fixed in `ExperimentConfig`. |
| `artifact_refs` | R | Resolvable references for raw output, normalized/validated output, and the full trace; reference state/delta history for B2–B4 and raw reasoning/evidence inputs for B1 as applicable. |
| `usage.agent_calls`, `usage.llm_calls`, `usage.tool_calls`, `usage.retrieval_calls` | R with availability | Instrumented counts with explicit availability; values may be zero only if measured as zero. |
| `usage.input_tokens`, `usage.output_tokens` | P | Record provider-reported counts, if available, with a value or an explicit unavailable reason. |
| `usage.provider_latency_ms`, `usage.provider_cost` | P | Record provider-reported duration/charge where available, including currency for cost. Do not conflate these with measured run wall-clock duration or estimated cost. |
| `usage.estimated_cost` | C | When cost is estimated, record amount, currency, rate-card/version and estimation method separately from provider-reported charges. |

Trace records linked by `trace_id` must be able to identify the operation's run, incident, agent/role, state revision before/after as applicable, model identity, instruction set and run settings, tool invocation, timestamps, routing reason where applicable, and operation result. The detailed trace schema is defined in the action trace contract; the run record stores references rather than duplicating every trace event.

### 5.4 Configuration hashes and parity validation

Two different checks are required:

| Calculated hash | Included content | Excluded content |
|---|---|---|
| `comparison_inputs_hash` | `common_factors` + `scenario`, including scenario input set, evidence condition and event sequence hash and the batch's common seed/measurement policy in `common_factors.inference` or `randomness.policy` | B1–B4 configuration name, configuration-specific prompts/roles/router, observed execution results and per-attempt identities. |
| `config_hash` | `common_factors` + `scenario` + `configuration` + `configuration_specific` + effective `randomness` settings (including seed when supported) | `run_id`, timestamps, trace/output files, run status, calls, latency, tokens, cost and all other post-execution observations. |

Use a cryptographic digest such as SHA-256 over **the specified input written as JSON bytes under the saved data rules**. The JSON writing rules (field ordering, Unicode, time, null/unknown values, numeric representation, sets, and record kind where needed) must be supplied by the saved data format rules before independent implementations can compute interoperable hashes. The input **boundaries above are fixed by this contract**; the precise byte-level representation must not be independently improvised here. Store the hash and JSON format names alongside the hash, and validate hashes against the saved input once the shared rule is finalized.

A batch validator must:

1. Resolve every comparison-relevant source/version reference and reject incomplete required records.
2. Compare `comparison_inputs_hash` **and the underlying shared fields** for paired runs on the same scenario instance/variant. A digest does not replace a value-level check.
3. Compare the declared effective seed/repetition pairing where the provider supports seed control; otherwise state that the provider may vary replies for the same input.
4. Ensure B3/B4 share role definitions, role-specific views, role-prompt identities, allowed tools, output validator and final contract; only orchestration-specific controls may differ.
5. Flag mismatched common factors as `not_comparable` and keep all run records. Do not silently reassign a run to another configuration or drop it from the dataset.
6. Keep the original attempts when applying the controlled retry policy; independently version any intentional change of shared factors into a new comparison batch.

Different tool-call counts, token counts and latency are **outcomes**, not drift. Different `config_hash` values between B1–B4 are expected because their allowed configurations differ. Equal `comparison_inputs_hash` values are necessary but not sufficient for a fair comparison: the stricter B3/B4 role-parity rule must also pass.

### 5.5 Benchmark export manifest

`ExportManifest` must be JSON-serializable and enumerate the complete set of scheduled and executed experiment attempts rather than reporting only successful runs.

| Field / group | Presence | Content |
|---|---|---|
| `export_id`, `suite_id`, `batch_id`, `created_at` | R | Export and comparison-batch identity and creation timestamp. |
| `planned_run_count` | R | Count expected from the fixed benchmark plan; distinguish planned attempts from provider-triggered retries. |
| `config_refs` | R | References to all saved effective `ExperimentConfig` records, their config hashes and shared-factor fingerprints. |
| `runs` | R | Run IDs and references to RunRecord files for completed/failed/timeout/cancelled attempts, including original failures and retries. |
| `artifact_index` | R | Location/content identities for raw inputs, raw outputs, validation/final results, trace records and state/delta history as applicable to each run. |
| `result_refs` | C | Metric/aggregation artifacts when computed; missing metrics do not imply that the run did not occur. |
| `missing_or_unexecuted` | R | Explicit identifiers and reasons for planned runs not performed or artifacts not yet available; empty list if none. |

Every artifact reference must resolve to the intended version/content at export time. The manifest must distinguish a failed run with a saved trace from an unexecuted run, and a provider metric that is unavailable from a measurement equal to zero.

### 5.6 Current settings and results

Use the [comparison setup guide](../run_guides/set_up_comparison.md) for the current settings and the [saved record guide](saved_data_formats.md) to read results. The tables above explain what a comparison must record.

### 5.7 What these measurements cover

This section specifies **metadata fields, required/conditional/provider-dependent availability, hash input boundaries, comparison validation, and export references**. It does not implement an experiment runner, a database schema, the provider abstraction, trace instrumentation, a hash serializer, a benchmark, or the rules for writing JSON bytes. Those implementations belong to WP5–WP10 as scheduled in the Software Development Plan.

## 6. Source references

- **Research Report:** problem boundary, structured incident state, B1–B4 design, SOP and Digital Twin grounding, adaptive routing, and evidence-aware verification.
- **Project Description:** two research phases, B1–B3 experiments and failure analysis before adaptive routing, and controlled comparison objectives.
- **Software Development Plan v1.1:** Sections 2.4 (assumptions), 4.12 (trace/configuration), 5.1 (WP0), 5.6–5.8 (B1–B4 work packages), and 7.1–7.6 (comparison and evaluation protocol).
- **Repository baselines:** Research Design Baseline and Project Scope and Requirements.
