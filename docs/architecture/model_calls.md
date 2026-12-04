# Model Call Contract

**Status:** Draft. The application sends model requests through one interface so
workflows can use a test model or an installed provider. The interface checks
requests, sets deadlines, and records call results. Each actual provider profile
needs separate approval for its model, settings, and budget.

## 1. Scope and authority

B1–B4 send model calls through `incident_platform.inference` (How agents use models and tools).
An adapter implements `InferenceAdapter` and handles its provider's protocol.
The application still controls state, tools, role choice, and the
[output checks](output_fields.md).

The request and result are Python values used during the call. Saved run and trace files
record the relevant call details using the exact formats in the
[B1–B4 experiment contract](../architecture/compare_runs.md) §5.

## 2. Request

| Field | Meaning |
|---|---|
| `call_id`, `context` | Call identity and `RunContext` (`run_id`, `trace_id`, `incident_id`, `state_version` — `null` for B1 — and `role`), as the action recording rules require for every LLM operation. |
| `model` | Requested `ModelIdentity`: provider, model ID, revision, and `revision_status` (`pinned`, `provider_managed`, `unavailable`). A revision is present exactly when it is pinned; an alias is never reported as pinned (§5.2). |
| `settings` | Saved `GenerationSettings`: temperature, top-p, output-token limit and seed. `null` means not requested. |
| `prompt` | Exact prompt identity saved with the call. |
| `messages` | `system` and `user` messages only. There is no assistant role, so a call cannot carry conversation history (#76, SDP WP5 criterion 4). Text must be non-blank and contain only Unicode scalar values. |
| `allowed_tools` | Tools the model may request in this call. The app sets the source kind for tools that share a name. |
| `timeout_ms` | Deadline the port enforces for the adapter call. |

There is no field for credentials. Secrets reach a real adapter from the environment only (model call safety rules).

## 3. Port behavior

Each port is configured with `InferenceLimits`, app-controlled resource limits that are independent of the generation settings sent to the provider:

| Limit | Limits |
|---|---|
| `max_input_chars` | Input sent to the provider: message content plus tool declarations. Registry-resolved tool schemas must count here once they exist. |
| `max_tools` | Number of `allowed_tools`. |
| `max_timeout_ms` | Ceiling on a request's `timeout_ms`. |
| `max_output_chars` | Untrusted provider output: completion text plus tool-request names, versions and arguments. |
| `max_tool_requests` | Number of tool requests in one response. |

`InferencePort.invoke` revalidates the request, then records one `InferenceResult` per attempt through the optional `CallRecorder`. Each status allows only its listed error codes; the result model rejects any other pairing:

| Status | When | Error codes |
|---|---|---|
| `completed` | The adapter answered within the deadline with a valid response inside the limits. | none |
| `rejected` | Before a call: another provider, a timeout above the ceiling, too many tools, or input over the limit. After a call: output over the limits, a malformed response, a provider switch, a missing or misreported setting, or a tool request outside `allowed_tools`. | `PROVIDER_MISMATCH`, `TIMEOUT_TOO_LONG`, `TOO_MANY_TOOLS`, `INPUT_TOO_LARGE`, `OUTPUT_TOO_LARGE`, `INVALID_ADAPTER_RESPONSE`, `UNREGISTERED_TOOL_REQUEST` |
| `timeout` | The port's deadline expired, including when the adapter suppressed the deadline's cancellation and returned a response anyway; such a response is discarded. | `TIMEOUT` |
| `provider_error` | The adapter raised `ProviderError`, or any other exception. | `PROVIDER_ERROR`, `ADAPTER_FAILURE` |
| `cancelled` | The calling task was cancelled. The result is recorded once and `CancelledError` is always re-raised, even when the adapter suppresses the cancellation: the port awaits the adapter call through `asyncio.shield`, so the cancellation reaches the port itself. The adapter call is then cancelled; if it ignores that and answers anyway, the answer is discarded. | `CANCELLED` |

An invalid request raises `InferenceRequestError` and makes no call. Errors record a code, the exception type mapped onto the StableId alphabet (or `null` if nothing remains), and a provider code and retryability when the adapter supplies valid ones; they never record exception messages, which may echo credentials or input. Only a completed call carries completion text or tool requests; tool-request arguments remain raw, untrusted text for the tool executor (rules for checking tool calls). A rejected response still records the resolved model, usage and, when well formed, the effective settings. Every result records `adapter_invoked`: whether the port handed the request to the adapter, so the provider may have been called and may bill. It counts adapter invocations only; it does not prove that the request reached the provider or was billed, which only provider-reported usage can show. It is false exactly for the before-call rejections and true for every other status, including a rejected response; LLM-call counts use it rather than inferring a call from the status.

**Recorder.** `CallRecorder.record` runs on the event loop and must not block: it appends in memory (`InMemoryCallRecorder`) or hands the result to a queue that another task persists. If it raises, the exception reaches the caller, except during cancellation: the original cancellation still propagates, and the recording failure, including a `CancelledError` raised by the recorder itself, is attached to it as a note. A wall clock without a timezone, or a monotonic clock that is not finite or goes backwards, is a programming error and raises `ValueError`.

## 4. Recorded settings and measurements

`GenerationSettings.settings_id` identifies the chosen settings. Adapters
that calculate an ID hash the settings without the ID field. Saved requests
and traces carry the same ID.

Every result from a provider response lists each generation setting exactly once as an `EffectiveSetting` with the requested and effective values and a status: `applied`, `not_requested`, `unsupported` or `provider_managed`. Unsupported and provider-managed settings carry a reason and no invented value. Requested and effective values must meet the same limits and types as in `GenerationSettings` (for example `top_p` in (0, 1] and an integer `max_output_tokens` ≥ 1); otherwise the setting is invalid (`INVALID_SETTING_VALUE`) and the response is rejected as `INVALID_ADAPTER_RESPONSE`.

Token counts and provider latency are `Measurement` values: a reported value (a reported `0` is a real zero), or `null` with `availability: unavailable` and a reason, never `0` (experiment contract §5.1). Every adapter-supplied reason, here and on `EffectiveSetting`, is a `StableId` code such as `not-reported-by-provider`, not prose: free text could carry a provider message (rules for recording model calls) of any size into results and traces. A response lists each setting at most once, so the saved metadata stays within its limits. The port measures wall-clock timing separately with injected clocks.

## 5. Fake adapter and compatibility

`FakeInferenceAdapter` replies from a fixed script in order, can raise a scripted error or never reply, reports usage as unavailable unless scripted, and marks unsupported settings with a reason. `call_started(index)` is a per-call event, so a test can cancel a specific call in flight. It makes no network calls and lets the runner for the early check test the same call path without a network.

CI enforces at least 90% branch coverage for `incident_platform.inference` (NF7 domain-critical threshold), as #76 requires a coverage gate.

The opt-in candidate Ollama Qwen3.5 profile
proposes using this port unchanged. It binds its runtime, full model digest, generation policy,
resource controls and registered tool schemas into `settings_id`, then verifies
the installed model before every chat request. It does not add provider state,
tool execution authority or a new serialized artifact. The Draft profile does not
approve a model call or select the model for a controlled batch.

Changes to request, result, settings or measurement fields after preparing a batch can affect comparisons. Review their effect on experiments under the contribution rules.


## 6. Fixed-role execution and common State source material

The callable [FixedWorkflow](../../apps/api/src/incident_platform/agents/workflow.py) implements the fixed situation assessment → evidence checking → SOP/context retrieval → planning → verification sequence. The [installed RoleSet](../../apps/api/src/incident_platform/agents/roles.py) versions the exact prompts, selected State fields, operation permissions and allowed tools for reuse by B4. The selected inputs require the accepted incident state and its recorded run-scoped Evidence companions, keeping the full list of evidence processing steps and observation/reception times. No scenario condition, reference answers, future delivery or conversation history is input.

The fixed roles return a `state_role_reply` with the role ID and profile,
the current state reference, the reason, proposals, output and findings.
A proposal carries a state change and the rule for checking it against the
selected evidence, procedure or Digital Twin data. The role and actor must
match the input. A failed check leaves the state unchanged.

The roles with source tools use `role_reply_with_source_ids`. Planning
can return a result using the IDs supplied by the tools. The comparison
runner uses `source_run_role_reply` for state proposals and an
`output_with_source_findings` reply when planning finishes. The verifier
checks that result separately.

The common [StateSourceFactory](../../apps/api/src/incident_platform/tools/checked_state_sources.py) is available for B2/B3/B4 application composition. Its policy limits the number of procedure checks and Digital Twin results. `state_source_selection` contains `state`, exact `evaluations` and `contexts`; `state_source_material` contains that `selection`, `policy`, independently recomputed `evaluations`, deduplicated native `sops` reloaded from exactly their selected source references and checked by ID/data-version/full hash, and verified `contexts`. The application selects references through its current-State output-context factory. `ToolExecutor` checks permissions and applies the limits and deadline. Calls to `source.material.read` are recorded and count toward the tool limit. Source proposals require the successful selection delivered to the current invocation, with an exact current-State binding, before reading from the service or its context. Direct application callers must explicitly supply that scope; it is access scope, not source authority or an operator grant. Each call checks access to its sources before reading them. Loading a candidate leaves the saved SOP check history as it was. Future comparison freezes must declare the same resource factory, source selection/access policy and capabilities across configurations.

The fifth role is the independent ClaimAssessor invoked once by the state output check after rule checks. There is no extra self-approval call. Actual role, LLM, tool, accepted-Delta evaluation, validation, verification and final stages use the existing TraceSession lifecycle. The fixed policy records explicit round/tool/proposal limits and checks the actual limit on model calls before every inference, stops on failure, keeps unstarted stages and reraises recorded cancellation. Final trace events cover actual recommendation/handoff outcomes; information-required remains intermediate, and rejected/failed/cancelled results create no final event. Final outcomes remain application results; State/Delta v1 gains no final mutation.

Tests use a fake adapter to check what the command saves. Compare actual run results to study model behavior. Production provider, reviewed reference answers, operational source/grant policy and run budget remain separate prerequisites.

The tool registry checks two separate names. A tool declaration selects the
installed operation. Its input and output contracts name the data the tool
reads and returns. A source tool returns `source_tool_read` when it uses the
shared procedure checker, and `case_source_tool_read` when it checks the
procedures selected for a case. The run rechecks the saved source and
incident before using a result.

## 7. Early adaptive workflow trial

The early code-only trial ran ahead of the required B1–B3 failure study.
`AdaptiveWorkflow` reuses `RoleExecutor`, the five roles, their prompts and
selected state fields, the shared tools and source factory, and the independent
output checks. Its `AdaptivePolicy` records separate limits for retrieval,
replanning, calls, and steps, with an explicit policy for unknowns. The seven
possible next steps follow the priority in the research report §3.7. These
routing signals still need testing against matched baseline results.

The installed routing rules record what they read from the current incident state.
The router checks that these facts match the selected rules and state. Missing
facts about authority or sources can lead to a handoff. Before
the system accepts a recommendation, it checks the output and reviews its claims.

Actual decisions, role/tool/inference actions and counter attempts from the state service use `TraceSession`. `RoleStateSession.record_routing_attempt` admits only one existing counter operation from the installed service actor through the existing state change rules; ID and timestamp sources are explicit. Returned history, decision facts, operator question, acceptance findings and trace keep failures/cancellation and handoff context. This in-process code does not implement a change that saves a final decision, production final acceptance, paired runs with the model or evidence for #127/#131. Those acceptance items and #130 integration for saving decisions remain open.

## 8. Optional OpenAI Responses adapter

[OpenAIResponsesAdapter](../../apps/api/src/incident_platform/inference/openai_responses.py)
uses the Responses HTTP API when the application installs it. Supply a
`SecretStr` API key outside saved artifacts, the shared `ToolRegistry`,
`ResponsesHTTPLimits` for HTTP byte limits, and the port's `InferenceLimits`.
The request supplies the model and its generation settings. The default app
sets no key, model, or budget and makes no provider calls.

Each call uses the fixed HTTPS endpoint with `store=false`, a new client, and
no redirects, environment proxy settings, saved cookies, conversation IDs, or
automatic retries. Tool schemas count toward the input limit. The adapter
sends `strict=false` to keep optional fields. It maps tool aliases back to the
exact registered name and version and passes text or tool arguments to the
application for validation. Tool execution stays in the application. The
adapter ignores reasoning items and rejects responses containing only reasoning,
a refusal, or an unsupported output type.

The adapter sends explicitly requested temperature, top-p, and maximum output
tokens. It rejects temperature above 2, an output limit under 16 tokens, and a
separate pinned-revision selector before HTTP. It records requested seeds as
unsupported. It reports the resolved model, effective settings, and token usage
only when the provider supplies them, and keeps no HTTP error bodies or headers.
The [adapter tests](../../apps/api/tests/inference/test_openai_responses_adapter.py) use
HTTPX `MockTransport`. Model use still needs an approved provider profile,
credentials, budget, and run plan.
