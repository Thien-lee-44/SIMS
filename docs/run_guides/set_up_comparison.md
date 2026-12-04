# Set up a case comparison

The plan records the inputs that make the comparison fair. The setup records
where to find the database and which key name to read. Keep them separate
so others can check the plan without seeing secrets. The setup tests use fake
provider responses. A past model check does not authorize a new comparison.

Keep the fixed public plans, private run data and exported results separate. Use the same runtime configuration for the two Digital Twin conditions; allocate an explicit share of the whole-campaign limit to each exact
plan digest. One repetition contains 120 original cells in each batch, 240 in
total. A cell can contain several reasoning, tool and verifier calls; 240 cells
does not mean 240 model calls.

For Gemini exploratory runs, use the
[short Gemini path](compare_with_and_without_digital_twin.md#gemini-exploratory-run-no-profile-json).
It creates the operator profile from the model ID, uses the existing
`DATABASE_URL` and Gemini `API_KEY` by default, and does not require a manual
JSON file. It is not a substitute for a reviewed strict profile.

For GPT exploratory runs, use the
[short OpenAI path](compare_with_and_without_digital_twin.md#openai-gpt-exploratory-run-no-profile-json).
It creates a profile for the chosen model and uses the Responses adapter with the provider’s settings. With `--key-env API_KEY`, the setup
saves that name of the key setting in the plan instead of `OPENAI_API_KEY`. Leave the API's
sampling defaults and reasoning effort in place. Exact model identity, the
requested output limit, and the checks for saved results and B4 approval
remain in force. This profile is not a substitute for a reviewed strict profile.

<a id="compact-operator-profile"></a>

## Fields for the short profile

`python -m incident_platform.experiments campaign schema` prints the complete
JSON Schema for the convenience input. It is an operator input, not a stored research record. The expanded template uses the existing schema unchanged.
Existing `observed_campaign_template` documents are accepted unchanged.

The researcher supplies these explicit fields once:

| Fields | Meaning |
| --- | --- |
| `suite_id`, `dt_on_batch_id`, `dt_off_batch_id` | Stable campaign and separate immutable condition identities |
| `model`, `transport`, `inference`, `evaluation` | Reviewed model version, adapter settings, output and retry limits, and evaluation reference |
| `acceptance_policy`, `assessor_timeout_ms`, `handoff_decision_requested` | Existing acceptance and verifier semantics |
| `tool_limits`, `tool_policy`, `tool_timeout_ms`, `trace_limits` | Shared limits for tools and traces |
| `single_agent_prompt`, `single_agent_instructions`, `initial_state_declarations` | Fixed baseline input and State declarations |
| `fixed_policy`, `adaptive_policy`, `repetitions` | Original B3/B4 policies and explicit repetition/seed schedule |

The helper reads only installed source-tool definitions and their digest,
output, role input and role identities, duplicated model/settings/limits and verifier
identity, and independently verified initial source selectors. The existing
planner links every case to its plan for both Digital Twin conditions. Use
made-up inputs with scripted replies. Supply credentials through the environment.

The short entry point creates `setup/template.json`, `setup/plans/dt-on/plan.json`,
`setup/plans/dt-off/plan.json` and `setup/runtime.json`. It computes exact original
plan digests and maximum calls and tokens set aside using the existing allocation function.
Run setup uses `DATABASE_URL`. For a provider API, also supply the selected model key.
For an installed model worker, supply its checked Python and model paths and use one case worker.
See [database and model keys](#database-and-model-keys). The model, data and checks come from the saved plan.

## Public run choices and private limits

The template passed to the campaign planner supplies the model identity,
requested generation settings, seed policy and explicit repetition schedule,
timeouts, retry policy, tool limits, verifier profile, acceptance policy, role
policies and transport. The planner binds each case's existing SOP and Digital Twin selection
and original evidence sequence; it does not choose these research parameters.

`ObservedRuntimeConfig` in `set_up_case.py` holds these settings.

| Field | Meaning |
| --- | --- |
| `schema_id` | `comparison_runtime` |
| `service_id` | Stable ID for the service that runs the cases |
| `database_url_env` | Name of the environment variable holding the existing PostgreSQL URL |
| `provider_key_env` | Name of the environment variable holding the provider key, or `null` for an installed model worker |
| `allocations` | One entry for each saved plan, matched by SHA-256 |
| `max_total_attempts` | Limit across all attempt reservations |
| `max_total_model_calls` | Limit across all physical model-call reservations |
| `max_total_reserved_output_tokens` | Limit across all requested output-token reservations |

Each allocation has `plan_sha256`, `max_attempts`, `max_model_calls` and
`max_reserved_output_tokens`. The installation rejects a plan unless its
maximum retry count saved in the plan, physical calls and requested output tokens fit
that allocation. Allocations must fit the limits for the full run. To run
missing cases, choose those cases in a new work directory. Keep the original
results for review. The reservation covers calls and requested output tokens.
The run records token counts when the provider reports them. Billing and cost
require separate records.

The PostgreSQL URL must use the existing `postgresql+asyncpg` installation and
the repository's current persistence schema. The runner does not provision a
database or run migrations.

## Database and model keys

Fill the selected names in the checkout's ignored `.env` using your editor.
Use [the environment example](../../.env.example) for the names and the Docker
database URL. New setups select `DATABASE_URL` and one key for the chosen model:
`MODAL_BEARER_TOKEN` for Modal, `OPENAI_API_KEY` for OpenAI, or `API_KEY` for Gemini.
Shell variables take priority. An empty exported value is treated as missing.

When you continue a run, put the variable names saved in `setup/runtime.json`
in `.env` or in the shell. `--database-env NAME` / `--key-env NAME` select custom variable
names during initial preparation, never credential values. Responses refuses a
`MODAL_` credential name. Endpoint/model variables such as `MODAL_ENDPOINT_URL`
and `MODAL_MODEL_ID` do not override the settings saved in the team profile.

The loader scans only `CHECKOUT/.env` (regular UTF-8 file, at most 64 KiB), with no
parent search, symlinks, shell execution, `${...}` interpolation or global environment
mutation. Duplicate selected names and malformed dotenv syntax are errors.
Prepare never opens `.env`. Status/export can scan it for the selected DB value
when verifying saved results. Readers use the database and source records.
The shared file's raw bytes include other assignments during parsing. Run database
migrations separately with `DATABASE_URL` exported in the shell.

The saved transport selects OpenAI Responses, Gemini GenerateContent or Modal
Chat. `model_adapters.make_model_adapter` builds the adapter, and `InferencePort`
applies the common request limits and checks. Each adapter handles the selected provider API
messages, tool calls, settings and response checks. Unknown transports raise
an error. Modal uses the saved endpoint allowlist and resolved model names.

Campaign preflight rejects Modal Chat with `MODAL_SETTINGS_UNATTESTED`.
The campaign verifier requires proof of applied settings, and the Modal
adapter reports them as `provider_managed`. The
separate B1 model check uses separate run rules.

New Gemini profiles use `check_requested_settings`. The verifier checks
the exact request and leaves effective values unknown when the provider does
not report them. This checkout writes and reads the current settings names.
Use the recorded checkout to read and verify archived runs with earlier names.

Add an adapter for each API format. Claude Messages uses
`tool_use` and `tool_result` blocks. Mistral Chat Completions sends a tool
message with the matching call ID. A vLLM server can expose Chat Completions
and needs a tool parser that fits the chosen model. A new campaign transport
also needs a checked profile that matches the model to the transport, a
mapping for its credential, and preflight checks for the settings it can
prove. Check the request format, tool IDs, limits and errors before registering it.
[Claude tool calls](https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls),
[Mistral function calling](https://docs.mistral.ai/inference/conversations/function-calling),
[vLLM tool calling](https://docs.vllm.ai/en/latest/features/tool_calling/).

Read-only archive inspection creates no inference adapter and never selects or uses the
provider key. It still needs the original private run data and database to check the recorded state changes. To continue a run, keep its private files and database records.

<a id="b4-stage-admission"></a>

With `--progress`, each model call shows the selected API and the HTTP status.
A status code can have more than one cause. Check the service limits for 429 and
the API key and model access for 401 or 403. The progress line uses the status
and the API name from the checked settings.

## Approve B4 settings

Before starting a B4 run, review the B4 cases, source access, routing rules,
and call limits in `WORK/setup/plans/dt-on/plan.json` and
`WORK/setup/plans/dt-off/plan.json`. Keep the review in a separate file for
each condition. The approval JSON includes these fields:

- `schema_id` is `b4_run_approval`.
- `reviewer_id` identifies the reviewer.
- `plan_sha256` is the SHA-256 of the saved plan file for this condition.
- `review_path` points to the review file, relative to the approval file or
  as an absolute path. `review_sha256` is the SHA-256 of that file.
- `b4_config_hashes` maps each B4 `config_id` in the plan to its
  `config_hash.value`.

Run `python -m incident_platform.experiments batch schema --kind b4-approval`
to see the required fields. The runner checks the exact plan, B4 settings,
and review file. Source access and routing still run their checks. If the
policy cannot establish the required facts, it may save a handoff before
making a model call.

Save the approval and review with the run files. Include B3 and B4 in the same
run to list their matched pairs in its export.

## Files to keep

The campaign checks `comparison_trace` directly by its name and fields. Its
settings, results and archive files are still checked against the rules for each file.
Use the saved code revision to open an earlier campaign. Keep its files and hashes
as saved. Prepare a new campaign with the current code to use the new formats.

Keep the private records of source reads, original evidence, case
results and PostgreSQL run and decision records with each export. Use
these original records to check a model call or source read with an unknown result, a state
update, or file save. Keep the original reservation and run ID during recovery.

See [campaign operations](compare_with_and_without_digital_twin.md) for the implemented CLI
and [scoring scope](../evaluation/check_saved_decisions.md) for the
distinction between reviewed decision labels and missing reference answers for the full task and its actions.
