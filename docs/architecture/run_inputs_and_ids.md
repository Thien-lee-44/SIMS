# Experiment Inputs and Saved Runs

To compare two runs, check their complete inputs and the settings they share.
Identify planned inputs and set their start time records the decision to
check the planned events and the fixed start time. A separate run supplies
the evidence for a comparison.

## Save and read a current run

`campaign run` runs the comparison and saves each checked attempt. The runner checks the
original reports, source reads, model and tool calls, and incident state before
saving. Each checked attempt moves into place when it finishes. Use
[`campaign run`](../run_guides/compare_with_and_without_digital_twin.md) in a
new work directory to run any cases that are still missing.

In `experiments.storage.archive`, `save_run` writes an archive and `load_saved_run`
checks it against the installed sources and records. The run settings hash
covers the effective settings for the run. The comparison hash covers the
inputs shared by compared runs. Both use RFC 8785 JSON and SHA-256. Open
older experiment backups with the code revision saved with those files.
The B1, paired, role and model checks save different records because they
keep different observations. Each run checks the case source and permissions it uses.

## 1. Scope and identity records

The [comparison rules](compare_runs.md) and [saved data rules](saved_data_formats.md)
define which inputs to keep, which fields to hash and how to write times and JSON.

Run settings record `scenario.event_sequence_identity`, `comparison_inputs_hash`
and `config_hash`. Each saved run links to its settings and repeats the settings
and comparison hashes. The identity fields carry one of these forms.

| Form | Fields |
|---|---|
| Computed | `status: "computed"`, `value`: 64 lowercase hexadecimal characters, `hash_algorithm: "sha-256"`, `json_format: "rfc8785"`, `hash_fields`: the field set listed below. No `reason` field. |
| Unavailable | `status: "unavailable"`, `value: null`, `reason`: nonblank explanation. No computed metadata fields. |

A digest is trusted only after validation and recomputation from kept immutable inputs using its registered fields and RFC 8785 encoding. Reject unsupported identity metadata or a digest mismatch; neither an arbitrary hexadecimal value nor equality of unavailable records proves equivalence. An unavailable identity remains explicit when the required input cannot be resolved; it cannot satisfy a controlled-comparison identity gate.

| Identity | `hash_fields` | Fields used to calculate the hash |
|---|---|---|
| `event_sequence_identity` | `case-event-order` | §2 |
| `comparison_inputs_hash` | `shared-run-settings` | the hash input list in the saved data guide, §4.3: `common_factors` + `scenario`, with §3's replay factor |
| `config_hash` | `run-settings` | the hash input list in the saved data guide, §4.3: `common_factors` + `scenario` + `configuration` + `configuration_specific` + `randomness`, with §3's replay factor |

The settings and comparison hashes include the event identity and leave out the
hash values themselves. The comparison hash puts the common seed policy under
`common_factors.inference.seed_policy`. If the settings supply it there, it
must match `randomness.seed_policy`. The reader allows that common field to be
left out and rejects null. The per-run hash keeps the full `randomness` record,
including the requested seed when supplied.

## 2. Data used to identify the planned events

Check the `scenario_definition` fields and the complete timeline before building the hash input. Copy the model fields before checking them, since an unchecked model copy can bypass validation. Leave out optional fields the source did not provide. The table lists the hash input fields.

| Path | Source/value |
|---|---|
| `hash_fields` | `"case-event-order"` |
| `scenario_schema_id` | The checked scenario's `schema_id` |
| `events` | Every planned event in validated array order, with the fields below |
| `events[].event_type` | Validated `event_type` |
| `events[].received_offset_ms` | Relative reception offset, unmodified |
| `events[].evidence_input` | Complete validated evidence input: `evidence_id`, `source_id`, `modality`, `observed_offset_ms`, `entity_refs`, `payload`, `raw_ref`, `processing_steps`, and `quality` only if present |

Build this hash input from the checked scenario. Keep a full checked copy of the scenario (including audit IDs) through the immutable input/archive references required by the comparison guide, §5; a digest alone cannot reconstruct the source. Review the hash fields when the shape or meaning of scenario evidence changes.

Normalize only the schema-declared `events[].evidence_input.entity_refs` set: sort by each element's JCS UTF-8 bytes and reject elements with identical JSON bytes. Keep event order, processing step order and every array inside payload/quality. Apply the shared number, identifier, Unicode and object-key rules. Keep absent/null/explicit-unknown distinctions wherever the source schema allows them; `quality: null` is rejected by the source schema, so absence must not be filled with null or an empty object.

Exclude `event_id` and `sequence`; timeline validation still requires unique event IDs, contiguous sequence numbers and valid chronology before hashing. Exclude scenario labels/data identities (`scenario_id`, `scenario_input_id`, `scenario_instance_id`, `evidence_variant`), families, split, difficulty and any answer key from the case generator. The run settings record these scenario IDs and evidence condition separately. Also exclude run/trace/incident/config/suite/batch IDs, export locations, absolute origin, wall-clock times, replay pacing, ingestion outcomes, outputs and usage.

`raw_ref` contributes its validated reference string only. This contract neither fetches raw media nor asserts the referenced bytes are immutable; any media-content identity policy needs a separate approved contract. Processing steps and quality stay source-supplied data, not interpreted authority or scoring rules.

Hash the full planned stream before ingestion. Keep repeated deliveries even if ingestion later deduplicates them, and keep the planned identity when an attempt fails/cancels after a prefix or before any delivery. Actual attempted/delivered events and outcomes remain separately traceable; a valid planned hash cannot imply successful delivery. Never replace this hash input with the records accepted by B1, a delivered prefix or a different baseline's reasoning input.

## 3. Fixed start time and checks before a run

The early run settings record uses these fields in `common_factors.replay`.

| Field | Rule |
|---|---|
| `origin_policy` | `"fixed-utc-start"`: freeze one explicit origin before the batch; share it across paired attempts and reruns/retries of each fixed configuration. |
| `replay_origin` | Explicit timezone-qualified timestamp normalized to UTC with six fractional digits. No clock/default fallback. |

The runner must use that exact instant to calculate absolute `observed_at` and `received_at` from their separate relative offsets. Preflight verifies the fixed replay fields against the actual replay environment before ingestion/inference, including timestamp representability for every offset under the existing replay rules. A missing/mismatched origin cannot be accepted as a controlled execution; keep a structured rejection and any attempt record already created under the runner's failure contract. The event identity never includes this absolute origin.

The settings and comparison hashes include the start policy and time. Changing
either value can make two runs unsuitable for comparison. The event hash uses
relative times, so a different start time alone leaves it the same.

Preflight must load the checked scenario copy selected for the run and recompute all three identities, compare underlying shared values and origin policy, apply the existing seed/repetition checks and B3/B4 role/tool/output parity, and keep missing/mismatched attempts with the existing `unverified`/`not_comparable` distinction. Hash equality is necessary, not sufficient. Configurational retries reuse fixed input identities and origin while keeping distinct `run_id` and retry lineage.

## 4. Compatibility and downstream impact

The current reader checks the named record and its fields. The archive
verifier checks indexed file hashes and links each run to its settings,
source, events and trace. Scoring checks the run and its settings before
using a saved observation. Keep original backups with the checkout that
created them. A recorded result or checksum does not establish that the
result came from a verified run.

## 5. Required implementation evidence

These are acceptance requirements for the later implementation, not checks passed by this documentation change:

- Equal validated semantic inputs produce the same identities independent of JSON property order, declared-set order, run/retry IDs and audit event IDs. Invalid sequence/event IDs are rejected before hashing, although they are outside the hash.
- Changing evidence IDs/content/source/modality/raw reference, processing steps or quality presence, either relative time, event ordering or delivery count changes the event identity when the changed scenario remains valid. Same-ID redelivery remains represented. Invalid/unsupported input is rejected with structured errors before execution.
- Payload sequences and processing steps keep order; nested timestamp-like strings are not normalized; allowed null/unknown/absent values stay distinct. Existing schema validation and input/depth limits remain enforced; no raw-reference network fetch is introduced.
- A partial/failed/cancelled attempt keeps the full planned identity while its trace states actual delivery; forged hash values or field set names and mutated fixed sources cannot pass archive/preflight verification.
- Origins representing the same UTC instant normalize equally. A changed/missing/mismatched origin fails the applicable preflight; relative event identity stays equal while config/shared identities detect drift. Reruns/retries use the fixed origin.
- A current run record round-trips through its reader. Missing fields, unrecognized kinds and incorrect hashes are checked before use.
- Existing failures, usage-availability rules, retry lineage and B3/B4 parity stay the same. Use stub providers; no actual model calls is required to verify this contract. Map controlled-comparison evidence to F7 and keep NF4 trace-linkage checks.

## 6. Check run identities

`experiments.inputs.input_hashes.verify_experiment_identities` checks case
links and recomputes the event, settings and comparison hashes. It checks
the supplied start time and that all event times fit the supported range.
This check does not deliver any reports or read a clock.

## 7. Building plan settings without running cases

`experiments.runs.prepare_evidence_batch.EvidenceRunPlan` is an in-process extension of the plan for the early runs: it keeps the planned-instance, repetition/seed schedule and prompt fields, and requires `EvidenceRunFactors` with an explicit fixed `ReplayFactor`. `build_evidence_run_settings(plan, catalog)` detaches/revalidates the plan, looks up the existing input set for each planned scenario and loads it from the checked catalog. The builder uses the named input set to make the configuration ID and rejects IDs that would match after a change of letter case. Each case is followed by its repetitions.

Selected scenario bases are detached/revalidated once per base, then each planned variant generates its complete `ScenarioDefinition`, keeping all planned deliveries. `validate_planned_replay_timestamps(factor, scenario)` validates only frozen-input timestamp representability, without claiming an actual environment was compared. The existing `verify_replay_origin` still requires and compares the actual environment origin. A factory result contains recomputed event/config/shared identities in `evidence_run_settings` records; unresolved other factors keep their original status and reason.

Building settings requires the checked catalog and selection. The runner
checks the actual environment before starting. Checking plan settings
alone does not prove that evidence was delivered or that the runs can be
compared.

Copies use the registered model and its nested fields. Subclass-only schema fields, including unset defaults or fields hidden by serializers/exclusion, reach exact-reader rejection; registered unset optional fields stay absent only when their original stored value is the exact registered static default. Original presence metadata must name stored values, and optional fields must exist in source model storage even when unset. Genuinely missing required fields keep the exact reader's structured `missing` error at the original field path. A nondefault stored value cannot be hidden by clearing its presence flag; copying never calls a default factory to fill a missing value. Class-declared `PrivateAttr` values may hold transient caches and are intentionally excluded from artifacts/hashes. Arbitrary injected private attributes or malformed presence/private/extra metadata are rejected; they do not become registered state.


## Publishing results

The experiment writer checks the files with the reader for that run before it
publishes them. It puts `final-result.json` and the checked files in place
together. The file lists the kind of run, the entry file, and the SHA-256 of
each saved member. The run reader checks that list and then applies the source,
format, and permission checks for the run. Earlier archives still use their
original reader and file list.

A checkpoint records work that can be resumed by the service that started it. A final
result records what finished, failed, or was missing when the run ended. The
final file list gives readers an integrity check. Resuming an interrupted run
still requires its checkpoint and the service that wrote it.

## 8. Starting B1 runs and reading saved archives

`experiments.runs.run_evidence_cases` checks the run settings, the complete
scenario, and the environment before it reserves IDs or sends evidence. It
checks the three hashes again before a retry. The retry records a new run
ID and links to the first attempt. The runner uses the case it checked before
starting, so later changes to the catalog cannot replace that input.

`experiments.storage.evidence_archive.save_evidence_results` saves the
complete `scenario_definition` at `sources/<config_id>.json` for every
planned setup, including those that did not run. The case files are separate
from the expected answers used for scoring.

`check_evidence_run_archive` checks the file list, file hashes, run settings,
saved case, results and retry order. It rebuilds the expected model request
from the saved case and checks it against the trace when the trace has a
request. A cancelled run may have no delivery or request to check. The archive
still contains the planned events.


## 9. Case runs for B1 and B2

The paired runner saves `raw_and_state_run_settings` and
`raw_and_state_run_record` for B1 and B2. The settings name the case, the
planned events, the model and the baseline inputs. B2 adds
`initial_state_declarations`.

`run_paired_attempt` uses the baseline to choose the input for the same
run steps. B2 adds accepted evidence to incident state through
`AddEvidenceRef` changes. The saved files keep the starting state, ordered
changes, final state reference, accepted evidence and checked SOP and
Digital Twin links. The model receives the current state and the sources
it cites. Retries keep the same trace limits.

Run `pytest tests/experiment_runs/workflows/test_single_agent_state_runs.py tests/experiment_runs/workflows/test_batch_runs_with_sources.py`
from `apps/api` to check this path with fixed test replies.


## 10. Saved runs and restart checks

The paired run file list includes the planned cases, repetitions, B1 and B2
settings, prompt, seed and retry rules and trace limits. All cells keep the
complete source. Attempts also keep their observations, original reply,
traces and the saved incident state files when applicable. The reader
rebuilds state and checks source links, usage, retry order and the complete
file list.

`FileCheckpointStore` uses separately configured app-controlled storage with append-only checkpoint records, exclusive publication and flushed/fsynced files. Resume obtains the expected plan/committed head from this service, never an archive flag or self-reported digest. A reservation commits before dispatch; an actual result, including cancellation, commits afterward. Unresolved crash reservations and corrupt/partial records block automatic dispatch. Completed, exhausted and nonretryable cells are kept. This supports process restart for one coordinator namespace, without a power-loss or hostile-storage security guarantee.

Synthetic CLI example, from `apps/api` with separate application-selected paths:

`python -m incident_platform.experiments paired-runs demo-fake --scenarios ../../scenarios --bundles ./fake-bundles --checkpoint-store ./fake-checkpoints`

Repeat the command to resume from its private checkpoint. It skips the cells it
already saved. When the batch finishes, `manifest` points to the saved
`result/manifest.json` and `checkpoint_manifest` points to the private checkpoint.
The saved result keeps the original files and adds a checked list of their
SHA-256 hashes in `final-result.json`. Use
`python -m incident_platform.experiments paired-runs verify <result-directory>`
to check the saved files. Restart still uses the checkpoint store.


### 10.1 Source-backed B2 archive companions

The archive keeps the SOP files, procedure checks, building maps and Digital Twin
results under `runs/<run_id>/state/sources/<to_state_version>/`.
The archive file list records their paths and SHA-256 checksums; it introduces no
new wire family, fields included in the hash, source policy or acceptance result. Association
files are registered evaluation/context documents. Full SOP and evidence
source bytes remain kept, including their existing representation. Earlier
registered evaluations used by an existing-item link must also belong to this
archived ordered history, rather than becoming an unsaved external ancestor.

`save_paired_archive` and `check_saved_paired_runs` accept explicit application-installed
`SourceArchiveDependencies`. SOP evaluation retention uses `SopEvaluationReader`,
separate from the registered evaluation history exposed by `SopSourceReader`. Imported
candidates are never inserted into that history. Digital Twin verification requires the
independent reader of saved context and map data, with a policy for recorded permissions through
`ContextService`; a bundle's permission claim or matching hash is not authority.
Source-bearing archives fail closed without the required services. Verification
recomputes each association at its exact preceding State and compares its accepted
delta, resulting State, source identities and complete companion inventory. Observed
source use cannot coexist with a `not_applicable` SOP and Digital Twin factor. An unresolved
factor stays unresolved; this archive slice does not resolve corpus identities or
establish controlled source-value comparability (#95).

The same explicit dependencies can be installed on `FileCheckpointStore` for
commit/restart verification and passed to `run_paired_batch` for subsequent
archive publication. They are not serialized into checkpoint receipts or
selected by bundle fields. Archive consistency grants no new dispatch or storage
authority; existing reservation and append-only checkpoint gates remain mandatory.
Runs without extra source records use the same exact reader. Automatic
State traces still check saved evidence registration separately from the verified
source-delta history; full SOP and Digital Twin operation instrumentation remains a separate gate.

This slice does not compose source tools into the runner, authenticate an imported
archive as a source of registered records, serialize in-memory acceptance/verifier results, or
write scores or `result_refs` for those replies. The CLI's dependency-free verifier therefore
cannot validate a source-bearing bundle; the app must supply independent readers.
Tests in `test_source_history_archive.py` use synthetic,
non-operational sources and permissions, not approved domain data or model runs.

### Check replies with sources

The direct B1/B2 runner can use the
reply checks.
It compares the installed rule and verifier settings with the declared run
settings before a call. The reply input includes the checked sources as
`output_context`. A different rule or verifier setting changes the run
identity. The separate reply review archive
checks these files before saving or resuming a run.

### Repeatable small run with a test model

`incident_platform.experiments.runs.simulate_case_runs` uses fixed test replies
to run B1 and B2 on a selected sample case. It records a handoff and marks
each claim check `uncertain`. Use this path to check that the system can save
and read the files described in Save and check output reviews.
Model quality and permission to act need separate evidence.

Effective selection: one agent call, no retrieval/replanning, 20,000-character output limit, 5,000 ms inference and assessor deadlines, temperature 0, 1,024 requested output tokens, no seed or automatic retry, network inference disabled and a **zero external-spend limit**. Provider measurements and cost stay unavailable when not measured; zero authorized spend is not fabricated measured cost. The full policy/assessor settings and their content-addressed identity are kept in `acceptance.json`; exact model/inference settings, prompt, replay origin and complete source definitions are kept in each config/archive. The current SopEvaluationReader is explicitly empty and separate from the registered history. No absent approval is synthesized.

From the repository root with the [project Python environment](../operations/run_sims.md) active:

```bash
export PYTHONPATH=apps/api/src
python -m incident_platform.experiments simulate-runs run \
  --scenarios scenarios --scenario-id smoke_in_room --scenario-input-id reports_with_copies \
  --variant clean --batch-id paired-check \
  --bundles /tmp/sims-paired-check/bundles --checkpoint-store /tmp/sims-paired-check/authority
```

Repeat the same command to resume. It skips cells already saved and checks the existing result using the installed source and acceptance rules. Reuse the same sources and settings. If they change, start a new batch at new paths. Choose a case from the sample set.

The returned `manifest` field gives the result path. The `checkpoint_manifest` field gives the private checkpoint path. Inspect the result parent directory with the same sources and settings:

```bash
python -m incident_platform.experiments simulate-runs inspect \
  /tmp/sims-paired-check/bundles/result \
  --scenarios scenarios --scenario-id smoke_in_room --scenario-input-id reports_with_copies \
  --variant clean --batch-id paired-check
```

The default single-instance, single-repetition B1/B2 run produces four reservation/result transitions after its root checkpoint. Prefer the returned manifest path when changing repetition count. Successful smoke shows two completed `human_handoff` attempts, no accepted recommendation, and uncertain claim checks. B1 has no State directory; B2 keeps replayable State. `provider_dispatches_this_invocation` counts only this command's fake calls. `assessment_checks_this_invocation` separately includes fresh archive/checkpoint checks and may exceed the original run's one-call count. Inspection grants no resume authority. Existing uncertain reservations and `.unaccepted` evidence remain blocked from automatic retry.

This demonstrates selected-profile wiring, validation/verifier execution, archive reproducibility and restart behavior only. B3 model-assisted verification, model-call accounting, shared-assessor comparison parity, real campaigns and quality reports remain separate acceptance work.

## 12. Role settings recorded for the run

Keep role settings fixed for both workflows defines which role settings to
save. The role setup records the five roles in order, their prompts, views
of state, allowed tools, source reading limits and trace limits. Each tool
has checked inputs, results and permissions. The tool registry hash covers
the ordered tool descriptions. B3 and B4 keep the same role resources,
reply checks and limits for comparison. Their choice of next role differs.

The run uses the `state_output` reply kind and records the reply checks and
verifier settings. The three hashes use the complete planned events,
comparison inputs and run settings described above. Prepare new settings
from the selected source data before starting a new run.

`compare_role_configs` checks source-recomputed identities and underlying pairing,
common, role-resource and initial-State values. Outcomes are `declared_match`,
`not_comparable` and `unverified`. A declaration match is deliberately not a claim
that actual source content, permissions or runtime behavior matched. B3/B4-only
comparison is enforced; general all-four runtime comparability remains separate.

`role_run_trace` links each recorded action to its exact settings. `build_checked_role_workflow` checks the installed inference limits,
registered roles/tools, source-material policy, trace limits/config reference and
independent verification-role descriptor. It freezes assessor timeout and checks
output policy, decision request and actual counts each time the context is used.
A context using SOP and Digital Twin references cannot coexist with a `not_applicable` source
factor; unresolved corpus identity remains unresolved rather than being promoted
by kept hashes.
It reuses `FixedWorkflow`, not a second orchestrator. Its installation is sealed:
application reassignment or removal of inference settings/port, policy or its limits,
assessor timeout, tools, State session, trace and callbacks is rejected. Accepted
State transitions and internal execution progress remain mutable. The final
pre-dispatch guard rechecks mutable dependency values after awaited preparation,
including port limits/provider, resource contracts and the IDs of the services that supply those sources.
The same effective installation is checked after awaited provider results and
before assessment/result publication. Final trace append checks after injected
clock/ID callbacks, before any accepted event becomes visible. Drift fails the
attempt without accepted output while keeping actual calls and prior State
progress; failure records may expose the changed observed source policy rather
than misreporting it as the fixed value. Recorder callbacks receive an immutable
saved state. Later dependency changes leave that saved state intact.
Ordinary earlier `FixedWorkflow` remains mutable. This is an app control
boundary, not protection against deliberate private-storage or code monkeypatching.

The constructor does not prove that its application-supplied State came from the
planned scenario. The separate [fixed B3 adapter](#fixed-b3-execution-records) below records those setup details.
This check does not prove that runs are comparable or score their role replies. Use the settings, sources and scoring rules for the run you are checking.

Tests: `tests/agents/test_fixed_role_settings.py`, together with the existing fixed
workflow and action-trace regression suites. Scripted responses establish runtime
and rejection behavior, not model-quality evidence.


## Fixed B3 execution records

The dedicated `role_runner.run_role_attempt` strategy invokes the shared attempt
lifecycle and actual scenario/ingestion boundary, then the fixed five-role executor.
The initial State is version zero with no evidence; automatic ingestion deltas and
role-proposed accepted deltas remain separate ordered histories. Two saved traces share run/incident/config identity and join exactly at role-entry State.
No trace prefix is synthesized and no registration is counted twice.

Exact readers in `role_records` register:

- `role_run`: B3 only; config/shared hashes, scenario/variant/repetition,
  attempt times, status/failure/retry, final State binding, usage, and paths to
  execution, role trace and ingestion trace. Seed outcomes remain per call.
- `role_run_details`: actual scenario delivery record, initial/entry/final State,
  ingestion/role deltas, registered evidence, five ordered role observations (also
  not-started roles), complete inference requests/results and tool observations,
  output contexts, exact acceptance-entry observation, and selected source reads.
- `role_run_manifest`: the complete role plan with the purpose of the role check,
  exact config/run inventories and SHA-256 file index, missing cells, checkpoint
  sequence/parent and optional unresolved reservation. `result_refs` must be empty:
  scoring integration is not implemented by this adapter.

`role_archive.verify_role_export` requires independently installed scenario and
source services. It validates exact request order/cardinality, source bytes, State
continuity, actual stage/trace semantics and usage arithmetic. Completed workflows
are reconstructed with recorded calls; no provider is invoked and no registered
application State/history is updated. This checks the saved history. It does not reassess the claims, authenticate the provider or establish comparability. Failed and
cancelled prefixes keep failure/usage observations only, never accepted content.
Counts from checking saved runs stay separate from usage in the original run. Durations and
provider measurements are kept observations, not recomputed estimates.

`RoleCheckpointStore` keeps fsynced append-only receipts outside bundles, with the
same exclusive-writer primitive as existing checkpoints. Execution commits a full
unexecuted plan, then reservation, then actual result. An uncertain reservation
blocks automatic retry. Import/inspection alone grants no resume; independent
sources and receipt chain are required after restart. Failed archive inspection
keeps original bytes under `.unaccepted`, without a receipt or resume permission.
The filesystem contract is stable app-controlled storage, not protection against
an adversary changing files concurrently or a claim of power-loss durability.

The CLI is an explicit scripted role check with no provider calls:

```sh
PYTHONPATH=apps/api/src python -m incident_platform.experiments.commands.role_runs simulate \
  --scenarios scenarios --bundles /tmp/b3-bundles --checkpoint-store /tmp/b3-authority
PYTHONPATH=apps/api/src python -m incident_platform.experiments.commands.role_runs inspect \
  /tmp/b3-bundles/checkpoint-00000002 --scenarios scenarios
```

Repeating `simulate` with the same arguments and installed checkpoint directory
checks existing records without making another model call. Its verifier reports uncertainty;
the checker uses only the configured model source. It is not B2/B3 model-quality evidence, B4,
full P3/P6 acceptance or final evaluation. Read earlier run files with the code revision that wrote them. The current [saved record guide](saved_data_formats.md) names the readers used today.
