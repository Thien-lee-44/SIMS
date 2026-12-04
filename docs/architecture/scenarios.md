# Scenario Contract

**Status:** Draft. A scenario gives each run a known sequence of events so that
tests can separate changes in evidence from changes in the runner. The
`scenario_definition` contains inputs for one executable case. The
`incident_platform.scenario` reader is independent of the runner. The expected
results are kept apart from these inputs. The approved fields and values below
share the rules in the [schema contract](saved_data_formats.md).
Modality payload meaning is defined separately from the scenario format.

## 1. Identity

| Field | Rule |
|---|---|
| `schema_id` | `scenario_definition` identifies the inputs for one case and its evidence condition. |
| `scenario_id` | Stable base-scenario identity. |
| `scenario_input_id` | Name of the input set for this scenario, such as `reports_with_copies`. |
| `scenario_instance_id` | Identity of this base scenario + evidence variant. |
| `evidence_variant` | The six SDP v1.1 evidence conditions (WP10 criterion 2): `clean`, `missing`, `delayed`, `duplicate`, `conflicting`, `stale_irrelevant`. Simultaneous incidents are combined base scenarios, not a variant. |
| `incident_families` | Set (unique, non-empty) of `fire_smoke`, `equipment_utility`; more than one marks a combined scenario. |
| `difficulty` | `simple`, `medium`, `complex` (SDP §7.2). |
| `split` | `sample` or `evaluation`. All variants of one base scenario share a split (SDP WP10 criterion 3); instances generated from one `scenario_base` (§7) inherit its split. |

Names match the run metadata of the [B1–B4 experiment contract](../architecture/compare_runs.md) §5.3 (`scenario_id`, `scenario_input_id`, `scenario_instance_id`, `evidence_variant`). Identifiers are case-sensitive and kept exactly; S0 restricts them to `[A-Za-z0-9._:-]`, starting and ending alphanumeric, at most 128 characters.

## 2. Timeline and ordering

`events` is a non-empty ordered sequence. The scenario uses one event type, `evidence_injection`, with `event_id`, `sequence`, `received_offset_ms` and `evidence_input`.

- **Delivery order is the array order.** `sequence` runs 1…n without gaps, and `received_offset_ms` (integer milliseconds from the run origin, ≥ 0) never decreases. Events delivered at the same offset are ordered by `sequence`; nothing else breaks ties.
- `event_id` is unique within the scenario.
- Offsets are relative so a runner can replay the same sequence with the same offsets (SDP WP1 criterion 5). The runner, not the scenario, chooses the absolute origin, and must record it with the run so absolute `observed_at`/`received_at` values can be reproduced (SCEN-02).

## 3. Evidence input

`evidence_input` declares what ingestion will receive. It is **EvidenceRecord-compatible but is not an EvidenceRecord**, and it does not import one. It covers every element of the research evidence record `e_i = (d_i, s_i, t_i^o, t_i^r, μ_i, x_i, q_i, φ_i)` (research report eq. 2.1): `t_i^r` comes from the delivering event, and `φ_i` is `raw_ref` plus `processing_steps`.

| Field | Rule |
|---|---|
| `evidence_id` | Fixed by the scenario, so a replay yields the same evidence IDs. |
| `source_id`, `modality` | Source identity; `modality` is `sensor`, `image` or `field_report`. |
| `observed_offset_ms` | Observation time offset; may be negative (observed before the run origin) and must not be later than the delivering event's `received_offset_ms`. |
| `entity_refs` | Set of location/entity identifiers; empty when the source supplies none. Look up supplied IDs in the saved Digital Twin map when checking context. |
| `payload` | JSON object; its content per modality is a DATA-01 decision. |
| `quality` | Optional JSON object, present only when the source supplies quality metadata; explicit `null` is rejected. |
| `raw_ref` | Required reference to the original raw data; printable ASCII without whitespace, at most 512 characters, so URI-like values fit. |
| `processing_steps` | Non-empty ordered sequence of `{operation, producer}` transformation steps. |

`observed_offset_ms` and the event's `received_offset_ms` are separate facts; each comes from its own source field. Received time sits on the event because one evidence item can be delivered more than once.

Ingestion, not the scenario, assigns the remaining EvidenceRecord fields named in SDP §4.2: the incident ID, the validity/processing status, and the absolute timestamps (run origin + offsets). Assigning the incident in the scenario would decide the evidence-association task in advance.

A scenario may carry evidence that is semantically wrong (for example a faulty reading in `payload`), but not evidence that breaks the structural rules above, such as observation after reception. Ingestion handling of structurally invalid records is tested with DATA-02 fixtures, not scenarios.

**Evidence identity across events:**

- same `evidence_id`, identical `evidence_input` → re-delivery; ingestion must keep one saved record (DATA-02 idempotency);
- same `evidence_id`, different `evidence_input` → rejected (`EVIDENCE_ID_CONFLICT`);
- different `evidence_id`, identical content → allowed; a duplicate alert the reasoning layer must handle.

"Identical" compares values as the saved data guide, §4.2 JSON comparison does: object key order and the order of the `entity_refs` set do not matter, numbers compare by value (`1` equals `1.0`, `-0.0` equals `0`), `true` is not `1`, and strings are not Unicode-normalized.

Validated scenarios are deeply immutable: `payload` and `quality` become read-only mappings with arrays as tuples, and dumps return new copies that can be changed, so a consumer cannot alter evidence after validation. Validated scenarios can still be copied and pickled. `payload` and `quality` are depth-checked at their position in the document (container level 5), so the 64-level limit of §5 applies identically to Python-built and loaded scenarios: every scenario that validates can be dumped and loaded again.

## 4. Keep reference answers outside the run

A scenario contains no expected outcomes, incident membership of evidence, or per-event degradation labels. These belong to the separate reference answer files, and reference answers are never agent input. Unknown fields are rejected, not ignored, so reference answers cannot leak into scenario inputs.

Information about a run falls into three layers with separate checks:

| Layer | Data | Used by |
|---|---|---|
| Evidence content | `evidence_input`: source, modality, observed offset, entity refs, payload, quality, `raw_ref`, processing steps | Ingestion; reasoning under the agent policy, always as untrusted data, never as instructions |
| Transport and audit metadata | `run_id`, `scenario_id`, `scenario_input_id`, `event_id`, `sequence`, `observed_at`, `received_at` | Ingestion, traces and audit; not reasoning input |
| Experiment and test labels | `evidence_variant`, `scenario_instance_id` (it embeds the condition), `difficulty`, `split`, `incident_families`, expected evidence changes (§7), reference answers | Runner and evaluation only; never passed to ingestion or reasoning, since a label such as `conflicting` would reveal the answer |

The guarantee is that experiment labels are never passed on. The evidence itself may still let a consumer infer a condition (for example, seeing the same evidence twice); claims about that inference require an explicitly approved metric. The #91 metric extension in §12 measures quality/sensitivity under an added copy, not duplicate recognition.

A `scenario_definition` read by itself is not checked against its variant label. Instances generated from a `scenario_base` (§7) match their label by construction; no committed document defines thresholds (for example how late is "delayed") to check a hand-written instance.

## 5. Rejection results

Every rejection is machine-readable:

- envelope: the saved data guide, §2.3 codes;
- JSON decoding: `DUPLICATE_JSON_KEY`, `NON_FINITE_NUMBER`, `UNSAFE_INTEGER` (also for integer tokens too long to convert, and for finite numbers in decimal or exponent form beyond ±(2^53−1), such as `9007199254740993.0` or `1e20`, which are integer-valued and already rounded; payloads built in Python are checked the same way), `INVALID_UNICODE` (lone surrogates), `JSON_TOO_DEEP` (more than 64 nested arrays or objects; primitive leaves do not count; checked before decoding), `INVALID_JSON` (syntax, input that is not UTF-8, or a byte order mark: RFC 8259 §8.1, I-JSON RFC 7493 §2.1);
- field and timeline: a list of `{code, loc, message}`. Timeline codes are `SEQUENCE_NOT_CONTIGUOUS`, `DUPLICATE_EVENT_ID`, `EVENTS_OUT_OF_ORDER`, `OBSERVED_AFTER_RECEIVED` and `EVIDENCE_ID_CONFLICT`. Other codes are `DUPLICATE_SET_ELEMENT`, `NULL_NOT_ALLOWED`, `INVALID_JSON_VALUE`, `NOT_AN_OBJECT`, and the Pydantic error types for shape errors.

`dump_scenario` writes only what the reader accepts: it validates the instance again from a detached Python-mode dump (envelope included) before the JSON-mode dump, because `model_copy(update=...)` and `model_construct()` skip validation and `model_validate()` trusts an existing instance. A bypassed instance, such as one with an empty timeline or a non-finite nested payload, raises the same structured errors as reading; one that cannot be serialized (a payload that contains itself) is `INVALID_JSON_VALUE`.

## 6. What the scenario reader leaves to other parts

- Sections 9–11 cover how to load, play back, and record a run. The reader
  checks the scenario before any of those steps.
- The [experiment records contract](run_inputs_and_ids.md) defines
  how the run plan identifies its ordered list of events. The scenario
  reader computes no event hash.
- Reference answers, the expected results used for scoring, stays outside scenario inputs.
- The [evidence adapter](evidence_records.md#5-delivery-and-storage)
  keeps source and quality fields when it delivers a record. Using a partial
  `evidence_record` would drop those fields. Use `evidence_with_source`.

## 7. Evidence conditions (S1)

A `scenario_base` holds the case identity, the original event list, extra evidence for some conditions and one rule for each condition. `generate_variant(base, condition)` applies the rule and returns a `scenario_definition`. The same base data and condition give the same events.

**Generated instance.** It keeps the base `scenario_id`, `scenario_input_id`, families, difficulty and split; `scenario_instance_id` is `{scenario_id}.{condition}` and `evidence_variant` is the condition. Every delivered `evidence_input` is copied unchanged from the timeline or the reserve, so evidence content, `raw_ref` and processing steps stay the same and no fact is invented. Each instance must satisfy §1–§3.

**Generated IDs.** Every generated ID is an authored ID plus a suffix, never truncated or hashed: `scenario_instance_id` = `{scenario_id}.{condition}` and a re-delivery event = `{event_id}.repeat_{n}`. The base is checked so every generated ID fits the 128-character identifier limit: `scenario_id` may have at most 111 characters (room for `.stale_irrelevant`), and a re-delivered event's `event_id` must leave room for its largest `.repeat_{n}`. Authored event IDs may not end in `.repeat_<digits>`, so a generated ID can never collide with an authored one.

| Condition | Rule | Effect | What the test checks |
|---|---|---|---|
| `clean` | `{}`: no operation | The authored timeline. It may not deliver an evidence ID twice (`CLEAN_REDELIVERY`). | — |
| `missing` | `leave_out`: set of timeline evidence IDs | Every delivery of those IDs is removed; nothing replaces them. | IDs of reports left out |
| `delayed` | `delay`: `{evidence_id, delay_ms ≥ 1}` per timeline evidence | `received_offset_ms` grows by `delay_ms`; `observed_offset_ms` is unchanged. | evidence ID and delay |
| `duplicate` | `redeliver`: `{evidence_id, after_ms ≥ 0}`, repeatable | Identical evidence input delivered again at original reception + `after_ms`, as event `{original_event_id}.repeat_{n}`; n counts each evidence's re-deliveries from 1 in arrival order (ties in rule order). Keeps the original evidence ID. See §12 for reports with a separate copy. | generated event ID and evidence ID |
| `conflicting` | `inject`: `{event_id, evidence_id, received_offset_ms, conflicts_with}` | A reserve evidence is delivered; `conflicts_with` names evidence delivered in the same instance. | unresolved conflicts |
| `stale_irrelevant` | `inject`: `{event_id, evidence_id, received_offset_ms, flag}` with `flag` `stale` or `irrelevant` | A reserve evidence is delivered. | flagged evidence |

**Ordering after a rule.** The authored timeline must already satisfy §2 as written (it is checked before generation, so gaps or misordering are reported, never renumbered away). Generated events are sorted by `received_offset_ms`. At equal offsets, timeline events come first in their clean `sequence`, then rule-generated events in rule order. `sequence` is then renumbered 1…n. Timeline `event_id`s never change.

**Expected evidence changes.** The generator keeps missing IDs, delays, repeat deliveries and conflict details in `ExpectedEvidenceChanges` for tests. Intake and agents receive the evidence stream. Rules leave conflicts open, and the separate reference answers can account for later reports.

**Base rejection.** The authored timeline is checked with the §5 timeline codes at `events`; generated-instance violations are reported under `variants.<condition>.generated`. Additional codes:

- `CLEAN_REDELIVERY` — the clean timeline delivers an evidence ID twice;
- `RESERVE_SHADOWS_TIMELINE` — a reserve evidence reuses a timeline evidence ID;
- `DUPLICATE_RESERVE_EVIDENCE` — two reserve evidence share an ID;
- `UNKNOWN_EVIDENCE_REF` — a rule names evidence it may not use (`omit`/`delay`/`redeliver` → timeline; `inject` → reserve; `conflicts_with` → delivered in the conflicting instance);
- `DUPLICATE_RULE_TARGET` — the same evidence is delayed or injected twice within one condition;
- `SELF_CONFLICT` — an injected evidence conflicts with itself;
- `UNUSED_RESERVE_EVIDENCE` — a reserve evidence is injected by no condition;
- `GENERATED_ID_TOO_LONG` — `scenario_id` or a re-delivered `event_id` leaves no room to add the suffix;
- `RESERVED_ID_SUFFIX` — an authored event ID ends in `.repeat_<digits>`.

A reserve evidence may serve more than one condition. What makes a reserve record conflicting, stale or irrelevant is authored content, not computed: no committed document defines staleness thresholds or relevance rules.

## 8. Seed catalog (#32)

Each file under `scenarios/` holds one `scenario_base`. The families are
`fire` and `equipment`. The catalog checks the case ID and report set against
the path `<family>/<scenario_id>/<scenario_input_id>.json`. The eight sources
linked to the case reviews have their paths listed in the catalog. Each
combination of case ID and report set can appear once. Tests check the
content hash of each file.

**Validation before execution.** `load_seed_catalog(root)` validates every file and raises one `SeedCatalogError` listing every problem, sorted by catalog-relative path and then code; a runner must call it before executing any scenario. On success it returns a `ValidatedCatalog`: a read-only list of the seeds in path order that only `load_seed_catalog` can create (direct construction and subclassing raise `TypeError`; it cannot be pickled, since unpickling would rebuild it without validation). Consumers that need a validated catalog, such as `coverage_matrix`, take this type rather than any collection of seeds and check it at runtime (`TypeError` otherwise, since annotations are not enforced), so a hand-built collection cannot pass as validated. A later failed load raises and leaves catalogs already in use unchanged. This guards against mistakes, not against code that deliberately reaches into private names. Problem paths never contain host paths (`.` is the root). Symbolic links and junctions are never followed or read, including a catalog root that is itself a link (reported at `.`), so a catalog cannot pull in files from outside its root. An unreadable file or directory is an operational failure and raises `OSError`, kept apart from invalid content. For authors: `python -m incident_platform.scenario.validate scenarios --case-set extended-cases`, which prints an ASCII-escaped JSON report (exit 0 valid, 1 invalid, 2 usage, 3 unreadable catalog with `CATALOG_IO_ERROR` and the exception type only) including the coverage matrix and uncovered cells. The backend test suite validates the committed tree, so CI rejects an invalid seed.

| Code | Meaning |
|---|---|
| `CATALOG_ROOT_NOT_FOUND` | The catalog root is not a directory (reported at path `.`); a wrong path is never treated as an empty catalog. |
| `INVALID_ARTIFACT` | The file is not a valid `scenario_base`; `detail` holds the JSON, envelope or §5/§7 rejection. |
| `PATH_IDENTITY_MISMATCH` | The path does not match the scenario ID and input set in the file. |
| `DUPLICATE_SCENARIO_FILE` | Both the recorded path and the new file name supply the same scenario and input set. |
| `UNKNOWN_FAMILY_DIRECTORY` | The top-level directory is not `fire` or `equipment`. |
| `FAMILY_DIRECTORY_MISMATCH` | The directory's family is not among the base's `incident_families`. |
| `SCENARIO_ID_IN_SEVERAL_FAMILIES` | One `scenario_id` appears under more than one family directory. |
| `UNEXPECTED_FILE` | A file other than `*.json`, or not a regular file such as a named pipe (`.gitkeep` is ignored). |
| `SYMLINK_NOT_ALLOWED` | A symbolic link or junction, to a file or directory, inside or outside the root; it is neither followed nor read. |

**Coverage matrix.** `coverage_matrix(catalog)` maps each of the 12 cells (2 families × 6 conditions) to the generated instance IDs; an empty cell is uncovered. The committed seeds cover all 12 cells: `fire/smoke_in_room/sensor_and_staff_reports.json` (smoke in a room; smoke and heat detectors, a camera and a guard report) and `equipment/air_handler_fan_fault/sensor_and_staff_reports.json` (air-handling unit fan fault heating a server room). The explicit expected outcome of every cell (delivery order and expected changes) is asserted in the backend tests.

The initial cases use `split: sample` and `difficulty: simple` for contract and integration testing, not the SDP evaluation corpus. Keep the case input ID with the saved entity IDs and payload fields. Assign a new input ID if those fields change. The 24 base scenarios × 6 conditions = 144 instances and their reference answer packages remain EVAL-01 to EVAL-03 work.

The two initial scenarios cover the twelve family and condition combinations. For project acceptance, the issued Software Development Plan also calls for at least 40 positive and negative schema cases and at least four executable sample scenarios. Count authored scenarios separately from their generated evidence conditions. See [the extended case set](#13-extended-case-set) and the case split check.

## 9. Loading a run (SCEN-02A, #36)

`load_scenario_run(root, scenario_id, scenario_input_id, evidence_variant)` loads one run. It takes the request as strings from run configuration and:

1. rejects an unknown condition (`UNKNOWN_EVIDENCE_VARIANT`, case-sensitive);
2. validates the **whole** seed catalog (§8), so any invalid file stops every run;
3. finds the named input set from `scenario_id` and `scenario_input_id`. For a missing input set, `SCENARIO_NOT_FOUND` lists the available input set IDs;
4. generates the instance (§7) and returns it fully built.

Validating the catalog dominates this cost and grows with seeds × runs: every base generates and checks all six conditions (§7), so with the planned 24 bases one load does 144 generations to return one instance, and 144 runs would repeat them 144 times. A batch therefore validates the catalog once with `load_seed_catalog(root)` and selects each run from the returned `ValidatedCatalog` (§8) with `select_scenario_run(catalog, scenario_id, scenario_input_id, evidence_variant)`, which applies steps 1, 3 and 4 by exact lookup and reads no file. Anything other than a `ValidatedCatalog`, such as a tuple or list of seeds, raises `TypeError`, so the guarantee is unchanged: no run starts from a catalog that was not validated as a whole. A non-string `scenario_id` or `scenario_input_id` passed directly is a programming error (`TypeError` naming the fields); requests from run configuration go through `run_scenario`, which records them as `INVALID_RUN_REQUEST` (§11). The catalog's lookup index is a read-only view, so it cannot drift from its seeds. A batch that reuses a catalog runs exactly the content validated at its start; files added later (a new `scenario_input_id`, §8) are seen only by a new load.

Nothing is returned until all checks pass, and the event stream is a materialized tuple, not a lazy iterator, so no event can be delivered from an invalid scenario.

The result has two parts:

- `context` — `scenario_id`, `scenario_input_id`, `scenario_instance_id`, `evidence_variant` (the RunRecord names of the B1–B4 contract §5.3) and `source_path` (catalog-relative path of the base). Serialize it with `to_dict()`; the object itself is not JSON. It is run metadata for records and traces: because it names the evidence condition (also inside `scenario_instance_id`), it must never become reasoning input (§4);
- `events` — the instance events in delivery order (`sequence` 1…n, non-decreasing `received_offset_ms`); events at equal offsets follow the §7 tie-break). A scenario can have several named input sets. Each request chooses one.

The loader keeps expected changes for tests and returns only the event list and run context. The loader injects nothing: scheduling and injection through the Data API are SCEN-02B (#37). `event_sequence_identity` (B1–B4 contract §5.2) is not computed yet; it needs the saved data guide, §4 JSON writer.

## 10. Timeline replay (SCEN-02B, #37 — scheduler part)

`replay(loaded, receiver, config, *, run_id, sleep, control)` delivers the
loaded run (§9) to an `EvidenceSender`. The scheduler does not write state.
`EvidenceIngestionService` accepts those deliveries in-process. The private
HTTP adapter follows the [evidence API contract](evidence_records.md#52-private-scenario-api).

**Configuration.** `ReplayConfig(run_origin, speed)`: `run_origin` is a timezone-aware datetime, normalized to UTC and recorded in the result; `speed` is a positive finite factor (1.0 real time, 10.0 ten times faster) or `"unpaced"` (no waiting). Before the first delivery a `ReplayPreflightError` rejects: a naive origin (`NAIVE_RUN_ORIGIN`); a speed that is not positive and finite as a float (including an integer beyond the float range, such as `10**400`) or that makes any wait infinite (`INVALID_REPLAY_SPEED`); and an empty stream or one breaking §2 (`INVALID_EVENT_STREAM`, with the violations, e.g. `EMPTY_EVENT_STREAM`), since a hand-built stream has not passed the loader. For the same reason every event's full schema is validated again from a fresh Python-mode dump (`model_copy(update=...)` and `model_construct()` skip validation, `model_validate()` trusts an existing instance, and a JSON-mode dump would first turn bytes or a datetime into a string that could pass), attributes outside the schema at any level, including models held in a list where the schema declares a tuple, are `extra_forbidden`, and the replay uses those revalidated events; an element that is not an event, or an event that cannot be serialized (for example a payload that contains itself), is `NOT_AN_EVENT` without the raw exception message, and a `run_origin` that is not a `datetime` is `INVALID_RUN_ORIGIN`. The run context is checked the same way (`INVALID_RUN_CONTEXT`), since its identity is copied into every submission and the run record: it must be a `ScenarioRunContext` with well-formed IDs and a known condition (`NOT_A_RUN_CONTEXT` otherwise), its `scenario_instance_id` must be `{scenario_id}.{condition}`, and its `source_path` must be the recorded path `<family>/<scenario_id>/<scenario_input_id>.json` (`CONTEXT_MISMATCH`), so it can carry neither another condition's label nor a host path. This proves the context is structurally consistent, not that it names a real seed or the right family directory: authenticity against the catalog comes from obtaining the run through the loader (§9), as `run_scenario` always does; replay does not reload the catalog. Pacing has no maximum value: a very slow but finite speed is honoured, and such a run is ended by cancelling its task.

**Delivery order and times.** Delivery order is the loaded stream's order (§2, §7 tie-break). Before the first delivery, every submission is built with `observed_at = run_origin + observed_offset_ms` and `received_at = run_origin + received_offset_ms`, in the saved data guide, §4.2 UTC microsecond form; an origin whose UTC instant, or an offset that, leaves the datetime range raises `TIMESTAMP_OUT_OF_RANGE` with nothing delivered (years are always written with four digits). Speed only scales the wait before each event (`gap_ms / 1000 / speed`, none between tied events), so every speed produces identical submissions. Pacing drift from processing time never changes the declared times.

**Duration and event-loop use.** A paced replay lasts as long as its timeline at the chosen speed: the clean seed timelines end at 120 000 ms (fire) and 420 000 ms (equipment), so 2 and 7 minutes at speed 1.0. That is the intended simulation, not processing cost. Consequences: a caller serving runs over HTTP cannot hold one request open for a whole run and would return before the run ends (for example with the run ID, reporting progress separately), which is API design work, not implemented here; and processing cost is measured with `"unpaced"`, kept apart from paced measurements, which mostly measure the declared waits. An event with no wait before it (unpaced, or tied with the previous event) yields to the event loop once before delivery, so a receiver that never awaits does not hold the loop for the whole stream and other runs, a stop request and cancellation still get through.

**Pacing is relative.** The wait before an event starts when the previous submission returns, so ingestion time adds to the run's wall-clock duration: a run drifts behind its timeline when ingestion is slow, while the declared `observed_at`/`received_at` never change. Scheduling against absolute deadlines from the run start (catching up after a slow submission, still one submission at a time) would change observable timing and is an open decision, not implemented. Submissions are never sent concurrently to catch up, since order and duplicate outcomes depend on it.

**Preparation cost.** The replay preflight runs on the event loop; `run_scenario` loads or selects the run, including generating the instance, in a worker thread (§11). Measured on the test machine with synthetic streams: about 50 ms to generate one instance and 160 ms of preflight for 1 000 events, and about 0.6 s and 0.75 s for 5 000 events; the seeds have 4 events. Moving the preflight off the event loop is deferred until scenarios of that size exist; until then a per-run event limit at run admission (API work, §11) limits it.

**Submission** (`EvidenceSubmission`): `run_id`, `scenario_id`, `scenario_input_id`, `event_id`, `sequence`, `observed_at`, `received_at`, `evidence_input`; evidence content and transport metadata only (§4): no expected answers, `evidence_variant` or `scenario_instance_id` (which embeds the condition), so the condition label is never passed downstream. Downstream may still infer a condition from the evidence itself, which is what is being evaluated. **Requirement for DATA-02:** the scenario channel supplies `received_at`; ingestion must keep it instead of using the time when it reads it, or replays stop being reproducible (SDP §4.2 describes this demo/benchmark timeline input). The adapter also sets the submission deadline: replay awaits `submit()` without a second timeout and never interrupts a submission in progress (its write may already be committed), so a hanging downstream stalls the run until the adapter's deadline returns a structured result or raises (recorded as a `submission` failure). A submission whose outcome is unknown after a timeout is checked by evidence ID under the ingestion idempotency rules, never blindly retried.

**Outcomes.** The receiver returns a `SubmissionResult` per event: status `accepted`, `duplicate` or `rejected`, and `detail`, a JSON object of codes and structured fields only (no exception messages, credentials or internal paths, since it is exported). Replay checks each result (a `SubmissionResult` whose status is one of the three strings and whose `detail` is a `dict` that serializes as JSON) and records a copy of its detail, so a receiver that later changes the dict it returned cannot alter the record; a result that breaks this contract ends the run as a `submission` failure with error type `InvalidSubmissionResult` (that event was delivered, but its outcome is unusable). The run records each outcome and continues, since conditions deliberately carry duplicate or faulty evidence: `completed` means every event was dispatched and answered with a valid result, not that every event was accepted. Any exception from the receiver, or from the wait before an event, ends the run with status `failed`, keeping the outcomes so far, the event concerned, the failed `operation` (`submission`, or `pacing` when the event was not delivered) and the exception type. The exception message is not kept, because driver or HTTP messages can carry credentials and results are exported; expected failures belong in a `rejected` result with structured detail. Cancellation propagates.

**Stop control.** An optional `ReplayControl` accepts `request_stop()`. The stop takes effect before the next event, including during a wait, never in the middle of a submission; the run ends as `cancelled` with the outcomes delivered so far. A failing wait inside the control is raised, not ignored, so the run ends as a `pacing` failure and the next event is not delivered; the control's helper tasks are cancelled and awaited before the wait returns. Stopping is cooperative: a stop from another task lands when the replay yields to the event loop, which it does before every event (during the wait, or once when there is none), so an unpaced run with a receiver that never awaits still stops before its next event.

## 11. Run records (SCEN-02C, #38 — runner part)

`run_scenario(catalog, request, receiver, config, ...)` loads (§9) and replays (§10) one run. `catalog` is a catalog root, validated for this run, or the `ValidatedCatalog` of one `load_seed_catalog` call shared by the runs of a batch (§8, §9); loading or selecting, including generating the instance, runs in a worker thread. Any other type, including a tuple or list of seeds, is a `load_rejected` record with `INVALID_CATALOG_SOURCE`. The worker thread keeps the event loop responsive; it does not reduce CPU work, so concurrent runs should share a checked catalog. Cancelling a run before preparation starts prepares nothing, including when its preparation is already queued behind busy workers (the queued job is cancelled and never runs); cancelling it during preparation stops waiting for the worker, which may finish later. The runner discards its result; cancelling it after preparation, before the first event, delivers nothing. Threads are not killed: repeated start-and-cancel of heavy runs is limited by run admission limits (below), not by the runner. It always returns a `ScenarioRunRecord`, including when the request or catalog is rejected. Run IDs (UUID4 by default), the wall clock and the monotonic clock can use fixed values in tests. Task cancellation still propagates without a record; use the stop control for a recorded stop.

| Field | Content |
|---|---|
| `run_id` | Unique per attempt (UUID4 by default); also carried by every submission, so each ingested record traces to its run. It must be a `StableId`, the identifier shape the DATA-02 boundary expects: an injected `new_run_id` returning a non-string raises `TypeError`, and one returning a string outside that shape (for example empty) raises `ValueError`, before anything is loaded. The injected source is responsible for keeping uniqueness across separate execution attempts; deliberately returning the same ID from two `run_scenario` calls is outside the supported contract, even though tests can supply fixed values. Like a naive injected clock, malformed ID output is a programming error, not a recorded run. |
| `scenario_id`, `scenario_input_id`, `evidence_variant` | As requested (echoed even when loading fails). `RunRequest` is a dataclass whose types are not enforced, so a non-string value is rejected before loading (`load_rejected` with `INVALID_RUN_REQUEST` and the offending field types) and recorded by type, e.g. `<object>`. |
| `scenario_instance_id`, `source_path`, `planned_event_count` | From the loaded scenario; `null` when it never loaded (`failure_class` says why). |
| `run_origin`, `replay_speed`, `stop_requested` | Replay configuration and controls, recorded for audit: `run_origin` in UTC, or as given when it is naive or has no UTC instant, or by type (e.g. `<NoneType>`) when it is not a `datetime` (preflight then rejects it); huge integer speeds by sign and size. `stop_requested` is true if a stop arrived before the record was written, even after the last event; `execution_status` says whether it cut the run short. |
| `started_at`, `finished_at` | Wall-clock UTC in the shared UTC timestamp format. |
| `duration_ms` | Measured with a monotonic clock. |
| `execution_status` | `completed`, `failed` or `cancelled` (B1–B4 contract §5.3 values). |
| `outcomes` | Per delivered event: `accepted`, `duplicate` or `rejected` with structured detail. |
| `failure_class`, `failure_details` | Set exactly when `failed` or `cancelled` (§5.3): `load_rejected` (request or catalog rejection, structured), `load_error` (catalog unreadable; exception type only), `preflight_rejected` (replay configuration or stream, structured), `pacing_error` (the wait before an event failed, with or without a stop control; that event was not delivered; event and exception type), `ingestion_error` (event and exception type) or `stopped` (`delivered_event_count`). |

Every record, including failed and cancelled ones, exports as JSON. Field names follow RunRecord (B1–B4 contract §5.3) where they overlap. The record is in memory and exportable (`to_dict`); it is not yet a persisted `run_record` artifact, whose schema, config hash, trace and incident links belong to WP9 (TRACE/REPRO). The 12-cell smoke suite runs against an in-memory reference receiver that keeps one saved record per evidence ID; #38 closes only after the same suite passes through the DATA-02 service/API (#35, #37).

**DATA-02 identity scope.** Concurrent runs are isolated by the runner (separate order, `run_id`, stop control), and DATA-02 scopes evidence registration by `(run_id, evidence_id)`. The run ID remains separate delivery metadata and is never folded into the evidence ID. Independent runs of the same scenario therefore do not claim each other's evidence on a shared service, while re-delivery within one run still produces duplicate/conflict outcomes. Boundary tests cover same- and different-origin independent runs, concurrent runs on one shared service and re-delivery within a run. One run's stop not affecting another and a retried failed run leaving no partial state remain runner/orchestration acceptance cases.

**Acceptance gates for DATA-02 and agent integration.** These trust boundaries lie outside the scenario modules, which execute no SQL, shell command or model prompt. They must become acceptance tests where the boundary is implemented, not additions to the scenario contract:

- *Evidence is data, not instructions.* Payload text (field reports, OCR, captions, tool output) stays untrusted evidence: it must not change system instructions, tool permissions, SOP policy or output validation, and must not supply roles, tool calls or trusted context. It is not removed from scenarios, since it may be the evidence under analysis.
- *`raw_ref` resolution.* `raw_ref` is only syntax-checked here (§3), so values such as `file://…` or `http://127.0.0.1/…` are well formed. An approved resolver must map references within a controlled namespace and check authorization, tenant scope, size and type when resolving; a `raw_ref` must never go straight to an HTTP client, filesystem API or shell.
- *Source authenticity and timestamps.* `source_id` and producers listed in the processing steps are authored claims, not authenticated identities. Only the trusted scenario/replay channel may supply `received_at` (§10); ordinary evidence ingestion must not let callers set reception times or impersonate sensors and producers.
- *Isolation and idempotency.* Enforce the run-scoped evidence identity rule above, define tenant isolation, and read back the report after a timeout to check whether ingestion saved it.
- *Structured results.* The reply's `detail` must carry codes and structured fields only, never exception messages, credentials or internal paths (§10).
- *Resource limits.* Nesting has a 64-level limit, and the opt-in trusted evidence endpoint enforces the approved 1 MiB request-body limit before decoding. Other untrusted artifacts still need file size, event count and run concurrency limits, with negative integration tests at their API boundaries. Run admission, not the scheduler, enforces active and queued runs, events per run, artifact/result bytes and scheduled duration (replay accepts any finite positive speed, so a very slow run is valid for the scheduler but must be refused or bounded at admission). Limits belong at boundaries, not in domain models.
- *Input identity.* A `ValidatedCatalog` is a checked copy kept in memory; the CI digest pin protects only committed seed versions. Before B1–B4 evaluation, run metadata must carry the content identity of the exact scenario input (`event_sequence_identity`, B1–B4 contract §5.2, computed with the saved data guide, §4 JSON writer, not a new hash format), so that the same `scenario_id` and `scenario_input_id` with different content is detected as drift within a controlled comparison batch.
- *Durable run lifecycle.* A user-facing caller creates a persisted run record, returns the `run_id` at once and executes the replay in a worker that reports progress, so no request waits for a whole paced run (§10). After a crash, recovery reads the submissions that ingestion already confirmed, and a run whose saved submissions cannot be confirmed is marked as such. Reads of outcomes have page or size limits; the stored record stays complete for audit. Persistence belongs to WP9.

## 12. Reports with a separate copy

### 12.1 Generating a case with a copy

The duplicate rule selects one of two actions. A `redeliver` rule sends the
original report again under the same evidence ID. An `inject` rule sends a
copy from the extra evidence list under a different ID. Both use the same
timeline checks and keep the other evidence conditions.

| Nested duplicate-rule field | Meaning |
| --- | --- |
| `inject` | Exactly one operation that sends a copy. |
| `inject[].event_id` | Authored event ID, unique against the clean timeline and subject to existing identifier rules |
| `inject[].evidence_id` | The distinct copy ID, resolving to exactly one authored reserve `EvidenceInput` |
| `inject[].received_offset_ms` | Reception offset of that copy, subject to existing observation/reception and timeline rules |
| `inject[].duplicates_evidence_id` | Original evidence ID, resolving to one clean-timeline input |

Validate both inputs under the existing EvidenceInput contract, remove only `evidence_id` for the equality comparison, then apply the value comparison rules in §3. All remaining fields must match, including `source_id`, modality, `observed_offset_ms`, entity refs, payload, `raw_ref`, ordered processing steps, and optional `quality` presence/content. Do not infer a copy from similar text, generate its content at runtime, fill missing quality, change the processing steps or calculate the observation time from the new reception. The distinct ID is also unique against other reserve/timeline inputs. Invalid references, nonidentical copies or a duplicate-rule operation count other than one are rejected before generation.

Other conditions cannot use that copy (`DUPLICATE_COPY_REUSED`). Copies with different report content fail with `NON_IDENTICAL_DUPLICATE`. The generated event carries the extra input unchanged. The link between the two reports stays in the base rules and expected answers. The run receives each report as an event with a distinct evidence ID.

### 12.2 Approved cases for the standard set

The approved source files contain a copy with a distinct evidence ID. These
are the original reports and the copies used in the standard set.

| Base | Original ID / reception | Copy ID / reception |
| --- | --- | --- |
| `smoke_in_room` | `ev-sd-201-alarm` / 2,000 ms | `copy_of_room_smoke_alarm` / 3,000 ms |
| `air_handler_fan_fault` | `ev-ahu-3-fan-fault` / 1,000 ms | `copy_of_fan_fault_report` / 61,000 ms |

The duplicate condition delivers the copy from the reserved evidence list.
The sensor and staff report sets test another behavior. They deliver the
same evidence again so the system can check repeat submissions.

### 12.3 Choose input sets

Select one report set for each case before calculating coverage, loading
expected answers or preparing a run. Plans and results record the exact
case ID and report set. The catalog verifies all files before a command
selects its subset.

`select_scenario_inputs(catalog, selections)` takes exact
`(scenario_id, scenario_input_id)` pairs. Use `--select <scenario-id>=<report-set>`
for the same choice in the validation command. The command reports an error
if a selected file is missing or if two report sets name the same case.
The coverage check requires the same choice to count each case once.

The run hashes the event order, IDs and delivery times from the selected
file. This keeps the settings and results tied to the evidence delivered
in that run.

Later implementation must demonstrate repeatable generation for the repeat and copy rules, exact-copy acceptance and mutated-field rejection (including absent versus present quality), the approved counts/IDs/offsets, one-revision selection without coverage inflation, unchanged earlier digests, and keep reference answers out of runtime inputs. Actual-ID citations remain subject to the output validator; equivalence-aware grounding is defined only in the [scoring rules for sample cases](../evaluation/score_with_expected_answers.md#give-copied-evidence-the-same-citation-credit). Claims are limited to measured quality/sensitivity when adding the copy; this design does not prove duplicate recognition or whether the app counts the same evidence twice.

## 13. Extended case set

The extended case set combines the two standard cases with six additional scenario sources. It contains eight sample cases and 48 generated instances, not 48 base scenarios and not a held-out EVAL corpus. Each family has two simple, one medium and one complex base. Difficulty is an authored review classification, not a measured model capability result; independent content/difficulty review remains required.

| New source | Difficulty | Synthetic incident scope |
|---|---|---|
| [Smoke near the power panel](../../scenarios/fire/smoke_near_power_panel/reports_with_copies.json) | simple | Smoke reported near `power-panel-3` in room 302. Electrical safety is unknown |
| [Smoke in the corridor](../../scenarios/fire/smoke_in_corridor/reports_with_copies.json) | medium | Smoke in the east corridor on floor 2, people in room 202 next to it and unknown ventilation status |
| [Smoke in several areas](../../scenarios/fire/smoke_in_several_areas/reports_with_copies.json) | complex | Smoke reports from rooms 201 and 501, room 502 occupancy and an explicitly ambiguous sensor location |
| [Backup power fault](../../scenarios/equipment/backup_power_fault/reports_with_copies.json) | simple | UPS3 abnormality in room 302 and unverified service impact |
| [Weak cooling](../../scenarios/equipment/weak_cooling/reports_with_copies.json) | medium | AHU3 cooling reports plus missing airflow/controller information; no invented safety threshold |
| [Power and cooling faults](../../scenarios/equipment/power_and_cooling_faults/reports_with_copies.json) | complex | Concurrent panel/UPS/AHU reports and remote AHU5 context, without asserting shared causation |

These cases use written sample reports of smoke, equipment faults and other
observations. The [sample campus map](../../digital_twin/seed/campus_buildings.json)
holds the named locations and keeps both possible locations of
`sensor_with_two_locations`. The source profile checks the exact scenario,
map and procedure files used.

The fire and equipment procedure intake steps read the report fields they
declare. Other report text remains evidence for the operator to check.

Each new base explicitly authors all six registered conditions. Clean timelines contain three/four/six observations by difficulty; missing removes the last context report, delayed defers the corroborating report by 180 seconds without changing its observation time, duplicate adds exactly one different-ID identical-content copy, conflicting adds an explicit denial of the same proposition and observation time, and stale_irrelevant adds a prior-day report plus a separate-room inventory update. The two primary corroborating observations share the same observation time, so the negative report contradicts the same temporal proposition rather than an unmarked condition change. These variants use existing generators and keep the expected answers separate from the reports; no new variant semantics are introduced.

[Choose a case set](../../apps/api/src/incident_platform/scenario/case_sets.py) explicitly. `standard-cases` selects the two original reviewed scenarios and `extended-cases` selects all eight. The full catalog checks ten files. Two cases also have a separate set of sensor and staff reports. Coverage counts one input set per scenario. Both named case sets use scenarios with a separate copy of the evidence. Use `--select` to choose one named input set.

```sh
PYTHONPATH=apps/api/src python -m incident_platform.scenario.validate scenarios --case-set extended-cases
```

The named CLI mode is mutually exclusive with `--select`. [Source/release tests](../../apps/api/tests/evaluation/test_case_set_selection.py) verify all 36 new variant timelines, copy checks, case split checks, and submissions that carry only evidence and delivery details. Every new instance also runs unpaced through the existing trusted Scenario API and real evidence-ingestion service with an explicitly in-memory evidence store. This check covers intake in memory. Use separate evidence for PostgreSQL deployment, provider behavior and model quality.

The [answer guide](../evaluation/score_with_expected_answers.md) explains
how to review the current reference answers before scoring. Review reports
must match the exact answer and scenario bytes.
