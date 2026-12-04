# Evidence records and delivery

Reports may arrive out of order, arrive twice, or disagree. An evidence record
keeps what was reported, who sent it, when it was observed, and when it arrived.

## 1. Record kinds

| `schema_id` | When to use it |
|---|---|
| `evidence_record` | The report has the core fields below. |
| `evidence_with_source` | The report also names the original data and describes how it was prepared. The scenario runner sends this kind. |

The kind selects the fields to check. Each kind has one current shape.

## 2. Core fields

| Field | Rule |
|---|---|
| `evidence_id` | Identifies the report. Several deliveries can carry the same report. |
| `source_id` | Identifies who or what reported it. |
| `modality` | `sensor`, `image`, or `field_report`. |
| `payload` | A JSON object with the reported values. |
| `entity_refs` | Unique IDs of the places or objects the report refers to, in the supplied order. Use an empty list if the report gives none. |
| `observed_at` | When the source made the observation. |
| `received_at` | When the system received the report. |

Both times follow RFC 3339 and are stored in UTC with six digits after the
second. The system rejects finer precision, unknown offsets, leap seconds, and
an observation time after the arrival time. It keeps both fields when they are
equal. Time strings inside `payload` stay as supplied.

## 3. Source and quality details

| Field | Rule for `evidence_with_source` |
|---|---|
| `raw_ref` | A reference to the original data rather than the data itself. Use 1–512 printable ASCII characters with no whitespace. |
| `processing_steps` | One or more `{operation, producer}` entries in the order applied. |
| `quality` | An optional JSON object supplied by the source. Leave the field out when no value is available. An explicit `null` is rejected. |
| `parent_evidence_ids` | Unique evidence IDs that the source used to make this report. Use an empty list when the source names no parent. The list cannot include this report. |

Parent links describe where a record came from. Source and claim checks run
separately. The record reader keeps JSON values in `payload` and `quality`,
including nulls, array order, and the difference between `true` and `1`. It
rejects unsafe numbers, invalid Unicode, and values deeper than the JSON limit.

## 4. Read and write checks

`load_evidence_json` reads JSON and rejects duplicate keys. `parse_evidence`
selects the record kind and checks its exact fields. `dump_evidence` checks the
record again and returns a copy. Changing that copy cannot change the record.

The source checker uses the run and evidence IDs and checks the kind of the
saved record. For evidence selected at intake, it reads the saved bytes in
selection order and verifies each SHA-256 digest again.

## 5. Delivery and storage

`EvidenceDelivery` records `run_id`, `scenario_id`, `scenario_input_id`,
`event_id`, and a positive `sequence`. `EvidenceIngestionService` checks those
fields and the report before writing. The scenario runner supplies the source
details and uses the observation and delivery times already recorded for the run.

### 5.1 Repeated delivery

The store saves the first valid `(run_id, evidence_id)` pair. A later delivery
with the same content returns `duplicate`. A change in content under the same
key returns `EVIDENCE_ID_CONFLICT` with the first run and event IDs. The
comparison includes the kind and source details. It ignores JSON object-key
order, entity list order, arrival time, and delivery details. The order of other
lists, such as source steps, matters. The PostgreSQL store makes this decision
in one transaction. The in-memory store is for checks in a single process.

### 5.2 Private scenario API

`POST /internal/evidence` takes an object with `schema_id` set to
`evidence_submission`, the complete `record`, and `delivery`. Build an
`EvidenceIngestionService` with the chosen store. Pass its `ingest` method to
`create_app` and set `enable_scenario_ingestion=True`. Restrict access to trusted
scenario clients. These clients can supply the time of delivery for the
scenario. The server checks the whole request, reads at most 1 MiB, and
reports up to 256 validation errors.

| Status | Meaning |
|---|---|
| 201 | The store accepted the first valid delivery. |
| 200 | The same evidence is already saved for this run. |
| 409 | This evidence ID already refers to different content in the run. |
| 422 | A request, delivery, or record field failed validation. |
| 400 | The JSON or request framing is invalid. |
| 413 | The body exceeds the size limit. |

The client uses the configured deadline and sends the same request bytes when
it retries. It retries once after a known connection failure. When the first
request might have reached the store, a retry proves success only when it
returns a duplicate with the same run and event IDs. If the result is still
unknown, the client reports `EvidenceOutcomeUnknownError` so the run stops with
its earlier outcomes intact. Give each new run a new ID.

## 6. Database upgrade

Stop writers before upgrading. The upgrade checks the saved evidence before
the app starts using the current shapes. If the database contains evidence in a retired shape, keep a verified
backup and review linked records before upgrading. The migration leaves the
original bytes and their digests intact.
