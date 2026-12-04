# Saving Incident History in PostgreSQL

**Status:** Draft. Process restarts must leave accepted evidence, state changes,
and receipts available for later checks. This document describes how
`PostgresStore` records these changes, reads saved history, and checks concurrent
updates. The database tests check how the app saves and reads these records.
Production recovery acceptance has a wider scope.

Authority: One repository and the tools it uses,
Save incident changes and rebuild the state,
[state recovery](saved_state.md),
[evidence registration](evidence_records.md#51-repeated-delivery),
and [action traces](action_trace.md).

## Commands and transactions

The application installs `PostgresStore` with a PostgreSQL+asyncpg SQLAlchemy engine. SQLAlchemy's asyncio extra supplies greenlet; existing dependency ranges stay unchanged. Alembic is the only schema installation path. No connection, migration or private Scenario route is enabled merely by importing the API.

`register_incident(saved_state)` saves the first State, its version and the current
state link together. `commit_delta(expected, delta, receipt_id=...)` locks that
link for the run and incident. It compares the full state binding, applies the
transition rules, and saves the change, next state and receipt in one transaction.
It also updates the current state link. The same receipt ID and command return
the saved receipt. A different command with that ID or an out-of-date version
is rejected. Every cited evidence record must already be saved for the same run.

The application can install `SopResolverIdentity` and `DtVerificationDependencies` to enable `commit_sop_missing_delta` and `commit_dt_context_delta`. These commands invoke the existing SOP evidence-backed and Digital Twin context gates against registered database evidence/registered sources and independent application context retention/recorded policy. Digital Twin verification checks access before it reads the source. It uses the existing recorded time and ID and never calls the supplied time or ID makers. The full native artifact/hash and every SOP input item binding are appended atomically with the Delta and receipt; accepted_artifact reads this association. Exact retries check the saved mode and content, and generic commits/imports cannot be promoted. The detached sop_source_reader(input) uses saved acceptance positions at or before the requested committed State, including known bindings with no emitted missing link. An evaluation using State n accepted at n+1 enters history at n+1, so later acceptance cannot contaminate historical recomputation. No production grants are supplied.

A receipt is the read-only Python value `StateCommitReceipt(receipt_id, before, after, delta)`. It has no separate saved schema. Resolve it from the installed store; a caller-authored object is not commitment evidence. Connection failure during COMMIT yields `COMMIT_OUTCOME_UNKNOWN`. Cancellation during COMMIT keeps the original `CancelledError` with only that fixed category attached. No automatic retry follows uncertainty. A later receipt lookup can establish commitment; absence alone cannot prove rollback. Trace failure cannot undo a genuine commit.

`save_state` checks that the state and the change that produced it are already in the database. state revisions set the order. The store keeps the first state and every change.

### How an incident moves between states

| Before | Operation | Result |
| --- | --- | --- |
| Open | Apply a checked `StateDelta` | Open at the next version. `apply_state_delta` runs changes in their given order, then checks links and evidence on the full result. |
| Open | Request more information | Open. `SourceRunCompletionStore.submit` saves a command result without a final delta. |
| Open | Accept a recommendation or hand off to staff | Decision saved at the next version. The store locks the incident and checks the saved completion and its sources before it saves the decision, receipt and delivery event together. A handoff keeps the open questions, conflicts and unsupported claims. |
| Decision saved | Record an operator decision on a saved record that supports it | Decision saved at the next version. `apply_incident_decision_change` keeps the original decision and adds an audit reference for that decision. |

History rebuild uses the same transition rules. An open-state change after a
final decision is rejected. `SavedIncidentState` holds data for rebuild. The
transition functions decide which changes apply, and the store controls writes.

## Retention and reads

PostgreSQL keeps the original source and record bytes with their kind and a
SHA-256 checksum. Readers check the fields and any stored run ID. Trace and output formats use separate hash rules.
`register_source` records a source through the application. The source reader checks the ID and revision of the registered procedure or building map.
Generic artifact storage is for inspection. Use the source and command services
to register sources, check permissions and save decisions.

state revisions, changes, evidence, saved states, receipts and artifacts reject UPDATE/DELETE/TRUNCATE. Foreign keys never cascade history deletion. Current heads are the only saved pointers that can changeer. Foreign keys and deferred version/Delta linkage prevent orphan committed transitions or positive versions. Exact bytes and indexes are revalidated on reads.

`load_history(saved_state_id, target)` reads the requested history in one
REPEATABLE READ transaction. The caller then uses these records to rebuild the
state at the chosen target. Database rules keep each state revision and change ID
unique within its run and incident. Control database access so the store can
trust where records came from.

## Verification and limits

Database tests use PostgreSQL 16 and install the current Alembic schema. They check
concurrent writes, safe retries, rollback, saved history and recovery in a new
Python process. The test command requires the database setting below. Power-loss
and production recovery use separate checks.

## Set up and test PostgreSQL

Install `apps/api[checks]`. From the repository root, start the Docker database and
export its URL. For a separate installation, use an empty PostgreSQL schema.

```bash
make start-database
export DATABASE_URL=postgresql+asyncpg://incident:incident@127.0.0.1:5432/incident
python -m alembic -c apps/api/alembic.ini upgrade head
```

Create the store with `PostgresStore.from_url` when the application installs
its dependencies. Close it at shutdown. The private evidence route can use
`EvidenceIngestionService(store)` without a change to its HTTP contract.
Opening the default API does not install a public state command.

Set TEST_DATABASE_URL to a disposable PostgreSQL 16 database and run: `PYTHONPATH=apps/api/src:apps/api/tests pytest -c apps/api/pyproject.toml tests/database`. The test account must be allowed to create/drop isolated test schemas. It never connects to a production database. Unit tests for failures are in `apps/api/tests/persistence/test_transaction_cleanup.py`; they do not substitute for real database transactions. Alembic creates the current schema in one step. It refuses to remove the schema while it contains saved data.

`PostgresStore.repair_current_state` rebuilds the last committed state from a saved copy and the changes that followed it. It updates the current state link under the same lock used by writers. It checks the expected current link and the last committed version before making the repair. PostgreSQL tests cover recovery from 100 fixed-seed histories and recovery in a new Python process.

## Bounded B2 direct-run composition

`run_paired_attempt(..., b2_store=installed_postgres_store)` opts B2 into durable
automatic evidence registration. B1 never constructs a State session or calls this
store. After reserving an attempt, the session writes its starting state. An
existing incident must be recovered before continuing. Automatic changes use the
path within one process. Evidence registration and State commit remain separate
transactions: a confirmed duplicate record lacking its State reference can be
linked on an explicit subsequent submission, but uncertain commands never retry.

`SavedEvidenceStateSession` accepts State only after the installed store's returned
receipt and independent `receipt(receipt_id)` lookup agree on the exact before,
Delta and after bindings. Trace `commit_delta` events use existing `ReceiptClaim`;
the label alone is not storage authority. A failed trace finish cannot undo a
confirmed commit. Uncertain COMMIT, unavailable checking the saved confirmation and
`STORAGE_CLEANUP_FAILED` after a possibly committed write poison the session. The
last category also covers initial-State and Evidence writes whose store method
failed before returning. No inference or definitive final RunRecord is emitted; the original
uncertainty/cancellation propagates, and reserved attempt identities remain used.

`recover_b2_history(store, saved_state_id=..., target=...)` uses the
existing coherent history view and reconstruction service, requires the original
version-zero root, and resolves registered evidence for an exact automatic-B2
target. It neither repairs heads nor resumes a scenario/provider call. This slice
does not supply automatic crash continuation, durable SOP and Digital Twin proposals or full
#104/#105 acceptance.

## B2 archives and restart checks with PostgreSQL

`run_paired_batch(..., b2_store=store, checkpoint_store=DurableFileCheckpointStore(..., store=store))`
uses the same PostgreSQL store to run the cases and check their checkpoints.
`save_state_results` and `check_saved_state_results` look up
existing trace `ReceiptClaim` IDs through `PostgresStore.receipt`. A private,
map of observations for that operation feeds the synchronous checker, which matches the
complete before/after State bindings and exact Delta/rule against kept replay.
No receipt authority is serialized or accepted through the public synchronous
archive APIs. Missing, foreign, inconsistent or unavailable receipts fail closed.
Checking a successful `commit_delta` claim requires the PostgreSQL store that
saved the change.

`DurableFileCheckpointStore` shares the existing file checkpoint's exclusive
coordinator lock, append-only authority rows, manifest digests, checks against the saved plan
and reservation/progress rules. Each read/commit independently reloads receipts;
an earlier verification or imported bundle never grants execution authority.
Source-rich histories still require separately installed `SourceArchiveDependencies`.
The file checkpoint keeps its documented file storage limits; this is
not a claim of transactional atomicity between the database and filesystem, or
power-loss durability.

A reservation is committed before durable initialization. Unknown commitment,
cleanup failure, cancellation or failed outcome publication cannot silently clear
it. A later invocation refuses an in-flight checkpoint without redispatching that
attempt. A fully committed completed checkpoint can execute only remaining planned
attempts under the unchanged saved retry policy. B1 never creates database State.
Explicit `recover_b2_history` and archive inspection with the store remain read-only:
they cannot manufacture missing provider usage/RunRecords, clear a reservation,
repair a head or authorize same-attempt continuation. Durable SOP and Digital Twin command
production and broader #104/#105 acceptance remain separate work.

Tests with a substitute store check behavior without PostgreSQL. The existing PostgreSQL CI
suite exercises real durable batch publication, separate-interpreter receipt and
checkpoint verification, exact read-only recovery, and committed-but-lost-ack
reservations. Run the PostgreSQL tests to check integration. Collecting test names does not run them.

## Operational logs

The incident trace records the steps and evidence of a run. PostgreSQL also keeps
the original role decisions. These records keep their current rules. Operational
logs answer two shorter questions. Which part raised a warning or error, and what
happened during this run? The log table keeps selected fields only. It does not keep
model input or output, exception messages, request URLs, credentials, or personal
data. Pass only internal IDs that do not contain a person's name or other private
information.

- `DEBUG` records routine counts, tool times and model status when known.
- `INFO` records run start and finish, route decisions after commit, and API status.
- `WARNING` records rejected output (`output_rejected`), timeouts and fallback decisions.
- `ERROR` records final run failures, archive or database failures, and log delivery
  problems. A database commit with an unknown result stays unknown.

### Set up the writer and reader

Apply the current Alembic migration first. It adds `app_logs`, with its access rules in
`app_log_scope_access`. The migration adds no DB logins. Use separate, restricted
logins for writing, reading and cleanup. Use the actual database login in the scope
table. A shared login for several readers cannot identify which person made a query.
The read and write checks reject superusers, roles with `BYPASSRLS` and members of
the table owner role. The writer checks its scope and rejects logins with column
read access.

Have the database operator replace the example login and scope names below.
The commands assume that Alembic used the `public` schema. Use the migration
target schema if it differs.

```sql
GRANT USAGE ON SCHEMA public TO log_writer, log_reader, log_cleaner;
GRANT EXECUTE ON FUNCTION public.can_use_log_scope(text, text)
    TO log_writer, log_reader, log_cleaner;
GRANT INSERT (event_id, scope_id, logged_at, level, event_name, module_name,
    stage, run_id, incident_id, trace_id, span_id, duration_ms, error_code,
    reason_code, result, source_kind, route_choice, route_name, state_version,
    http_status, provider_status, headers_seen, call_count, item_count)
    ON public.app_logs TO log_writer;
GRANT SELECT ON public.app_logs TO log_reader;
GRANT SELECT (event_id, scope_id, level, saved_at), DELETE
    ON public.app_logs TO log_cleaner;
INSERT INTO public.app_log_scope_access (login_name, scope_id, access_kind)
VALUES ('log_writer', 'site-one', 'write'), ('log_reader', 'site-one', 'read'),
       ('log_cleaner', 'site-one', 'clean');
```

Export `SIMS_LOG_DATABASE_URL` with the writer's PostgreSQL connection setting
and `SIMS_LOG_SCOPE` with the scope assigned above. Keep the URL outside Git.
If the tables use a schema other than `public`, set `SIMS_LOG_SCHEMA` to that schema.
The settings apply to the API and the experiment runner. `make backend` uses
`--no-access-log` to keep full URLs out of request logs. Use the same option when
starting Uvicorn directly.
The API writes only a known route name and status. Read logs with the database
login. There is no public log reader endpoint.

### Find warnings and follow a run

Run these queries as the scoped reader, with the real module and run IDs.

```sql
SELECT logged_at, module_name, event_name, level, error_code, provider_status
FROM public.app_logs
WHERE scope_id = 'site-one' AND level >= 30 AND module_name = 'inference.port'
  AND logged_at >= now() - interval '2 hours'
ORDER BY logged_at DESC, event_id DESC
LIMIT 100;

SELECT logged_at, event_name, stage, span_id, duration_ms, result
FROM public.app_logs
WHERE scope_id = 'site-one' AND run_id = 'run-id' AND trace_id = 'trace-id'
ORDER BY logged_at DESC, event_id DESC
LIMIT 100;
```

### View logs in Grafana or export JSON

Set up a PostgreSQL data source in Grafana with the scoped read login. In a table
panel, use the SQL editor and replace `site-one` with that login's scope.
The dashboard time range selects the rows. [Grafana PostgreSQL query editor](https://grafana.com/docs/grafana/latest/datasources/postgres/query-editor/)

```sql
SELECT logged_at AS "time", module_name, stage, event_name, result AS outcome,
       error_code, duration_ms
FROM public.app_logs
WHERE $__timeFilter(logged_at) AND scope_id = 'site-one' AND level >= 30
ORDER BY logged_at DESC, event_id DESC
LIMIT 200;
```

For a check on this machine or a log collector, set `SIMS_LOG_READ_DATABASE_URL` to the separate
read login's connection setting. The command uses the same scope and schema settings.
It writes one JSON object per line to standard output.

```sh
python -m incident_platform.persistence.log_store --minutes 60 --level WARNING \
  --component validator --operation check_output --limit 200
```

Add `--run-id` or `--sims-trace-id` to follow a single run. The export uses
OpenTelemetry severity numbers. `sims_trace_id` and `sims_span_id` are SIMS
identifiers and belong in the JSON fields. [OpenTelemetry logs data model](https://opentelemetry.io/docs/specs/otel/logs/data-model/)

If you send the JSON to Loki, set a low-cardinality label such as `service_name`,
with value `sims`. Keep run, incident, trace and error fields in JSON. For example,
`{service_name="sims"} | json | component="validator" | severity_text="WARNING"`
finds validator warnings after a collector sends the records. [Loki label cardinality](https://grafana.com/docs/loki/latest/get-started/labels/cardinality/)

### Remove expired logs

Use the scoped cleanup login to remove at most 1,000 expired rows per transaction.
The database allows cleanup only for rows older than 3 days at `DEBUG`, 14 days at
`INFO`, or 30 days at `WARNING` and `ERROR`, based on when PostgreSQL saved them.
Run the cleanup job on a regular schedule and check table size and backup usage.
It does not touch the incident history or archives.

```sql
DELETE FROM public.app_logs
WHERE event_id IN (
    SELECT event_id FROM public.app_logs
    WHERE scope_id = 'site-one'
    ORDER BY saved_at
    LIMIT 1000
);
```

### Handle log delivery failures

Use `SIMS_LOG_LEVEL=INFO` for routine use. Use `DEBUG` for a short check and return
to `INFO` when done. Set the process logger to `DEBUG` as well to see the process
source counts and verifier timing. Set `SIMS_LOG_DETAIL_PERCENT=10` if you need to keep fewer
routine route decisions. Sampling uses the run ID and leaves start and finish
events, warnings and errors in place. Each process has a separate DB pool and
queues for up to 2,048 routine events and 512 warnings or errors. It sends up to
100 events per batch.
A failed batch keeps the same IDs, so a repeated write cannot add duplicate rows.
Log delivery errors go to the process log with a code and counts. If the queues
fill, the writer counts the dropped events and reports the count outside the
request path. Use the incident history to audit decisions and actions.

Set `SIMS_LOG_BACKUP_FILE` to keep unsent events during an outage or after stopping.
Use a separate absolute file path in a directory only the account running the process can
access. Give each process and scope a separate path. The next start sends the saved
events with their original IDs. Each path can use up to two 10 MiB files.
A sudden process exit may lose events that are still in memory. Check the process
log for failed writes, queue drops or an incomplete stop. Keep the protected
backup directory within the deployment's usual disk and access checks.

Clear `SIMS_LOG_DATABASE_URL` and `SIMS_LOG_SCOPE` to turn off the writer. Keep the
tables during rollback if they hold data or access rules.
