# Save and recover incident state

**Status:** Draft.

A saved state lets SIMS recover an incident by reading fewer changes. Recovery
starts from a committed state and applies every saved change up to the state
version the caller asks for. A matching hash checks the contents. The history
store establishes which records were committed.

## Saved record

The reader and writer in `incident_platform.state.saved_state` use the fields
below. The reader rejects missing and extra fields and duplicate JSON keys.

| Field | Meaning |
|---|---|
| `schema_id` | `saved_incident_state` identifies the saved record. |
| `saved_state_id` | ID for this save. An incident state may be saved more than once. |
| `saved_at` | Save time in UTC with six fractional digits. Use the state revision to order changes. |
| `state_binding` | The shared StateBinding with the run ID, incident ID, state revision and full state hash. |
| `delta_contract` | The `state_delta` kind and the transition rules used to apply changes. Routing rules serve a different purpose. |
| `checkpoint` | `{kind:"initial"}` for state revision zero, or `{kind:"delta", delta_id:Id}` for the change that produced a later state. |
| `state` | The complete IncidentState. The same checks apply as when reading only IncidentState. |

The saved record and its delta contract use direct field checks. The embedded
IncidentState and the actual StateDelta still use separate format checks.
`state_version` counts changes within an incident.

The binding must match the embedded state's format, run, incident and version.
The reader also calculates the state hash again and checks the checkpoint kind.
For state revision zero, the state must meet the initial state rules.
For a later version, the history store provides the exact change named by the
checkpoint. Recovery checks its run, incident, previous and next versions,
and transition rules.

## Hashes and committed history

`hash_incident_state` calculates SHA-256 from the validated state in RFC 8785 JSON.
`hash_saved_state` uses the same JSON rules for the complete saved record, including
its ID, save time, binding and checkpoint. This second hash is stored beside the
record. Both hashes ignore the order of sets and keep the order of steps in a plan.
A different save time changes the saved record hash and leaves the state hash unchanged.

`StateRebuilder` reads the bytes, hash, binding and checkpoint through
`CommittedHistorySource`. It compares them with the independently stored history.
It rejects missing or conflicting records, changes that cross an incident or
run, and histories with missing, repeated or out-of-order changes. The final
state must reach the requested version and match the requested state hash.
If any check fails, recovery returns the error and no rebuilt state.

`PostgresStore.load_history` reads the record and its changes in one database
transaction. The [PostgreSQL storage guide](save_incident_history.md) explains
the rules for writing history and updating the current state.

## Updating a database

The saved record format uses the new name, save fields and exact record hash.
Alembic renames the table and columns after checking the table is empty. It
also checks before a downgrade. A database with saved states stops at this
step. Keep a verified database backup and review a separate conversion for
those records before updating. The migration keeps their original bytes and
digests intact.
