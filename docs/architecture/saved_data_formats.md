# Saved data formats

SIMS has one project release version. Every run and retry uses a distinct ID,
times and settings. Check saved records by their fields and types. Use a
record kind when more than one shape serves the same entry point.
Keep a version field when an outside protocol requires it.

## Record kinds and identities

| Data | Current kind or file | What the reader checks |
|---|---|---|
| Evidence | `evidence_record`, `evidence_with_source` | Evidence ID, source, observation time and arrival time. A source link identifies the original record. |
| Open incident and change | `incident_state`, `state_delta` | Incident and run IDs, state sequence and the fields the change can update. |
| Decision, handoff and run completion | `incident_decision_state`, `incident_decision_change`, `policy_handoff_state`, `policy_handoff_change`, `run_completion_state`, `run_completion_change` | The state before the change, the allowed decision or handoff and its evidence. |
| Saved incident state | `saved_incident_state` | Save ID, time, state hash and the point to start rebuilding from. |
| SOP and map | `sop_definition`, `case_procedure`, `building_map` | Source identity, exact fields and links to known steps, rooms or equipment. |
| SOP checks | `evidence_procedure_check`, `evidence_location_check`, `state_location_check` | The reports, state or location evidence used and the exact steps checked. |
| Sample Digital Twin queries | `digital_twin_questions`, `map_query_timings` | The map and question set used by the measurement. |
| Trace | `action_trace`, `basic_run_trace`, `raw_and_state_trace` | Run and trace IDs, event order, action starts and finishes, and the settings reference. |
| Incident output | `report_output`, `state_output`, `output_with_context`, `output_with_source_findings` | Run, incident, sources and the fields for the decision. |
| Role reply | `state_role_reply`, `role_reply_with_source_ids`, `source_run_role_reply` | Role identity, state used and which fields the role may return. |
| Evidence and state runs | `evidence_run_settings`, `evidence_run_record`, `raw_and_state_run_settings`, `raw_and_state_run_record` | Exact settings and their hash, run identity, outcome and available results. |
| Role and tool runs | `role_run_settings`, `tool_run_settings`, `model_test_settings`, `role_run`, `tool_run`, `model_test_run` | Settings, selected sources, recorded steps and the saved outcome. |
| Comparison | `comparison_settings`, `comparison_run`, `selected_b4_run`, `comparison_archive` | Plan and settings, exact input matches, checkpoints and the result for each run. |
| Paired results | `paired_case_input`, `paired_case_analysis`, `efficiency_report_index` | The calculation inputs, reproduced statistics and file hashes. Checking arithmetic does not establish where the measurements came from. |
| Final file list | `final_run_result` | The kind and entry file, the count of files and the SHA-256 of each member. Readers check the file list before opening the records. |
| Case source settings and answers | `case_source_profile`, `case_answer_with_sources` | Exact input bytes and references to the reports, procedure steps and Digital Twin queries used to check the answer. |

The state revision is a nonnegative count stored in `state_version`. Each committed change advances it.
Source names and their checksums identify the exact procedure or building data.
They also let an operator tell when a new source needs separate review.

Use the [state recovery guide](saved_state.md) to open a saved state.
See the [evidence reader](evidence_records.md), [procedure checks](procedure_rules.md),
[Digital Twin queries](digital_twin_data.md), [outputs](output_fields.md),
[action trace](action_trace.md) and [comparison run guide](../run_guides/set_up_comparison.md)
for the fields each reader expects.

## Stable JSON and hashes

Check the kind, fields and value types before making a hash. The strict JSON reader
rejects duplicate keys, invalid Unicode, nonfinite numbers and integers outside
the safe range. Use the byte rules in RFC 8785 and calculate SHA-256 over the
resulting UTF-8 bytes. Space, indentation and the order of object keys in an
input file do not change that result.

The JSON writer and hash choices keep these byte rules in one place. Each record still chooses which fields to check and which lists to sort.
The saved format uses the same choices throughout the application. A different
hash choice can be tested apart from storage. Using it for saved records needs
matching changes to their writers, readers and database.

Convert fields declared as timestamps to UTC with six digits after the seconds.
Keep `observed_at` and `received_at` as separate values. Keep array order for
reports, state changes, procedure steps and actions. Sort a collection only when
its record treats it as a set, and reject duplicates. Keep a field that was left
out, a field set to null and an explicit unknown as separate cases.

Saved state hashes use the complete checked state. Configuration hashes use
`common_factors`, `scenario`, `configuration`, `configuration_specific` and
`randomness`. The hash shared across arms of a comparison uses the common
settings and scenario. It includes the seed rule and excludes each attempt's
drawn seed. The run ID, measured latency, token counts and observed cost do not
enter those input hashes. Checksums for original source files use their exact
stored bytes.

## Change a saved format

Change the reader, writer, tracked data and hash checks together. A test should
open a newly written record and reject the earlier shape, a wrong kind and a
bad checksum. Verify linked source files, permissions, state sequencing and
checkpoints in the normal execution path.

Keep measurements and original approved records with their code revision.
Back up retired raw runs outside Git and open them with the revision that wrote
them. Keep independent review attached to the exact bytes and settings it covered.
A change to those bytes needs a new review before using that approval.

On PostgreSQL, format changes check existing rows before switching the reader.
If a row uses the old shape and the application cannot safely convert it,
the change stops and leaves the saved bytes intact. Use a verified backup and
review the affected records before upgrading that database.
