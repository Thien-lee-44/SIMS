# Add approved guidance to a B4 handoff

An approved guide can help staff review a saved B4 handoff. The guide adds a
quoted passage and its source after the handoff is checked and saved. The
Digital Twin, SOP checks, and verifier still decide what the handoff can say
about the incident. Select the B4 cases in a new work directory and use the approved test data.

Apply the database migrations. Ask the database operator for a login that can
write guidance notes for the site and scope, and a separate login for reading.
The operator assigns these roles through `guidance_access` and links the run's service ID
to the site and scope in `guidance_service_scopes`. A separate approver enters
passages with the document, section, revision, SOP ID, and approval period.
Grant those logins access to the guidance tables for their work. Grant the
writer and reader `EXECUTE` on `can_use_guidance(text, text, text[])` and
`read_guidance_handoff(text, text, text)`. These functions check the site,
scope and saved handoff. The logins can use those functions with no direct
access to the tables that store final incident decisions.

Save a guidance settings file for the writer. Use the site and scope assigned
to the login. Put the connection URL in the named environment variable.

```json
{
  "site_id": "sample-site",
  "scope_id": "sample-scope",
  "policy_id": "review-guide",
  "words": "approved search words",
  "database_env": "GUIDANCE_DATABASE_URL",
  "database_schema": "public",
  "mode": "template"
}
```

Add `--guidance-settings "$GUIDANCE_SETTINGS"` to the [selected B4 run command](compare_with_and_without_digital_twin.md#check-one-b4-case-with-test-facts).
Use a separate settings file with the reader's environment variable to open a
saved note. Set `GUIDANCE_NOTE_ID` to `guidance_receipt_id` from the run result and
`GUIDANCE_READ_SETTINGS` to the reader's settings file.

```sh
python -m incident_platform.guidance.read_guidance \
  --settings "$GUIDANCE_READ_SETTINGS" "$GUIDANCE_NOTE_ID"
```

Template mode can show an exact approved passage without a guidance model
call. Model mode lets the model select a passage and a note format from the
allowed choices. The saved note keeps the original text and source reference.
When guidance is busy or unavailable, staff still get the saved handoff.

Use the [operational log reader](../architecture/save_incident_history.md#view-logs-in-grafana-or-export-json)
with `--component guidance --operation find_guidance --level WARNING` to see
failed or timed-out requests. The messages use fixed codes. Passage text stays
in the scoped table of approved passages.
