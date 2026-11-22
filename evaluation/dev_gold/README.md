# DEV gold package (`dev-gold-r1`)

Draft development-only gold for the 12 DEV instances: the two committed seeds under each of the six evidence conditions. Layout: `<scenario_id>/<scenario_version>/<evidence_variant>.<gold_version>.json`, version-aware like the scenario catalog.

- Gold is an evaluation artifact: never scenario content, ingestion input or agent input. Only `incident_platform.evaluation` reads it.
- `review_status: draft` means the named reviewer has not approved the case yet. Draft gold must not back reported results.
- This is not the frozen EVAL gold (EVAL-03: 24 base scenarios, 144 instances).

Contract, decisions and metric formulas: [`docs/evaluation/development-gold-and-pilot-metrics.md`](../../docs/evaluation/development-gold-and-pilot-metrics.md).

## Draft r2 revision

`dev-gold-r2` uses exact `development_gold@2.0.0` cases for the explicitly selected r2 scenario release: two DEV bases × six conditions = 12 active instances. The retained r1 and new r2 trees are separate revisions, not 24 active instances or the final 144-instance corpus. Authored equivalence groups pair only the approved original/copy IDs; other delivered evidence is singleton.

All new cases remain `draft`, authored by `lehoangluan1` with designated reviewer `Thien-lee-44`. They require the actual reviewer's approval before reporting. The new grounding metric is `dev-pilot-metrics-r2`; old gold files and r1 scores keep their original meaning. These metrics describe quality/sensitivity under adding the copy, not proof of duplicate recognition or avoidance of internal double counting.
