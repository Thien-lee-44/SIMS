# Contributing

## Branching

Use short-lived branches from `main`:

- `feature/<issue-id>-<short-name>`
- `fix/<issue-id>-<short-name>`
- `docs/<short-name>`
- `experiment/<short-name>`

## Commit convention

Use concise conventional prefixes where practical:

- `feat:` new product behavior
- `fix:` defect correction
- `test:` tests only
- `docs:` documentation
- `chore:` tooling/configuration
- `refactor:` internal restructuring without behavior change

## Pull requests

A PR should:

1. reference the relevant GitHub issue;
2. explain scope and contract impact;
3. include or update tests for changed behavior;
4. update schema/config/documentation when contracts change;
5. avoid unrelated changes.

Changes to Evidence, IncidentState, StateDelta, SOP, Digital Twin vocabulary, output contract, role contracts, experiment contract, metrics, or scenario gold require explicit compatibility/experiment-impact review.

## Runtime choices and saved records

- Choose providers and workflow components at the entry point. Pass them to the
  code that uses them. When several choices have the same interface, prefer a
  small explicit mapping over repeating selection logic across the app.
- Name new modules for what they do. A new provider, prompt or run configuration
  does not automatically need a new JSON schema or a copy of the runner.
- Keep new run setup separate from readers for saved runs. Remove unused internal
  code once its callers are gone; do not remove a reader while it is needed by
  saved results, replay instructions, or a supported runtime path. Preserve
  compatibility with existing stored artifacts and supported experiment formats.

## Definition of Done

- implementation matches issue scope;
- automated tests pass;
- regression fixes include a regression test;
- schema/API/config changes are versioned and documented;
- important state mutations are traceable;
- no known P0/P1 defect is introduced;
- acceptance criteria are demonstrated by an artifact/test result.
