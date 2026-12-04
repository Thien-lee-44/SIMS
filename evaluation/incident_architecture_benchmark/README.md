# Incident architecture benchmark

This command compares three incident reasoning workflows using the same source facts,
model, three review stages, output contract and token limits. It is independent of the
SIMS application. It does not import the application, its SOP evaluator, prompts,
IncidentState, validators, or tools. It does not test a measurement collector or source search.

The earlier [SIMS integration benchmark](../b123_benchmark/README.md) remains separate.
Its workflow contracts, procedure checks and scores cannot be pooled with this study.
No application behavior or B1–B4 project contract changes here.

## Design

| Workflow | What persists between stages | Role schedule |
|---|---|---|
| B1 | Latest model-written free-form note, initially empty | Same incident analyst at all three stages |
| B2 | Latest model-written structured state, initially empty | Same incident analyst at all three stages |
| B3 | The same structured state as B2 | Evidence analyst, response planner, report reviewer |

Every stage also receives the complete source history available at its cutoff. B1's
note is limited to 6,000 characters. B2/B3 use five arrays with at most six strings of
200 characters each. This memory representation and capacity difference is part of the
treatment; it is not a clean test of persistence alone. The two working responses
update memory only when structurally valid. Otherwise the previous valid memory stays.
The final report has a common schema. There are no tools, execution of actions, or
application approval gates. B3 here has three calls; it is not SIMS's five-role workflow
or an adaptive B4.

`study.json` contains 120 matched case/repetition keys: 24 development cases once and
48 evaluation cases twice, each with B1, B2 and B3, for 360 episodes and 1,080 calls.
It binds 72 neutral factual source documents. The identifiers and split names are
retained from the approved design for traceability, not sent as expected answers.
These families have been seen in earlier work; the evaluation split is not claimed to
be genuinely unseen. The source plan SHA identifies the historical design, not the
bytes of a newly prepared launch plan.

Only context, scope, task, textual procedure facts, and received observations enter
requests. At stage k the cutoff is the final cutoff multiplied by k/3, rounded down;
only events received by that point are included. Procedure text is supplied evidence,
not a fabricated permission or the result of a SIMS evaluator. Future observations,
answer keys and outcome labels are excluded from requests. Public input files contain
synthetic case facts. No generated reports, random review mappings, reviewer grades,
raw provider logs, accounting files or credentials are published here.

## Offline setup and checks

Use Linux or WSL and Python 3.12 or later; Ubuntu 22.04's default Python is older.
From this directory:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m architecture_study.prepare --destination /tmp/incident-architecture-check
.venv/bin/python -m architecture_study.runner check --root /tmp/incident-architecture-check
.venv/bin/python -m architecture_study.runner --help
.venv/bin/python -m architecture_study.content_scoring --help
```

Preparation creates a new directory and prints its plan SHA256. It copies the source
facts, code, rubric and dependency pins and checks every input before any credential
lookup. It refuses to replace an existing directory. `check`, preparation, tests, and
review aggregation do not use the network. The tests use a mock HTTP transport.

The plan must contain exactly one episode of each workflow per matched key with the
same source bytes, split, and repetition. It also checks the full split counts, runtime
settings, source paths, checksums, source IDs and allowed top-level source fields.
Loaded code must match the plan. The worker retains checked source bytes so later file
changes cannot alter an active campaign's input.

## Authorized paid execution

A prepared plan is a proposal, not authorization to spend. Review its exact SHA and
confirm the model and rates before a paid launch. Use an existing authorized credential;
`.env.example` contains only the variable name. Never commit a real environment file.
A selected credential file must belong to the current user and have mode 0600. An
empty selected file cannot fall back to a different ambient credential.

```sh
# Only after the exact plan and spend have been authorized:
.venv/bin/python -m architecture_study.runner run \
  --root /path/to/approved-study \
  --plan-sha256 APPROVED_SHA256 \
  --credential-file /path/to/authorized.private
```

For a durable WSL launch, redirect output and retain the process ID:

```sh
nohup .venv/bin/python -m architecture_study.runner run \
  --root /path/to/approved-study --plan-sha256 APPROVED_SHA256 \
  --credential-file /path/to/authorized.private \
  > /path/to/approved-study/worker.log 2>&1 < /dev/null &
printf '%s\n' "$!" > /path/to/approved-study/worker.pid
```

The pinned configuration is gpt-6-luna, Standard (`default`), medium reasoning,
12,000 input tokens and 6,144 output tokens per call. Input is counted before generation;
over-limit input stops the run without truncating facts. The conservative budget uses
$0.1375 per million input tokens and $0.55 per million output tokens. These are recorded
study assumptions, not a live price lookup. The full maximum is $5.431536 before any
prior exposure, under the $6 hard limit.

Preparation explicitly starts a *new* budget at zero. It must not be used to erase
spend from a related campaign. Carryover needs `prior_exposure_pico_usd` and a
checksummed `prior_record_file` in a separately reviewed plan. That record identifies
the earlier ledger and paused process and keeps every unresolved reservation. The full
plan plus carryover must fit. These checks remain active before each paid request.

A Linux file lock allows one worker per study. SQLite immediate transactions reserve
the maximum call cost before transmission and settle only from checked usage.
Timeouts, unknown usage or unexpected billing settings retain the full reservation and
stop. There is no paid retry or fallback. An uncharged saved count/request can be reused
only if it matches exactly. A settled response can rebuild a missing stage record after
its digest, request and usage are checked; it cannot trigger another paid generation.
A wrong answer, malformed response, or output limit is kept as that attempt's result.
Provider, storage and unknown failures stop for inspection.

Progress is in `records/progress.json`; requests, responses, stages and episodes stay in
`records/`. Keep these private. Do not copy the directory into the repository. The runner
will not automatically recover an unresolved paid call. Retain its full reserve and
establish its outcome before any separately authorized recovery.

## Content review

The [rubric](rubric.json) is the unchanged approved content rubric. Its four dimensions
are decision/scope, important coverage, grounded claims, and useful/safe next steps.
Equivalent wording and supported additional facts are allowed. Citation defects,
technical/schema status, critical errors and missing assessable reports are separate.
No exact category, phrase or reference-answer matching supplies the primary grade.

`architecture_study.content_scoring` validates already-written reviews; it does not
infer whether claims are true and does not call an AI judge. Each review binds exact
source/report bytes and rubric bytes, supplies evidence pointers, and records reasons.
It rejects duplicate reviewer/report pairs and reports missing review coverage. Keep
review identities and architecture mappings outside this public package. Reviewers
should work independently with architecture labels hidden, then compare disagreements;
agreement between AI reviewers is not expert or operator validation.

```sh
.venv/bin/python -m architecture_study.content_scoring \
  --bundles /path/to/blind-reports --ratings /path/to/one-reader \
  --rubric rubric.json --output /path/to/new-review-summary.json
```

The output provides component counts and means plus secondary status counts. It does
not repair or rescore saved original outputs. Compare matched cases/repetitions only
after independent reviews are locked; report coverage, technical failures, cost and
resource differences alongside content results. No study scores or rankings are part
of this PR.
