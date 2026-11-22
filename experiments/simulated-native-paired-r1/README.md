# Selected native-profile paired smoke

Executed **simulated engineering evidence for #105**, using the existing
`local-common-tools-smoke-r1` four-cell plan and shared runner. No live inference,
model suitability, quality score, SOP/DT compliance score or final EVAL claim.
This is separate from the subsequent #106 campaign.

Runtime and test revision: `1453b17b713eb0ba1fe73201f6c51a4a217a4794`, based on
main `1a823c5e4225afaba694199282377d51fed1f6f8`. PostgreSQL 16.15, Python 3.12.14;
all installed dependency versions and original invocation are in `smoke.zip`.
The focused PostgreSQL integration test passed in 58.38 seconds (one test,
four original attempts), with the existing Alembic configuration deprecation
warning. The integration-job Ruff selection passed. No full-suite or coverage
acceptance is asserted by this evidence-only change.

## Actual outcomes and limits

| DEV base, clean r2 | B1 | B2 |
|---|---|---|
| fire-smoke-room-01 | completed, human handoff | completed, human handoff |
| equipment-ahu-fan-fault-01 | completed, human handoff | completed, human handoff |

Each attempt performed one `source.sop.evaluate` read and a final scripted reply:
eight fake dispatches total, zero live model calls. Fresh composition and restart
against the original still-live owners dispatched **zero** additional calls and
returned the same final manifest per cell. B1 ran with guards against State
construction/database use and has no State receipts. Both B2 cells retained
actual durable State and source-observation receipts. Fixture schemas were dropped
at teardown and the disposable loopback-only database was removed.

The full four-cell `FrozenCommonPlan` validator checked equal actual common-factor,
source/randomization and prompt values. Before dispatch, `common_source` performed
existing source/config/replay identity checks for all four cells; native settings
identities were checked against installed application rendering. Recorded inputs
also passed exact native-projection equality after request JSON round-trip.

`preflight.json` preserves those executed checks; it does **not** say scientific
comparability passed. Evaluation policy remains explicitly unresolved. The
existing `paired_source._factor_status` comparison on retained config5/run5
records also returned **unverified** for both pairs (`parity-observation.json`).
That later check compares declarations and observed seed fields only; it does
not re-establish current source ownership after database teardown.

The scripted adapter reports the selected pinned Qwen profile identity and
settings to exercise the same application contract as the prior selected-profile
fixtures. No model weights, optional worker runtime, chat-template tokenization
or real native generation were executed/verified. Worker/model file hashes inside
rendering identity are **declared profile requirements**, not evidence that those
files were installed. Native message/tool projections are retained, not real
worker token inputs or measurements. Provider tokens, latency and cost remain
unavailable with reasons; zero live calls is not a measured zero compute cost.
Every independent assessor judgment remains uncertain; no recommendation is
accepted. Frozen profile settings, schemas, hashes and deadlines are unchanged.

## Evidence inventory

`smoke.zip` SHA-256:
`a1ef73ff33a55f9e5d191e67075a3a78412c06d02afda9297a6f6b3a90b6dd4f`.
It contains exact original files, indexed by its `SHA256SUMS`:

- `smoke/plan.json`, `rendering-identity.json`, `preflight.json`, `outcomes.json`;
- each `smoke/<config-id>/native-inputs.json`: original requests, native
  message/tool projections and declared rendering identity, explicitly simulated;
- each `smoke/<config-id>/bundles/checkpoint-00000000` through `00000002`:
  manifests, original source snapshots/configs, and final `runs/<run-id>/`
  execution, raw final reply, run record, trace, ingestion trace, recovery and
  complete input artifacts; final raw reply equals the last recorded completion;
- `verification/`: exact source/tree and command, JUnit, full stdout, versions,
  Ruff, PostgreSQL/cleanup logs and read-only declaration-comparison result/script.

Run scripts embedded in the original ZIP from the recorded source revision.
The archive bytes and their original Python imports are unchanged.

All manifest-indexed artifact hashes were checked during packaging. Private
checkpoint-authority files remain in the original local evidence directory and
are deliberately excluded from this portable packet. Neither archive hashes,
recovery records nor copied receipt identifiers grant resume authority. Use
fresh application-owned paths and a new disposable database to repeat execution;
never reconstruct current owners from this archive. Earlier ten B2 tool-order
outputs remain unchanged in their original evidence archive and are not duplicated.

## Supplementary launch provenance

`launch-original.py.txt` is a byte-for-byte copy of the contemporaneous
`/workspace/paired-smoke-105/run.py` launcher, retained after provenance review.
Its SHA-256 is
`7aa89edba1bb3104028d9f4e82647d8261d30987f94c2eaa907b88abdd879688`.
It supplements the packet; the original `smoke.zip` bytes/hash are unchanged.
The `.txt` suffix marks historical evidence, not an instruction to execute old
absolute paths or reuse the removed database.

The recorded launch was `python3 /workspace/paired-smoke-105/run.py`. The launcher
explicitly sets `PYTHONPATH` to
`/workspace/paired-smoke-105/checkout/apps/api/src:/workspace/paired-smoke-105/checkout/apps/api/tests`
and passes that environment directly to `subprocess.Popen`. Its retained
filesystem modification time is 2026-10-26 12:11:58.235840076 UTC, preceding the
archived command's start timestamp of 12:11:58.301004 UTC. This is recorded launch
configuration, **not an observation of imported modules' `__file__` origins**;
the original pytest child did not capture those origins.

`verification/versions.txt` reports the older `bd8adc4` editable installation
because the shared virtualenv was installed from that checkout. `pip freeze`
reports installation metadata, not which checkout an individual process imports.
The launcher selected the smoke checkout first through `PYTHONPATH`; the
interpreter/dependencies were reused from the earlier virtualenv. The old
installation metadata is preserved rather than rewritten to suggest a reinstall.

The launcher was inspected before publication: its only credential-shaped value
is the explicit synthetic `incident_test` fixture login for the disposable
loopback database already removed after this run. No personal/production
credentials, tokens or expanded inherited environment values are included.
No redaction was needed. Adding this supplementary artifact involved no test,
provider or model execution and does not create a new smoke result.

## Repeat the four-cell simulated smoke

From the repository root, with Python 3.12 and `./apps/api[dev]` installed, use only
a disposable PostgreSQL 16 instance. The existing fixture migrates an isolated
schema and removes it afterward. The example port must be unused; do not point
`TEST_DATABASE_URL` at a personal/production database. No model installation is
needed.

```sh
docker run --rm -d --name sims-pg16-paired-smoke \
  -p 127.0.0.1:55432:5432 \
  -e POSTGRES_USER=incident_test -e POSTGRES_PASSWORD=incident_test \
  -e POSTGRES_DB=sims_paired_smoke postgres:16
# Wait until this reports accepting connections:
docker exec sims-pg16-paired-smoke pg_isready -U incident_test -d sims_paired_smoke

TEST_DATABASE_URL=postgresql+asyncpg://incident_test:incident_test@127.0.0.1:55432/sims_paired_smoke \
PYTHONPATH=apps/api/src:apps/api/tests \
python -m pytest -c apps/api/pyproject.toml \
  tests/integration/postgresql/test_local_common_paired_smoke.py \
  -v --durations=1 --basetemp=/tmp/sims-paired-NEW \
  --junitxml=/tmp/sims-paired-NEW.xml

docker stop sims-pg16-paired-smoke
```

Choose a fresh basetemp: pytest clears an existing one. This invocation includes
both initial execution and zero-redispatch restart in each original ownership
context. New run IDs/timestamps differ; compare frozen factors, outcomes and
cardinality, not historical wall-clock bytes. Application runtime changes can
truthfully change the content-addressed native settings identity; never rewrite
this historical packet to hide that difference.
