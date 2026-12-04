<a id="run-ci-checks"></a>

# Run SIMS and its checks

Use a Linux shell. On Windows, use Windows Subsystem for Linux (WSL) and keep
the checkout on the Linux filesystem, such as under `/home`. GitHub Actions
uses the same Linux path for the API, data checks, and experiments.

## Set up the API and web app

Use Git, Make, and Python 3.12 or later for the API. The web app uses Node.js
22 in CI. Docker Compose is needed for the database and building demo.
Clone the public repository if you have not already done so:

```sh
git clone https://github.com/Thien-lee-44/SIMS.git
cd SIMS
```

From the repository root:

```bash
python3.12 -m venv apps/api/.venv
source apps/api/.venv/bin/activate
python -m pip install -e './apps/api[checks]'
make backend
```

Check that the API can answer requests:

```sh
curl --fail --silent --show-error http://127.0.0.1:8000/health
```

The reply is `{"status":"ok"}`. This check and the web page run without a
database or model key. The standard startup command serves the health check.
The API must explicitly enable the private evidence intake route. See the [evidence contract](../architecture/evidence_records.md).

Start the web app in a second shell and open the URL that Vite prints:

```bash
cd apps/web
npm ci
npm start
```

### Read saved logs and agent responses in the web app

Run `npm run build` in `apps/web`, then run the main API on loopback. Set
`SIMS_OPERATOR_WEB_DIR` to the absolute `apps/web/dist` path and set
`SIMS_OPERATOR_ACCESS_KEY` to a long random value. Open
`http://127.0.0.1:8000/#operator=<the-access-key>` on the same machine. Keep
the link private. The app stores the credential in session storage for this tab
and origin, and sends it in an Authorization header. Admin, Logs and Incident chat
reuse that session, including after a page reload. A different port or tab needs
its own sign-in. You can also select **Sign in** and enter this app's operator
access key. The app checks the key before saving the session. A denied session
clears its displayed records and shows the sign-in entry again.

To use **Logs**, configure `SIMS_LOG_READ_DATABASE_URL` with the separate
read-only PostgreSQL login, plus the matching `SIMS_LOG_SCOPE` and
`SIMS_LOG_SCHEMA`. Apply the access setup in the
[operational log guide](../architecture/save_incident_history.md#operational-logs).
The log API reads one scope, returns at most 200 events per page, and does not
send prompts or model replies.

In the Building `serve-demo` app, **Admin** automatically lists recent saved
building analyses from its configured demo database. Select an incident, then a
saved analysis. Search by incident or building ID and use pages for older results.
No extra review file is needed for these analyses. **Incident chat** lists saved
reports for the selected building and opens their checked map. Selecting a saved
incident does not start a simulation or a model call. Both lists are restricted
to the viewer's saved run records and building catalog.

The separate **Campaign response exports (optional)** section in Admin uses
`SIMS_RESPONSE_REVIEW_FILE`: one exact private `saved_replies/cases.ndjson`
written by a campaign response review export. Keep it outside the served web
directory; startup rejects a path inside it. The reader does not follow a
final-path symlink. It serves the saved structured output and review fields,
without requests or raw model replies. Leave this variable unset if there is no
compatible export; this does not hide the building analyses.

Logs require their read-only database settings. The routes require a loopback
request and the matching operator key. The Building demo's printed operator
link signs in to all three pages on that same origin; configure its log reader
before startup. One admin still needs this access check because the records are
private. No record becomes public when opening a page.

| Read route | Source and result |
|---|---|
| `GET /internal/operator/session` | Confirms the supplied operator key. Does not issue a credential or read records. |
| `GET /simulation/incidents` | Saved incident metadata in this demo workspace. Filter by `building_id`, `search` or `analysed_only`; use `limit` (at most 50) and `offset`. Order is last report time, then incident ID. |
| `GET /simulation/reports/{incident_id}` | Saved reports and their checked building map. |
| `GET /simulation/analysis/{incident_id}` | Saved B3 attempts for one incident, without calling a model. |
| `GET /internal/operator/logs` | Scoped `app_logs` events. Filter by `minutes`, `level`, `component`, `run_id` or `incident_id`; use `limit` and `offset` for pages. |
| `GET /internal/operator/reviews` | The configured private `model_response_review` NDJSON export. Filter by `search` or `outcome`; use `limit` and `offset` for pages. |
| `GET /internal/operator/reviews/{run_id}` | One saved response review, or 404 if that run is absent from the configured export. |

The review export includes run ID, configuration, Digital Twin condition,
scenario input, repetition, execution status, final outcome, accepted output or
unaccepted candidate, source observations, a handoff summary when available,
and B4 claim review when recorded. Failed or unfinished attempts can have no
final outcome. The export does not contain role history, the full validation
record, raw requests or replies, recorded step times, or building readings.
The Admin page marks these as unavailable. The original checked campaign
archive remains the source for those records; see
[inspect and export saved results](../run_guides/compare_with_and_without_digital_twin.md#inspect-and-export-saved-results).
An output's source reference does not itself prove that a claim is supported.
When opened from `serve-demo`, Admin also reads the current building incident's
saved analysis attempts through the existing `/simulation/run` and
`/simulation/analysis/{incident_id}` routes. It shows the stored status,
state versions, role and model-call counts, answer and recorded problems.
That section is absent on the main API, which has no building session.

## Set up PostgreSQL and run checks

Run `make start-database` from the repository root to start the database Docker
serves at `127.0.0.1:5432`. The [database guide](../architecture/save_incident_history.md#set-up-and-test-postgresql)
shows how to set `DATABASE_URL`, apply migrations, and check a separate test
database. Run `make stop-database` when you finish.

With the Python environment active, install the test and simulation extras
(`python -m pip install -e './apps/api[checks,simulation]'`). Use `make lint`
for lint and type checks and `make test` for the API suite. Benchmark-specific
dependencies are installed separately as described in the benchmark quickstart. The real PostgreSQL suite uses a disposable
database and a separate invocation. Follow the [benchmark quickstart](../run_guides/run_benchmarks.md)
for the commands, inputs and limits of each experiment. Choose an output folder outside
the checkout for raw replies, traces, and checkpoints. Check in reviewed
measurement summaries only.

## Set only the values your command needs

Use [the environment example](../../.env.example) for the names and defaults. Campaign commands read the selected shell variables first. An
exported empty value takes priority over a value in the `.env` at the root
of the repository. Migrations, PostgreSQL tests, operational logs, and the B1
check on Modal read from the shell.

Keep secrets in an ignored `.env` or a secret manager. Provide them through
the input method described by the command.

## Reach an existing Ollama service

The proposed Ollama connection uses only loopback. If Ollama runs on
Windows 11 outside WSL, use WSL mirrored networking so `127.0.0.1` reaches
that service. Keep port 11434 private. The proposed adapter rejects network
aliases and private network addresses. See the [Ollama check](../run_guides/check_qwen_in_ollama.md)
for its exact runtime and model limits.

<a id="run-the-full-checks"></a>

## Run checks on GitHub

The [PR workflow](../../.github/workflows/ci.yml) runs focused tests for the
changed files and related behavior. Shared files or unclear changes select
checks for every area. Migrations also select the database tests.
Changes to documentation alone skip the backend, database, and web jobs.
The **PR result** shows which checks ran and fails when a selected job fails,
is canceled, or is skipped. Update both links and documented command paths
when you move files.

Use [Full checks](../../.github/workflows/check_all.yml) for the complete
API, database, coverage, and web checks. Open
**Actions > Full checks > Run workflow** and choose the branch or commit.
Save the commit SHA with the result. The default is a GitHub-hosted runner.
The checks use test model responses.

<a id="set-up-the-wsl-runner"></a>

## Set up a WSL runner for manual checks

Choose **self-hosted** in **Full checks** to use a trusted WSL workstation.
Install Git, Make, Docker Engine, systemd, and the GitHub Actions runner in
an Ubuntu x64 WSL distribution. In the repository, open **Settings >
Actions > Runners > New self-hosted runner**. Keep the short-lived token out
of Git, logs, and shell history. Register the runner with the default
`self-hosted`, `Linux`, and `X64` labels. Keep its files under `/home` so
tests that start child processes stay within their time limits.

Run the listener as a systemd service with Docker active. Check `docker info`
and the runner status before starting a manual run. With one free listener,
jobs run one at a time. Stop the listener when it should stop taking jobs.

Use the same tool cache for listeners that run under the same Linux account. From
each runner installation, run the commands below once and restart the service.

```bash
sudo install -d -o "$(id -un)" -g "$(id -gn)" -m 0755 /opt/hostedtoolcache
printf '%s\n' 'RUNNER_TOOL_CACHE=/opt/hostedtoolcache' >> .env
```

The Python setup action uses archives built for `/opt/hostedtoolcache`. Keep
that path so child processes can find Python libraries. If the cache lacks
Python 3.12, let one listener install it before starting the rest.
