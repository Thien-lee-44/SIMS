# System Architecture

An incident can have late, missing, or conflicting reports from several sources.
SIMS keeps the evidence and the state of the incident, checks proposed actions
against Standard Operating Procedures (SOPs), and adds relevant building context
from the Digital Twin. The system recommends actions or asks an operator to
decide. It does not control equipment.

## Primary boundaries

| Area | Where to look | What it does |
|---|---|---|
| Web shell | [`apps/web`](../../apps/web) | Runs the current web entry point. |
| API | [`apps/api`](../../apps/api) | Builds the app and installs its services. Set up the private evidence route before sending scenario evidence. |
| Evidence and state | [`evidence`](../../apps/api/src/incident_platform/evidence), [`ingestion`](../../apps/api/src/incident_platform/ingestion), [`state`](../../apps/api/src/incident_platform/state) | Checks reports and applies state changes. The state engine manages the incident state. |
| Sources | [`scenarios`](../../scenarios), [`sops`](../../sops), [`digital_twin`](../../digital_twin) | Keep case inputs, procedure records, and building data separate from run code. |
| Workflows and runs | [`agents`](../../apps/api/src/incident_platform/agents), [experiment code](../../apps/api/src/incident_platform/experiments), [run data](../../run_data) | B1 uses evidence directly. B2 uses structured state. B3 runs a fixed order of roles. B4 can choose the next step within set limits. |
| Output checks | [`output`](../../apps/api/src/incident_platform/output) | Checks format and source references, and checks whether cited sources support required claims. |
| History and traces | [`persistence`](../../apps/api/src/incident_platform/persistence), [`tracing`](../../apps/api/src/incident_platform/tracing) | Saves accepted changes and records steps in a run. A trace can explain a decision. State history and saved commit records show which changes took effect. |

## Run code and saved data

The `experiments` package has one command entry point. `commands` reads the
arguments, `plans` prepares the cases and limits, `runs` carries out the plan,
`sources` checks access and reads the selected data, and `storage` reads and
writes run records. The `evaluation` package checks results after the run. Read
the [run guides](../run_guides/) for experiment commands.

The `run_data` directory holds selected inputs, source profiles, and past results.
Keep new results in a separate work folder outside the checkout.

See the architecture decisions for the reasons behind shared
rules and the [documentation index](../README.md) for setup and research sources.
