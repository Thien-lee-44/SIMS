# DT100 paired retrieval reproduction (r2)

This opt-in exploratory harness preserves the four Python modules of the
released DT100 r2 archive byte-for-byte. It is not part of SIMS runtime,
B1–B4, deterministic DT benchmark acceptance, or the held-out evaluation.
It does not change an application adapter, shared schema, or approved metric,
and no live results are included.

## Setup

Use WSL on Windows, or a Linux shell. From the repository root, reuse the existing API
virtual environment, or create it once with Python 3.12:

```bash
python3.12 -m venv apps/api/.venv
apps/api/.venv/bin/python -m pip install -e ./apps/api
```

The harness needs the API package and the two checked-in synthetic DT files;
it does not need PostgreSQL or a Windows key dialog on Linux. To inspect
arguments without sending any provider request:

```bash
apps/api/.venv/bin/python -B experiments/dt100-paired-r2/run_dt_benchmark.py --help
```

## Run with one selected model

Run both arms against the same model and settings. These commands send
synthetic graph or question payloads to your chosen service and may incur
charges. On WSL, the runner opens a masked Windows key dialog by default. On other
Linux installations, supply an environment variable from your credential
manager with `--key-env SIMS_BENCHMARK_API_KEY` (or use `--no-key` on
loopback). Choose a trusted endpoint; never put credentials in the URL or
command.
Use a new output directory for a new provider, model, or settings.

**OpenAI-compatible Chat Completions**

```bash
apps/api/.venv/bin/python -B experiments/dt100-paired-r2/run_dt_benchmark.py \
  --repo "$PWD" --live --protocol openai-chat \
  --endpoint 'https://YOUR-HOST/v1/chat/completions' --model 'YOUR-MODEL-ID'
```

Use your provider's exact Chat Completions URL and model ID. The
`--chat-token-field max_completion_tokens` option is available for endpoints
that require it. `--no-key` is restricted to loopback OpenAI-compatible
endpoints (for example, a local model server). The script refuses redirects.

**Gemini (optional)**

```bash
apps/api/.venv/bin/python -B experiments/dt100-paired-r2/run_dt_benchmark.py \
  --repo "$PWD" --live --protocol gemini --model 'YOUR-GEMINI-MODEL-ID'
```

All 100 pairs are scheduled by default. A full run can issue up to 300 initial
requests plus transient retries (default two per request; restrict with
`--transient-retries 0` if needed). Use `--batch-size N` to run only the
next N unfinished pairs in a session. Use the same command/settings with
`--resume "/absolute/path/to/the/printed/run-folder"` to resume; completed
arms are not dispatched again. Keep the run directory private and outside Git.

## Interpret and retain

The JSON arm reads the same visible graph facts without a graph tool. The
DT arm chooses a fixed typed selector, runs SIMS `select_graph()`, and
returns a model answer grounded in the observed native result. This is
not open-ended Cypher generation or incident-decision scoring.

All cases use one synthetic DEV snapshot: 13 original fixtures plus 87
distinct supplemental queries with independently computed SQLite references.
Across 100 cases: 60 locations, 23 ancestor lookups, 12 single-hop relation
lookups, and five dependency queries. There are 91 resolved cases and nine
edge cases. The payloads exclude reference answers and exclude out-of-scope
entities and edges. Query counts are not independent buildings.

Read `score.json` with `manifest.json`, `requests.jsonl`,
`arm-observations.jsonl` and the original response files. The report records
Exact Match over all output fields, entity/edge micro-F1, individual stage
and status/location/diagnostics results, incomplete coverage, and detected
model-version drift. HTTP failures remain visible as unscored requests;
comparisons use completed pairs. Exact r2 code, available usage and requested
settings are recorded; detected model-version drift prevents a comparable
interpretation and an absent version report does not attest a pinned revision.
Do not add keys, raw provider responses, or generated runs to source control.

Methodology is adapted from [Graph-DT-GPT §4.3](https://api.repository.cam.ac.uk/server/api/core/bitstreams/ef19620c-2190-4f89-bb44-768826464ed0/content#page=11)
and [BuildingQA §4.2](https://doi.org/10.1145/3736425.3770097); this harness
does not implement BuildingQA's column-alignment stages.
