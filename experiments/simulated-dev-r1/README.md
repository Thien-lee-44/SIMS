# First B1/B2 simulated DEV engineering report

**Draft; simulated engineering only. No model-quality, superiority, operational
approval or final EVAL claim.** This is an executed pipeline/reproducibility
observation, not an experiment establishing the research hypothesis or a completed
P8 milestone. It is not the preregistered DEV ablation.

## Retained evidence

The actual campaign used installed `simulated-dev-uncertainty@r1`: a fake adapter
and an always-uncertain in-process assessor, with no external source authority,
network inference or paid model. Frozen per-case plans precede execution in the
retained schedule. Execution timestamps, failures, original command receipts and
all final registered run artifacts are retained, not reconstructed.

| Observation | B1 | B2 |
|---|---:|---:|
| Executed original attempts | 36 | 36 |
| Effective application handoffs | 36 | 36 |
| Accepted candidate content | 0 | 0 |
| Failed/cancelled attempts | 0 | 0 |
| Retries / missing cells / in-flight reservations | 0 / 0 / 0 | 0 / 0 / 0 |

Scope: two r2 DEV bases (`equipment-ahu-fan-fault-01`, `fire-smoke-room-01`),
six variants each (`clean`, `missing`, `delayed`, `duplicate`, `conflicting`,
`stale_irrelevant`), three repetitions of B1 and B2 per instance. The 36 complete
paired rows remain **unverified**, because shared declarations contain unresolved
factors. They are descriptive engineering rows, not 36 independent incidents or
proof of scientific comparability. No confidence interval, p-value or significance
claim is produced. Variant/repetition dependence and only two base scenarios
preclude an inferential conclusion here.

Each historical record reports one agent call and one `llm_calls` port call;
these are **fake adapter dispatches**, not real LLM requests. Tool/retrieval counts
are recorded as zero. Input/output tokens and provider latency remain `null`,
reason `not-reported-by-adapter`; provider cost remains `null`, reason
`the inference port reports no provider cost`. Recorded wall-clock durations are
pipeline observations, not real model latency. No cost estimate or latency/cost
aggregate is inferred. Original run counts do not include later offline checks.

Historical command receipts separately record these invocation-local counters:

| Command across all 12 cases | Fake dispatches | Assessor checks |
|---|---:|---:|
| Initial `run` | 72 | 936 (78 per case) |
| Completed `resume` check | 0 | 144 (12 per case) |
| Explicit `inspect` | 0 | 72 (6 per case) |

The initial run command includes checkpoint/inspection revalidation work; its
assessor counter is not the number of original model calls. The completed resume
check demonstrates zero redispatch in the original environment, not portable
resume authority for this reduced packet. These counters come from retained
`cases/*/receipts/*.stdout.json`, separate from immutable run-record usage.

Fresh reproduction performs 72 separately counted always-uncertain assessor
invocations, no reasoning dispatch. The analysis preserves its own
`offline_check_usage=not_measured_not_in_historical_usage`; the invocation counter
is not a measurement of tokens, latency or historical provider consumption.

The raw candidate diagnostic lane in the detailed analyses is not accepted
content. Every effective handoff has `output=None`, so accepted content remains
unavailable (`no_accepted_output_content`). Detailed arithmetic follows
[ADR 0020](../../docs/adr/0020-output2-development-analysis.md), solely as
provisional simulation diagnostics. This default report and reproduction stdout
intentionally omit accuracy and handoff-rate estimates. Missing SOP/action/MIR
oracle denominators are not invented.

## Reproduce from a fresh checkout

Install Python 3.12+ and the repository backend, then run from repository root:

```sh
python -m pip install -e './apps/api[dev]'
python experiments/simulated-dev-r1/reproduce.py --output /tmp/simulated-dev-analysis
python -m pytest -c apps/api/pyproject.toml apps/api/tests/test_simulated_dev_report.py
```

On Windows choose a new local output path instead of `/tmp/simulated-dev-analysis`.
The output directory must not exist. No credentials, service or network inference
are needed after dependency installation. The entrypoint extracts the pinned
packet into a fresh temporary directory, loads the installed profile, and invokes
`score_output2_archive` (including fresh `verify_acceptance_export`) for every
frozen plan. It does not trust stored validation flags, execute metadata command
strings, or use historical absolute paths. All twelve generated registered
`output2_dev_analysis@1.0.0` JSONs must equal the retained analysis bytes before
any output is written. This is reproducible analysis of historical execution,
not redispatch/recreation of run timestamps or IDs.

Review authority uses the actual two retained `DevelopmentReviewSource` receipts
`dev-gold-r2-review-a` / `dev-gold-r2-review-b`, rubric
`dev-gold-content-r1`, separate from content author `lehoangluan1`. The scorer
rechecks exact gold/scenario source binding and quorum. Original gold stays
`draft`; scope stays `automated_dev`, not designated-human or expert approval.
Review bytes and their hashes are pinned in the entrypoint and preserved in
`evaluation/dev_reviews/dev-gold-r2/`; source bytes are protected by repository
attributes. Already-converted source bytes fail rather than being normalized.

The retained [reproduction transcript](reproduction.txt) records the actual fresh
scoring output, every raw scenario/gold/review SHA-256 binding, and the separate
offline invocation count. It is diagnostic prose, not an additional wire artifact.

## Packet identities and limitations

SHA-256 below hashes **raw bytes**, with no JSON canonicalization:

- `campaign.zip`: `c4a164a1e102d5e766c88866ececbbe57250ea9f23f9f36a5535ccb168be08e1`
- `analyses.zip`: `6babf561a209a6c21bb3803185868512787752ae01a854d0cf5bcd7e2e5fd3f0`
- Inside campaign, `metadata/schedule.json`: `8850e438e58ed12529b552c949135f83e02698e90b17da8b8d14e5f7d796c0e5`

`campaign.zip` is the unchanged inspection packet: 12 final registered bundles
plus original metadata/receipts, with payload inventory in `INDEX.json`.
`analyses.zip` stores the exact twelve previously generated analyses without
reserialization. ZIP timestamps are packaging metadata only. Hashes establish
integrity, not semantic or operator authority. The packet intentionally omits
intermediate checkpoint chains and **does not grant portable resume authority**;
full original history is retained separately. Historical local paths remain
provenance, not prerequisites. No run, source, gold or review bytes were rewritten.

The reproducibility entrypoint was executed independently against extracted
bundles using accepted main `90226e7` scorer/profile semantics: all 12 analyses
matched exactly, 72 fresh offline calls, no inference dispatch. Automated tests
repeat this check on fresh temporary extraction and reject a corrupted packet.
The transport parser is pinned to this packet, not a new general-purpose archive
format or schema. No legacy output1 metrics/CSV or registered runtime contracts
change. Related work: #106, #96, #99, #111; these broader issues remain open.
