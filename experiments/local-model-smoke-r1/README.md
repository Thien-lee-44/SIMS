# First real local-model engineering smoke

**Real local model, not simulated; no model-quality, semantic-acceptance, tool-parity,
operational or EVAL claim.** Executed against implementation `c6c4fe2` with the
three actual implementation source-file SHA-256 values retained in provenance.
This is separate from the earlier exploratory generic JSON probe.

The plan and prompt were retained before exactly two original B1 clean-r2 DEV
attempts. There were no retries, paid-provider requests or postprocessing repairs.
Both actual provider calls completed; both attempts failed strict output1 validation
with `invalid_output`. Raw Markdown-fenced output is retained, including placeholder
identities and misnested fields. No accepted recommendation was produced.

| Base | Input tokens | Generated tokens | Generation ms | Pipeline ms | Outcome |
|---|---:|---:|---:|---:|---|
| fire-smoke-room-01 | 1089 | 190 | 32487 | 38022 | invalid_output |
| equipment-ahu-fan-fault-01 | 1052 | 195 | 32017 | 37062 | invalid_output |

These are two engineering observations, not latency distributions, evidence of
scientific comparability, or accuracy estimates. Tokens include the actual chat
template/generated EOS. Each run reports one agent/port call, zero tool/retrieval
calls and **null provider cost**; zero paid requests does not mean free compute.
Generation timing excludes startup, hashing and model load; pipeline timing includes
them. The fixed handoff-format prompt is not an unbiased decision-class evaluation.

`retained.zip` contains original plan/provenance plus the existing registered
config2/run2/manifest1/trace1 bundle, including original normalized evidence and
raw completions. No model weights/runtime are committed. ZIP SHA-256:
`9ad7729684a2f16a78b347f1c63ec6cf84d138f785b03e9c48908272c0edcad0`.
Hashes establish integrity, not provider or source authority. Historical local paths
are provenance, not prerequisites. The profile requires a pinned official Qwen
snapshot and separately installed runtime; their actual loaded file/runtime checks
occur in the worker, with settings and all required hashes in `provenance.json`.

Offline inspection (does not dispatch inference):

```sh
python -m zipfile -e experiments/local-model-smoke-r1/retained.zip /tmp/local-smoke-inspect
python -c 'from pathlib import Path; from incident_platform.experiments.pilot_archive import verify_batch_export_v2; print(verify_batch_export_v2(Path("/tmp/local-smoke-inspect/bundle")))'
```

Use a fresh extraction directory and verify the ZIP digest first. The archive has
no executable command metadata or portable resume authorization. Tests check its
exact digest, registered integrity, original failures and usage without any optional
SDK/model/network. [Invocation and limits](../../docs/experiments/local-model-smoke.md)
explain a **new** explicitly authorized two-call batch; inspection is not redispatch.
