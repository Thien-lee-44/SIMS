# DEV30 native source replay

A development-only selection of 30 variants from the eight committed DEV8 scenario
bases: 15 fire/smoke, 15 equipment/utility, and five cases each for clean, missing,
delayed, duplicate, conflicting and stale/irrelevant evidence. Variants from the same
base are related; this is not 30 independent incidents or held-out EVAL. Selection
does not use model output or gold labels.

## Run from a current SIMS checkout under WSL

With Python 3.12 or newer, from the checkout root:

```bash
python3.12 -m venv apps/api/.venv
apps/api/.venv/bin/python -m pip install -e ./apps/api
out="$(mktemp -d "$HOME/sims-dev30-XXXXXXXX")"
apps/api/.venv/bin/python -B -m incident_platform.experiments.dev30_replay \
  --repo "$PWD" --output "$out/dev30-source-replay.txt"
```

If the project environment is already installed, skip the first two commands.
The output path must not already exist and must be outside the checkout.

The command checks the pinned DEV8 source profile and the original scenario, SOP
and Digital Twin (DT) bindings, then runs the existing scenario ingestion and SOP
v2/DT source services in both raw-evidence and State representations. Both branches
have the same DT. It compares typed SOP findings and canonical evidence digest
sequences. Unavailable or mismatched rows remain visible and cause a nonzero exit.
An equal row means the two source paths agree, not that the answer is independently
correct, that DT improved it, or that a recommendation was accepted.

No API key, model, PostgreSQL, operator action or gold reader is used. This is not
a B1–B4 run and does not measure recommendation quality, provider usage or latency.
The [DEV8 profile](../dev8-source-profile-r1/README.md) still has its original
48-case report and output schema.

## Live benchmark boundary

The [full B1–B4 campaign runbook](../../docs/experiments/dev30-campaign-operations.md)
describes the separate 240-cell DT-on/off operator matrix, source preflight and
archive inspection. Its new commands are unverified, and full native DEV30
execution remains blocked on versioned source/receipt/output adoption. This
source-only replay is not a replacement for that campaign.

The existing native profile is not a DEV30 live profile. Do not reinterpret its
single-target/v1 sources as this v2 source inventory or bypass its verifier to get
a score. See [remote-provider readiness](../../docs/experiments/common-modal-readiness.md)
for settings attestation, profile review and budget requirements, and the
[draft native B4 proposal](../../docs/plans/b4-native-benchmark-adoption-proposal.md)
for routing/terminal and matched execution gates. Terminal/action/handoff scoring
requires an independent, approved oracle; this replay does not designate pilot gold
as that oracle.
