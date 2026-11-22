# Fixed B3 engineering smoke r1

One actual **simulated** DEV execution, produced by runtime revision
`c0a2630` using `incident_platform.experiments.role_cli`. No live model,
paid API, human/domain approval, quality score or B2/B3 comparison is claimed.

`smoke.zip` retains exact checkpoint0 (unexecuted plan), checkpoint1
(reservation), checkpoint2 (actual outcome), and original run/resume/inspect CLI
observations. Application checkpoint-authority receipts are deliberately excluded:
importing this bundle grants **inspection only**, not permission to resume it.

- Scenario: `fire-smoke-room-01@r2`, `clean`, one repetition.
- Run: `e63a35abdf8a435690de6d9dcd3fd4e9`.
- Actual ingestion: State0 → State4, four evidence registrations.
- Actual fixed workflow: five role/provider calls, two source-material tool reads.
- Outcome: conservative human handoff; material claims are **uncertain** and no
  recommendation is accepted. Provider tokens, provider latency and cost are
  unavailable, not zero.
- Fresh-process resume and archive inspection: zero provider dispatches.
- Final inspection replays five recorded calls; this is historical consistency,
  **not five fresh semantic verifications**. Source/tool/State gates run through
  independently installed application owners; application State is not promoted.
- All source, config, request/result, output/validation, State and trace bytes are
  retained. The simulated profile selects no SOP/DT; their source-owner paths are
  covered separately by executable tests, not claimed as measurements in this run.

SHA-256 of `smoke.zip`:
`8a9630e9ef4815bde787afef07d28aaf1377d50e48daad5ee8edc9024d028724`.
Final `manifest.json` SHA-256:
`4bc214ea541a5a69acae507703520d92412cebbbf8e1b8e6ee76fc2ac66c10ff`.

## Inspect retained bytes

From the repository root (Python 3.12 and backend dependencies installed):

```sh
python -m zipfile -e experiments/simulated-b3-r1/smoke.zip /tmp/b3-retained
PYTHONPATH=apps/api/src python -m incident_platform.experiments.role_cli inspect \
  /tmp/b3-retained/bundles/checkpoint-00000002 --scenarios scenarios
```

## Repeat independently without spending

Choose fresh application-owned directories. Run the identical command twice to
exercise initial execution and independently installed receipt-based restart:

```sh
PYTHONPATH=apps/api/src python -m incident_platform.experiments.role_cli simulate \
  --scenarios scenarios --bundles /tmp/b3-repeat/bundles \
  --checkpoint-store /tmp/b3-repeat/authority
```

The first invocation dispatches five simulated calls; the second dispatches none.
Run IDs and execution timings differ. Compare exact source/config identities,
State continuity, call cardinality and conservative outcome—not wall-clock bytes.
This is a runnable P3/P6 integration slice, not full phase acceptance or final EVAL.
