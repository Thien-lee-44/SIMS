# Check B1 runs

B1 gives one agent the evidence accepted for that run, in delivery order.
The selected case gives the runner the events and their times. The model
sees the evidence and the incident and run IDs. Expected answers, condition
labels, and other scoring data stay outside the request.

## Run B1 in a comparison

Use [the campaign guide](../run_guides/compare_with_and_without_digital_twin.md) for case
comparisons. `campaign run` selects B1, the case and the Digital Twin condition
from the saved plan. The [case runner](../../apps/api/src/incident_platform/experiments/runs/run_case.py)
checks the source settings, sends the allowed evidence and validates the reply.
B1 uses evidence directly. B2–B4 use incident state.

## Check an installed model or the Modal connection

The [installed-model check](../run_guides/check_model_installation.md) and the
Modal check use
[`run_checked_evidence_batch`](../../apps/api/src/incident_platform/experiments/runs/run_evidence_cases.py).
It checks the full case input and settings before making a call. It tracks
attempts separately, including each retry. The model receives a fixed prompt
and the delivered evidence. The output check verifies the run and incident IDs
and the required response fields. An invalid reply stays recorded as a failure.

`save_evidence_results` in [the archive writer](../../apps/api/src/incident_platform/experiments/storage/evidence_archive.py)
saves the plan, the result for each attempt, trace and original replies. It
lists the files and their SHA-256 hashes. `check_evidence_run_archive` checks
the original inputs and outcomes before a report reads them.

A repeat delivery with the same evidence ID is recorded once by intake. A
copy with a different ID stays visible as separate evidence. The copy rule
explains how the score counts those citations. See the [first model check
results](../run_guides/first_model_check.md) for the observed timing
and output checks from that limited run.
