# Check saved model runs

Use this command to check attempts, retries and usage in an earlier model
benchmark archive. Provide the exact saved plan, case catalog and starting
time from the run. The command regenerates the selected scenario and
checks its identity before reading the archive. It runs without a database or
model call.

From the API Python environment:

```sh
python -m incident_platform.evaluation.benchmark_accounting_cli \
  --directory /path/to/archive \
  --plan /path/to/run-plan.json \
  --scenarios /path/to/scenarios \
  --replay-origin '2026-10-20T08:00:00+00:00'
```

Replace the example timestamp with the start time saved in the plan. The JSON
shows the planned cells, attempt statuses, retry links, and total usage. A
retry with no saved result stays open in the report. Unavailable measurements stay unset with their
original reasons. Call reservations are recorded separately from calls made.
The command stops on an invalid archive and reports the error category without
printing private file contents.

Use the [campaign guide](../run_guides/compare_with_and_without_digital_twin.md#inspect-and-export-saved-results)
to read results from current runs.
