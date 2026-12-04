# Compare results from paired runs

When two test runs share a case, compare them as a pair. This command
shows how the result changes across the eight case bases. It uses an explicit
input file. The input supplies the settings and measurements for the calculation.

The code is `incident_platform.evaluation.paired_run_stats`. It runs without a provider
or access to the original sources.

## Run the calculation

From the repository root, with the ordinary backend dependencies installed:

```sh
PYTHONPATH=apps/api/src python -m incident_platform.evaluation.paired_run_stats_cli \
  --input declared-input.json --output new-arithmetic-report.json
```

`declared-input.json` must be a `paired_case_input` record. It contains measurements and settings supplied for the calculation.
The command fails for existing output paths and malformed inputs. Inspect the exact
`primary_status` and `unavailable_reasons`: successful calculation/serialization can
still yield an unavailable primary estimate. It never prints a quality verdict.

APIs: `load_paired_input`, `analyze_paired_runs`, `serialize_paired_analysis`,
`load_paired_analysis`. The last verifies reproducible arithmetic. Check the measurement sources separately.
The report keeps its complete input, all expected pairs, nulls/reasons, attempt
lineages, contributor counts, eight base effects, eight leave-one-base-out values,
and the exact bootstrap index plan. It reports right-minus-left in original units;
`direction` is interpretation metadata, not a sign flip.

`project_paired_analysis_tables` shows a checked report in read-only Python tables. It keeps every planned cell, factor reason, attempt ID,
measurement availability, base effect and interval limitation. Its attempt table keeps every failed or cancelled retry and links it to the
previous attempt. The outcome calculation uses the last attempt. A separate reservation table keeps admitted but
unobserved run/retry identities without relabeling them as attempts, failures or zero
measurements. It adds no median,
stratified estimate, composite score, persisted format or authority claim. Those
unresolved presentation decisions are proposed separately in the draft release plan for paired results.

Executable hand-checkable test data are in `apps/api/tests/evaluation/test_paired_efficiency_report.py`:

```sh
cd apps/api
pytest -q tests/evaluation/test_paired_efficiency_report.py
```

The table view is checked by `tests/evaluation/test_paired_result_tables.py`.

For eight base effects 0,1,…,7, the mean is 3.5 and without the first case the mean is 4.
For three repetitions with values `10*base + condition_index + repetition`, equal
nesting gives 39.5, not 144 independent observations. A failed attempt with three
calls followed by a successful retry with seven calls contributes ten cumulative
calls, while the outcome comes from the final tip. If the first usage is unknown,
the cumulative usage remains null. Missing one planned cell blocks the primary
mean/interval rather than silently selecting the remaining 47 cells.

Actual paid amounts, if supplied as declarations, use exact decimal strings with
`cost_basis=actual_billed` and matching currency per measurement; no estimated cost
adapter exists. Monetary statistical effects are floating-point approximations;
kept original and cumulative amounts are exact decimal strings.

## How to read the results

- The calculation gives each of the eight case bases the same weight.
- Read success values from the input. Use zero for an explicit failure and null
  for an unknown outcome or measurement.
- The descriptive analysis in the decision on comparing replies with accepted decisions has no intervals.
