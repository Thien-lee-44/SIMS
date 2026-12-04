# AppleWorm comparison inputs

This folder contains the settings, three building designs and input checks used by the
AppleWorm experiments. Follow
[Run AppleWorm comparisons](../../docs/run_guides/run_appleworm.md).

| File | Purpose |
|---|---|
| `protocol.json` | Fixed cohort, random seeds, costs, thresholds and observation conditions. |
| `analysis_plan.json` | Paired statistical analysis and primary comparison family. |
| `designs/` | The two supplied building layouts and the structural test layout. |
| `input_reference.json` | SHA-256 checks of the scientific fields used by the model and scorer. |
| `depth_plan.json` | Exploratory comparison of one-step and two-step ranking and stopping. |

Generated training data, test observations, scoring answers, per-case results and event
logs are written to the selected output folder. Keep generated results, figures and
PDFs outside Git.

The optional external reference folder contains `report_reference.json` and
`report_case_checks.csv`, supplied with the separate results archive. Pass its path as
`--reference` to `run` or `depth` when a result comparison is wanted; `compare` requires
that argument. Without it, a run still produces results and tables, and the reference
comparison is marked `not_requested`.
