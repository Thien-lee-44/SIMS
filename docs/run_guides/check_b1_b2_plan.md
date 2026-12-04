# Check the plan for a B1 and B2 comparison

**Status:** Draft for #106.

A B1 and B2 comparison needs the same reviewed cases, model and settings for
both configurations. Check the complete plan before requesting a run.

`preflight_paired_b1_b2` inspects a saved and locked `BenchmarkPlan` without
dispatching inference or reading installed source services. It fails closed unless:

- the caller supplies the exact reviewed scenario cells and ordered repetition set;
- every expected cell contains exactly one B1 and one B2 configuration;
- both arms keep resolved config/shared-factor identities and the same randomness,
  single-agent resources and complete common factors;
- the plan contains no B3/B4 configuration or unreviewed extra/missing cell.

The result reports planned attempts and the highest possible counts of model calls and tool requests
from the fixed settings. Use these limits to decide whether a run can start.
Read actual usage from the run record and cost from the billing source.

## Proposed first set of runs

The proposed first check uses twelve independently reviewed sample
cells with repetitions `(1, 2, 3)`: 72 planned attempts, 36 per arm. This proposal
should be admitted only after the exact scenario list, reference answers and review status, B1/B2 settings, chosen provider and model, and spending limit are recorded together.
The preflight deliberately has no defaults for those cells or repetitions.

Recommended decision order:

1. approve the twelve cases and record their reviews;
2. approve one common provider/model/settings profile and the monetary or zero-paid
   execution ceiling;
3. build and check the complete B1/B2 plan;
4. keep all planned cases and the state of each attempt;
5. apply only approved #96 metrics and #99 case reports, keeping unavailable
   values and the count each rate uses.

Passing this preflight does not authorize execution, establish source comparability,
approve reference answers or measures, or make the later result advisor-reportable. Those remain the
separate acceptance gates in #95, #96, #99 and #106.
