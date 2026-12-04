# Reference answers and scoring

Reference answers say what the evidence supports in each test case. Use them
after a run to check its next decision. The runner gives the model only its
assigned evidence, state, and tool results. Keep the answers, review records,
and scoring rules outside the scenario and model input.

## Read the current answers

The [expected answers](../../evaluation/expected_answers/) cover 48 cases:
eight base cases with six evidence conditions each. File names describe the
case and condition. The current comparison uses 30 of these cases. Each answer
identifies its exact case and source, the evidence it needs, any conflicts or
missing information, and the expected next decision.

The full set contains 10 recommendations, 19 handoffs, and 19 requests for more
information. It includes 37 cases with missing mandatory information and 8
with an unresolved conflict. These counts describe the written answers.

The scoring reader checks the current answer package, the exact source
files, and two independent reviews. Each review uses the case name and the
SHA-256 of the answer and scenario.

The current source set is ready for comparison planning. Scoring by the
expected next decision requires two new independent reviews of all 48
answers. Until then, the campaign and export show run results with scores marked
as unavailable. The score command requires the two reviews.
B4 run approval is separate and applies to a specific plan. Approval
of a real action requires separate evidence and authority.

## Give copied evidence the same citation credit

The answer lists which delivered evidence items have the same content. The
reader checks that every delivered item belongs to exactly one group. It
rejects missing items, duplicate group members, and IDs from another case.
When an item was copied, the original and the copy are one group. Each other
item goes in a group by itself.

For citation precision, divide the number of cited groups that are relevant by
the number of cited groups. If there are no citations, the precision is 1 when
there are also no relevant groups, and 0 otherwise. For citation recall, divide
the number of required groups cited by the number of required groups. Recall is
1 when no groups are required. The output check still verifies each actual
citation ID against the evidence the run received.

## Decide what a score can show

- A decision agrees when its category matches the reviewed answer. The [decision
  report](check_saved_decisions.md) keeps candidate replies and accepted results
  separate. An accepted result needs the original output check and a completed
  attempt. Unavailable answers, failed attempts, and missing replies stay visible.
- The conflict check requires at least one citation from each expected side. One
  reported conflict can match at most one expected conflict. The missing
  information check compares whether the output found a required item was absent.
  Item-level coverage needs a reviewed list of the expected items.
- Keep retries in the run record. Use the last settled attempt in each retry chain
  to compare decisions, and all measured attempts to count resource use. Leave
  unavailable counts or scores empty and give the reason.
- For a comparison, join runs using the case, condition, repetition, and the
  actual shared settings. See the [comparison rules](../architecture/compare_runs.md).
- Source references show what the model cited. Procedure conformance, support for
  an action, and permission to act need separate checks. See the
  [available measures](evaluation_measures.md).

## Recorded checks

An early check covered 12 cases from two bases. At that point 12 of 144 planned
case variants existed, and the named reviewer had approved zero answers. A
separate automated review subsequently accepted the 12 answers for tests with
made-up cases. This did not approve the full evaluation set.

The [added-case intake summary](https://github.com/Thien-lee-44/smart-incident-management-system/blob/d16e7418e6306ff210699061c7dbfb696669137c/run_data/measurements/reports_for_added_cases.json)
records 36 in-memory runs and 174 accepted evidence items. That check measured
intake behavior with no model calls. The
B1 and B2 results describe the
separate scoring check with scripted replies.
