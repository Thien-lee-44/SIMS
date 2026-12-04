# Interactive incident benchmark

Compare incident reasoning with a simulated source environment. Each workflow
can request information, wait for a record to arrive, and record a reporting
action. The environment returns time-stamped source records and receipts. The
benchmark runs independently of the SIMS application. The
[incident architecture benchmark](../incident_architecture_benchmark/README.md)
uses a different, fixed-source experiment.

## Study profiles

| Profile | Matched cases | Planned runs | Source policy |
| --- | ---: | ---: | --- |
| `expanded_cases` | 48 | 144 | Original expanded tool policy |
| `shared_action_context` | 52 | 156 | Same executed-action context for all workflows |
| `new_operating_situations` | 120 | 360 | Same workflow code as the shared-context study, with different cases and group budget rules |

Every matched case has one run per workflow. B1 carries a model-written note
and B2 carries structured memory. B3 carries structured memory across a fixed
role sequence. The source environment, tool access, model settings and limits
are shared by all workflows within a profile. A reply can choose up to two
actions against the information available when the reply was requested. A
tool result can inform the next reply. Evidence received later stays outside
earlier requests.

Each profile includes the checked source code, synthetic world files and the
shared evidence rubric. The [profile catalog](profiles.json) identifies the
original plan and workflow checksums. The public study schedules retain source
paths, registered case order, split and work assignment. Review packets and
the records that link them to individual runs stay in private storage.

## Check and run with fixed replies

Use Linux or WSL with Python 3.12 or later. Run these commands from this
directory:

```sh
python3.12 benchmark.py
python3.12 benchmark.py scripted-run --profile expanded_cases
python3.12 benchmark.py scripted-run --profile shared_action_context
python3.12 benchmark.py scripted-run --profile new_operating_situations
python3.12 -m unittest discover -s tests -v
```

The first command verifies every copied source checksum and every matched
case. The fixed-reply commands exercise the original runner, tool environment
and reply contract for one case in all three workflows. These checks need no
credential, provider SDK or network.

## Run an approved complete study

To launch a full study, obtain the authorized complete archive separately.
That archive includes the original manifest and the private reference files
used by the receipt evaluator. Use the source modules shipped with the
archive and check their original manifest checksum against `profiles.json`.
The public source schedule is for inspection and offline checks. It carries
no live authorization or reference data.

From the complete study directory, create a Python 3.12 environment and
install the pinned provider packages from `requirements-provider.txt`. Run
the launcher's offline preflight:

```sh
python -m interaction_study.expanded_launcher --root .  # expanded cases
python -m interaction_study.study_launcher --root .    # shared context or new situations
```

A paid launch needs fresh approval for its exact manifest, payload,
destination, model settings and aggregate budget. Use the designated launcher
with `--live --phase all --confirmed-manifest APPROVED_SHA256 --credential-file PRIVATE_FILE`
only after that approval. The credential file is supplied by the operator.
Keep it outside the repository. The historical launchers require the exact
manifest checksum and enforce their study-specific budget and retry rules.
Store generated run records with their authorized study.

## Grade and review a saved trace

Use the receipt evaluator with an explicitly supplied, authorized reference
file for the same matched case. The command checks the selected profile
before loading its evaluator. It keeps the result outside the repository
and has no reference fallback.

```sh
python3.12 benchmark.py score --profile shared_action_context \
  --trace /path/to/private/trace.json \
  --expected-answer /path/to/private/reference.json \
  --output /path/to/private/receipt-check.json
```

Use the offline blind-packet command to give reviewers the source information,
recorded tool actions and receipts, and report text without the runner's
workflow metadata. The command generates a new review ID. Keep your mapping
outside the review packet and repository. Check report text for any mention of
workflow identity before distributing the packet. The blind command makes
generic review packets. It does not recreate the original review allocation
or case order, which used a fixed hash order and alternating assignment.

```sh
python3.12 benchmark.py blind --trace /path/to/private/trace.json \
  --output /path/to/private/review.json
```

Apply the [common rubric](profiles/shared_action_context/RUBRIC.md) to
supported findings, coverage, actions and execution. Cite observations
available at each decision and distinguish a proposed action from a successful
receipt. Report missing final text and unmatched runs explicitly. Compare
workflows within matched cases, and keep the profile and case-family limits
visible. Receipt checks do not establish semantic correctness.
