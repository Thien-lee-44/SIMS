# Check decisions in saved runs

Compare each saved decision with the [reviewed answer](score_with_expected_answers.md#read-the-current-answers)
for that case. The check covers the next decision category: recommend an
action, ask for information, or hand off to a person. The report keeps model
replies, accepted decisions, and stops under system rules separate. Permission
 to act and correctness of individual actions need separate evidence.

## Read the report

The complete comparison has 240 planned cells per repetition. It keeps failed,
timed out, cancelled, unfinished and missing attempts. Each cell uses the last
attempt in its checked retry chain, and stays unscored until its retry has a result.
The report gives the number of available, agreeing, disagreeing, and unavailable
results, with reasons for missing scores. A rejected reply can be read as a
candidate. Only a completed attempt with accepted content can have an accepted
output score.

The report shows the evidence, Digital Twin and procedure references supplied
by the model. These references show what the model cited. To measure conformance
or action correctness, compare against independently reviewed requirements and
sources. Two unknown results never count as agreement.

For B3 and B4, the export matches completed results from the same case,
Digital Twin condition, repetition, and shared settings. This match is a
comparison after the two runs; each workflow can run separately.

## Open a saved comparison

Use `campaign export --work WORK` for a prepared work area. The manual command
below takes the saved plans and explicit checkpoints. Choose a new output file
outside the checkout.

```sh
python -m incident_platform.experiments check-runs score \
  --repo "$PWD" --model-key MODEL_LABEL --repetition 1 \
  --native-plans /path/to/saved-plans \
  --observed-on-archive /path/to/on-checkpoint \
  --observed-off-archive /path/to/off-checkpoint \
  --runtime-config /path/to/runtime.json \
  --authority-directory /path/to/private-run-data \
  --bundle-directory /path/to/saved-files \
  --output /path/outside/checkout/decision-report.json
```

Leave out a checkpoint flag if that condition has no result. Supplied checkpoints
need the original private run files and installed database access. This read
path checks the saved sources and history without calling the model. See the
[run guide](../run_guides/compare_with_and_without_digital_twin.md#inspect-and-export-saved-results) for setup, and
[available measures](evaluation_measures.md) for the scope of each result.
