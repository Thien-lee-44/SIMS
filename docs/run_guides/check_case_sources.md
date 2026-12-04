# Check the source paths on the expanded case set

This check asks whether the same evidence leads to the same source findings in two paths. One path reads evidence records directly. The other starts from the shared incident state. Both paths use the same Digital Twin data and check the same Standard Operating Procedure (SOP) steps.

The set uses eight base incidents and selects 30 variants: 15 fire or smoke and 15 equipment or utility cases. It includes five cases for each condition: clean, missing, delayed, repeated, conflicting, and out-of-date or unrelated evidence. Cases from the same base are related. Case selection uses the source records alone.

## Run the source check

From the repository root, use the Python environment from [Run SIMS and its checks](../operations/run_sims.md):

```bash
out="$(mktemp -d "$HOME/sims-source-check-XXXXXXXX")"
python -B -m incident_platform.experiments check-case-sources \
  --repo "$PWD" --output "$out/source-check.txt"
```

Choose a new output file outside the checkout. The command checks the chosen source profile and original scenario, SOP, and Digital Twin links. It runs the existing intake code and compares the recorded SOP findings and ordered evidence hashes. The report keeps all rows. A row that differs or cannot be checked makes the command return a nonzero exit code.

## Read the result

An equal row means the source paths agree. To judge correctness, check against independent reference answers. This command uses no model, API key, database, operator decision, or reference answers. Use it to check sources before making a recommendation or scoring a B1–B4 run. See the [source profile check](check_case_source_settings.md) for the original report over 48 variants.

Use the [full B1–B4 run guide](compare_with_and_without_digital_twin.md) for the comparison with Digital Twin access on and off. The runner checks the sources, settings, and approvals for that run. Score the final decision against reviewed answers.
