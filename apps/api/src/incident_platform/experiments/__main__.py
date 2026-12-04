"""Prepare, run and check experiments from one command."""

import argparse
import importlib
import sys

_COMMANDS = {
    "campaign": ("experiments.commands.campaign", "Prepare, run and export a comparison."),
    "batch": ("experiments.commands.batch", "Plan a batch or inspect its saved results."),
    "compare-digital-twin": ("experiments.commands.compare_digital_twin", "Compare Digital Twin results."),
    "check-case-sources": ("experiments.commands.check_case_sources", "Check source files used in a run."),
    "model-tool-runs": ("experiments.commands.model_tool_runs", "Prepare or check a model run with tools."),
    "check-model-installation": ("experiments.commands.check_model_installation", "Check the model installation."),
    "check-model-input-size": ("experiments.commands.check_model_input_size", "Measure model input size."),
    "paired-runs": ("experiments.commands.paired_runs", "Run or inspect a paired comparison."),
    "role-runs": ("experiments.commands.role_runs", "Run or inspect a role comparison."),
    "check-runs": ("evaluation.case_review_cli", "Review comparison results."),
    "compare-responses": ("evaluation.compare_responses", "Compare saved model responses."),
    "simulate-runs": ("experiments.runs.simulate_case_runs", "Run or check a scripted comparison."),
    "run-b1-on-modal": ("experiments.runs.modal_evidence_run", "Run B1 with the Modal provider."),
}

def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(
        prog="python -m incident_platform.experiments",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Commands:\n" + "\n".join(f"  {name:<24} {help_text}" for name, (_, help_text) in _COMMANDS.items()),
    )
    parser.add_argument("command", choices=_COMMANDS, metavar="command")
    if not args or args[0] in {"-h", "--help"}:
        parser.print_help()
        return 0
    name = parser.parse_args(args[:1]).command
    module, _ = _COMMANDS[name]
    run = importlib.import_module(f"incident_platform.{module}").main
    return run(args[1:]) or 0


if __name__ == "__main__":
    raise SystemExit(main())
