"""Run the checked context comparison and rebuild saved outputs."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from .common import Redactor, load_json, project_hash, write_json
from .paths import input_plan_directory, output_directory, repository_root
from .settings import load_config, load_provider


def parser() -> argparse.ArgumentParser:
    command = argparse.ArgumentParser(description="SIMS Digital Twin context comparison")
    command.add_argument(
        "--root", type=Path, required=True, help="Experiment folder outside the repository"
    )
    command.add_argument("--config", type=Path, default=Path("configs/protocol.json"))
    sub = command.add_subparsers(dest="command", required=True)
    generate = sub.add_parser(
        "generate", help="Generate and check the original inputs; no API call"
    )
    generate.add_argument(
        "--inputs",
        type=Path,
        default=input_plan_directory(),
        help="Directory containing the checked input plan",
    )
    for name, help_text in (
        ("doctor", "Check packages, files and model settings without making API calls"),
        ("prepare", "Download the checked public encoder and build context indexes"),
        ("validate", "Check all cases, labels and input hashes"),
        ("self-test", "Run focused program checks with fixed replies; no paid model calls"),
        ("check-api", "Send one small model API request using the configured key and budget"),
    ):
        sub.add_parser(name, help=help_text)
    smoke = sub.add_parser("smoke", help="Run calibration cases using the configured model API")
    smoke.add_argument("--out", type=Path, default=Path("results/calibration"))
    smoke.add_argument("--cases", type=int, default=24)
    run = sub.add_parser("run", help="Run the checked case schedule once with all six methods")
    run.add_argument("--out", type=Path, default=Path("results/comparison"))
    for name, description in (
        ("resume", "Continue unfinished schedule entries"),
        ("score", "Score all saved and planned attempts without calling the model"),
        ("export", "Write tables, figures and a redacted results archive"),
        ("estimate", "Estimate cost from a saved calibration run"),
    ):
        item = sub.add_parser(name, help=description)
        item.add_argument("--run-dir", type=Path, required=True)
    summary = sub.add_parser("summarize", help="Pool checked saved results across runs")
    summary.add_argument("--run-dir", type=Path, action="append", required=True)
    summary.add_argument("--out", type=Path, default=Path("summary"))
    return command


def _path(root: Path, value: Path) -> Path:
    return value.resolve() if value.is_absolute() else (root / value).resolve()


def generate(root: Path, inputs: Path) -> dict[str, object]:
    from .dataset import check_input_files, generate_data

    if (root / "data").exists() or (root / "configs").exists():
        raise ValueError(
            "Choose a new experiment folder; existing data and settings are not replaced."
        )
    source = inputs.expanduser().resolve()
    names = ("protocol.json", "selection.json", "input_checks.json", "budget.example.json")
    for name in names:
        if not (source / name).is_file():
            raise ValueError(f"Input plan file not found: {name}")
    root.mkdir(parents=True, exist_ok=True)
    (root / "configs").mkdir()
    for name in names:
        shutil.copyfile(source / name, root / "configs" / name)
    generated = generate_data(root)
    check = check_input_files(root, root / "configs/input_checks.json")
    if check.get("ok") is not True:
        raise ValueError("Generated input bytes differ from the checked input plan.")
    record = {
        "ok": True,
        "generated": generated,
        "input_check": check,
        "source_hash": project_hash(root),
        "model_api_calls": 0,
    }
    write_json(root / ".state/generated_inputs.json", record)
    return record


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    redactor = Redactor()
    try:
        root = output_directory(args.root)
        try:
            settings = load_provider(root, require_key=False)
            redactor = Redactor((settings.api_key,))
        except (ValueError, OSError):
            pass
        from . import runner

        config_path = _path(root, args.config)
        if args.command == "generate":
            result = generate(root, args.inputs)
        elif args.command == "doctor":
            result = runner.doctor(root)
        elif args.command == "prepare":
            result = runner.prepare(root)
        elif args.command == "validate":
            result = runner.save_data_check(root)
        elif args.command == "self-test":
            process = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "tests/experiment_runs/digital_twin"],
                cwd=repository_root() / "apps/api",
                check=False,
                env=dict(os.environ, DT_BENCHMARK_TEST_CACHE=str(root / "cache")),
            )
            return process.returncode
        elif args.command == "check-api":
            result = runner.check_api(root, load_config(config_path))
        elif args.command in {"smoke", "run"}:
            result = runner.run_study(
                root,
                load_config(config_path),
                output_directory(_path(root, args.out)),
                split="calibration" if args.command == "smoke" else "evaluation",
                smoke_limit=getattr(args, "cases", 24),
            )
        elif args.command == "resume":
            folder = output_directory(_path(root, args.run_dir))
            metadata = load_json(folder / "run.json")
            result = runner.run_study(
                root,
                load_config(config_path),
                folder,
                split=metadata["split"],
                smoke_limit=metadata.get("smoke_limit") or 24,
                resume=True,
            )
        elif args.command == "estimate":
            result = runner.estimate(root, output_directory(_path(root, args.run_dir)))
        elif args.command == "summarize":
            from .summary import summarize_runs

            result = summarize_runs(
                root,
                [_path(root, folder) for folder in args.run_dir],
                output_directory(_path(root, args.out)),
            )
        elif args.command == "score":
            from .scoring import score_run

            result = score_run(root, output_directory(_path(root, args.run_dir)))
        else:
            from .reports import export_run

            result = export_run(root, output_directory(_path(root, args.run_dir)))
        print(json.dumps(redactor.value(result), ensure_ascii=False, indent=2, allow_nan=False))
        return 0 if result.get("ok", True) else 4
    except KeyboardInterrupt:
        print("Stopped. Use resume to continue unfinished attempts.", file=sys.stderr)
        return 130
    except (ValueError, TypeError, OSError, RuntimeError, ImportError) as exc:
        print(
            json.dumps(
                redactor.value({"ok": False, "error": type(exc).__name__, "message": str(exc)}),
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
