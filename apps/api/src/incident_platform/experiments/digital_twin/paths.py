"""Find checked experiment inputs and keep generated files outside the checkout."""

from pathlib import Path


def repository_root() -> Path:
    return Path(__file__).resolve().parents[6]


def input_plan_directory() -> Path:
    return repository_root() / "evaluation" / "digital_twin"


def output_directory(value: Path) -> Path:
    path = value.expanduser().resolve()
    if path.is_relative_to(repository_root()):
        raise ValueError("Choose an experiment output folder outside the repository.")
    return path
