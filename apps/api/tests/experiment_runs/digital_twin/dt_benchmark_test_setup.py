"""Create test workspaces from the committed data generator and case plan."""

from __future__ import annotations

import os
import shutil
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

from incident_platform.experiments.digital_twin.dataset import generate_data

PLAN_FOLDER = Path(__file__).resolve().parents[5] / "evaluation" / "digital_twin"
_workspace_folders: list[TemporaryDirectory[str]] = []


def create_test_workspace(root: Path) -> None:
    """Write test inputs outside the checkout with the same byte checks as a run."""
    (root / "configs").mkdir(parents=True, exist_ok=True)
    for path in PLAN_FOLDER.glob("*.json"):
        shutil.copyfile(path, root / "configs" / path.name)
    generate_data(root)


@cache
def shared_test_workspace() -> Path:
    """Reuse the unmodified test inputs and keep temporary folders until exit."""
    folder = TemporaryDirectory(prefix="sims-digital-twin-tests-")
    _workspace_folders.append(folder)
    root = Path(folder.name)
    create_test_workspace(root)
    cache_path = os.environ.get("DT_BENCHMARK_TEST_CACHE")
    if cache_path:
        source = Path(cache_path).expanduser().resolve() / "embedding_model"
        if source.is_dir():
            destination = root / "cache" / "embedding_model"
            destination.mkdir(parents=True, exist_ok=True)
            for name in ("model.onnx", "tokenizer.json"):
                if (source / name).is_file():
                    shutil.copyfile(source / name, destination / name)
    return root
