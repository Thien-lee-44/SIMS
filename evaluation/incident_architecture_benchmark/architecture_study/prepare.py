"""Create a checked study directory without using credentials or network access."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from .json_io import object_map, read, text_value, write_new
from .plan import verify_plan
from .runner import verify_loaded_sources


def prepare(destination: Path, package_root: Path) -> str:
    design = object_map(read(package_root / "study.json"))
    sources = object_map(design.pop("source_file_hashes"))
    if destination.exists():
        raise ValueError(
            "Study directory already exists; use its checked plan without replacing it"
        )
    source_data: dict[str, bytes] = {}
    for name, expected in sources.items():
        relative = Path(name)
        path = (package_root / relative).resolve(strict=True)
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or not path.is_relative_to(package_root)
        ):
            raise ValueError("Source must be inside the package")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != text_value(expected):
            raise ValueError("Source differs from the study design")
        source_data[name] = data
    for path in (package_root / "architecture_study").glob("*.py"):
        source_data[f"architecture_study/{path.name}"] = path.read_bytes()
    source_data["rubric.json"] = (package_root / "rubric.json").read_bytes()
    source_data["requirements.txt"] = (package_root / "requirements.txt").read_bytes()
    destination.mkdir(parents=True)
    for name, data in source_data.items():
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(data)
    design["prior_exposure_pico_usd"] = 0
    design["file_hashes"] = {
        name: hashlib.sha256(data).hexdigest() for name, data in source_data.items()
    }
    write_new(destination / "plan.json", design)
    plan = verify_plan(destination)
    verify_loaded_sources(plan.file_hashes)
    return plan.sha256


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    print(prepare(args.destination.resolve(), Path(__file__).resolve().parents[1]))


if __name__ == "__main__":
    main()
