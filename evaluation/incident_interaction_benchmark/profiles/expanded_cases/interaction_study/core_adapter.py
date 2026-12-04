"""Load the supplied, checksum-verified replay without SIMS imports."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import ModuleType
from typing import Protocol, cast

from .evaluation import EvaluationPort
from .normal_control import NormalEnvironment

CORE_ARCHIVE_SHA256 = "d9be1a6d4a70687944c1549be8858b9d8cb28c52c150ddad6d8738d1794cc956"
CORE_FILES = ("README.md", "environment.py", "cases.py", "test_environment.py")


class EnvironmentFactory(Protocol):
    def __call__(self, data: object) -> EvaluationPort: ...


class VariantFactory(Protocol):
    def __call__(self) -> tuple[tuple[object, object], ...]: ...


@dataclass(frozen=True)
class StudyCase:
    variant: int
    environment: Callable[[], EvaluationPort]
    oracle: object
    family: str = "development-family-01"


def load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError("Core module cannot be loaded")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def verify_core(root: Path) -> dict[str, str]:
    archive = root / "inputs" / "sims-interaction-core.zip"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != CORE_ARCHIVE_SHA256:
        raise ValueError("Core archive digest mismatch")
    hashes: dict[str, str] = {}
    with zipfile.ZipFile(archive) as bundle:
        if bundle.testzip() is not None:
            raise ValueError("Core archive CRC failed")
        for name in CORE_FILES:
            candidates = [entry for entry in bundle.namelist() if Path(entry).name == name]
            if len(candidates) != 1:
                raise ValueError("Ambiguous supplied core member")
            raw = (root / "core" / name).read_bytes()
            if raw != bundle.read(candidates[0]):
                raise ValueError("Extracted core differs from supplied archive")
            hashes[name] = hashlib.sha256(raw).hexdigest()
    return hashes


def load_cases(root: Path) -> tuple[StudyCase, ...]:
    verify_core(root)
    previous = sys.modules.get("environment")
    try:
        environment = load_module("environment", root / "interaction_study" / "temperature_environment.py")
        cases = load_module("interaction_core_cases", root / "core" / "cases.py")
        factory = cast(EnvironmentFactory, environment.Environment)
        variants = cast(VariantFactory, cases.warm_room_variants)()
    finally:
        if previous is None:
            sys.modules.pop("environment", None)
        else:
            sys.modules["environment"] = previous
    return tuple(
        StudyCase(index, partial(factory, data), oracle)
        for index, (data, oracle) in enumerate(variants, start=1)
    ) + (StudyCase(4, NormalEnvironment, "normal_operation", "development-family-02"),)
