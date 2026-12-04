"""Keep credentials separate from the recorded study settings."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

from .common import as_object, read_json


@dataclass(frozen=True)
class Credentials:
    token: str
    budget_usd: float


class MissingApiTokenError(ValueError):
    """A real model run cannot start without its API credential."""


def read_environment(root: Path, *, require_token: bool = True) -> Credentials:
    values: dict[str, str] = {}
    path = root / ".env"
    if path.exists():
        if path.is_symlink() or path.stat().st_size > 65536:
            raise ValueError("Use a regular .env file no larger than 64 KiB")
        for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            key, separator, value = line.partition("=")
            key, value = key.strip(), value.strip()
            if not separator or key not in {"API_TOKEN", "BUDGET_USD"} or key in values:
                raise ValueError(f"Invalid or repeated .env assignment on line {number}")
            if value.startswith(('"', "'")):
                if len(value) < 2 or value[-1] != value[0]:
                    raise ValueError(f"Unclosed .env quote on line {number}")
                value = value[1:-1]
            values[key] = value
    token = os.environ.get("API_TOKEN", values.get("API_TOKEN", "")).strip()
    raw_budget = os.environ.get("BUDGET_USD", values.get("BUDGET_USD", "30"))
    try:
        budget = float(raw_budget)
    except ValueError:
        raise ValueError("BUDGET_USD must be a positive number") from None
    if not math.isfinite(budget) or budget <= 0:
        raise ValueError("BUDGET_USD must be a positive finite number")
    if require_token and not token:
        raise MissingApiTokenError("Fill API_TOKEN in .env with an OpenAI API key before running")
    if token and any(ord(char) < 33 or ord(char) > 126 for char in token):
        raise ValueError("API_TOKEN must contain an API key without spaces or line breaks")
    return Credentials(token=token, budget_usd=budget)


def read_settings(root: Path) -> dict[str, object]:
    settings = as_object(read_json(root / "config" / "study.json"), "study settings")
    if settings.get("configurations") != ["B1", "B2", "B3"]:
        raise ValueError("This study requires B1, B2 and B3")
    if settings.get("repetitions") != 2 or settings.get("repetitions_by_split") != {
        "development": 1, "holdout": 2,
    }:
        raise ValueError("The selected study uses one development pass and two evaluation repetitions")
    if settings.get("selected_cases_file") != "data/selected_cases.json":
        raise ValueError("The study requires its recorded 72-case selection")
    if settings.get("provider") != "openai" or settings.get("api") != "responses":
        raise ValueError("The supplied provider profile uses OpenAI Responses")
    if settings.get("endpoint") != "https://api.openai.com/v1/responses":
        raise ValueError("The provider profile requires the official OpenAI endpoint")
    if settings.get("model") != "gpt-6-luna":
        raise ValueError("Select a new study and verified rate card before changing the model")
    return settings
