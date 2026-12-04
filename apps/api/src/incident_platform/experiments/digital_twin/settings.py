"""Load the selected model profile without saving its key."""

from __future__ import annotations

import copy
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast
from urllib.parse import urlsplit

from incident_platform.common.environment import load_environment_file

from .common import JsonObject, json_hash, load_json


def read_env(path: Path) -> dict[str, str]:
    """Read only the selected settings file, without expanding its values."""
    if not path.exists():
        return {}
    return load_environment_file(path)


@dataclass(frozen=True)
class ProviderSettings:
    api_key: str = field(repr=False)
    base_url: str
    model: str
    timeout_seconds: float
    retries: int
    api_format: str = "chat_completions"

    @property
    def endpoint(self) -> str:
        if self.api_format == "responses":
            return self.base_url.rstrip("/")
        base = self.base_url.rstrip("/")
        return base if base.endswith("/chat/completions") else base + "/chat/completions"

    def public(self) -> JsonObject:
        return {
            "endpoint": self.endpoint,
            "model": self.model,
            "timeout_seconds": self.timeout_seconds,
            "retries": self.retries,
            "api_format": self.api_format,
        }


def load_provider(root: Path, require_key: bool = False) -> ProviderSettings:
    values = read_env(root / ".env")
    names = (
        "API_KEY",
        "API_BASE_URL",
        "MODEL",
        "API_FORMAT",
        "REQUEST_TIMEOUT_SECONDS",
        "MAX_RETRIES",
        "RUN_CONCURRENCY",
    )
    for name in names:
        if name in os.environ:
            values[name] = os.environ[name]
    required = ("API_BASE_URL", "MODEL", "API_FORMAT")
    if any(not values.get(name, "").strip() for name in required):
        raise ValueError(
            "Set API_BASE_URL, MODEL and API_FORMAT in the selected workspace or process"
        )
    key = values.get("API_KEY", "")
    base = values["API_BASE_URL"].rstrip("/")
    model = values["MODEL"]
    parsed = urlsplit(base)
    if parsed.username or parsed.password or parsed.query or parsed.fragment or not parsed.hostname:
        raise ValueError("API_BASE_URL must be an API URL without credentials, query or fragment")
    if parsed.scheme != "https" and not (
        parsed.scheme == "http" and parsed.hostname in {"localhost", "127.0.0.1", "::1"}
    ):
        raise ValueError("Use HTTPS for a model API; HTTP is allowed only on this computer")
    api_format = values["API_FORMAT"]
    if api_format not in {"chat_completions", "responses"}:
        raise ValueError("API_FORMAT must be chat_completions or responses")
    if require_key and not key:
        raise ValueError("Set API_KEY in .env for the selected model provider")
    if not model.strip() or model != model.strip() or len(model) > 250:
        raise ValueError("MODEL must contain the provider model name")
    try:
        timeout = float(values.get("REQUEST_TIMEOUT_SECONDS", "90"))
        retries = int(values.get("MAX_RETRIES", "2"))
        concurrency = int(values.get("RUN_CONCURRENCY", "1"))
    except ValueError:
        raise ValueError("Timeout, retry and concurrency settings must be numbers") from None
    if not math.isfinite(timeout) or not 1 <= timeout <= 600 or not 0 <= retries <= 5:
        raise ValueError("Timeout must be 1..600 seconds and retries 0..5")
    if concurrency != 1:
        raise ValueError("The controlled runner is serial. RUN_CONCURRENCY must be 1.")
    return ProviderSettings(key, base, model, timeout, retries, api_format)


def load_config(path: Path) -> JsonObject:
    config = load_json(path)
    if not isinstance(config, dict):
        raise TypeError("Benchmark config must be an object")
    required = {"methods", "repeats", "order_seed", "limits", "generation", "context", "stats"}
    if not required.issubset(config):
        raise ValueError("Benchmark config is missing required sections")
    methods = config["methods"]
    allowed = {"dt_off", "flat_json", "text_rag", "sql", "sparql", "typed_dt"}
    if (
        not isinstance(methods, list)
        or len(methods) != len(set(methods))
        or set(methods) != allowed
    ):
        raise ValueError(
            "The primary protocol requires each of the six declared methods exactly once"
        )
    if type(config["repeats"]) is not int or config["repeats"] != 1:
        raise ValueError("The current comparison protocol uses one run per case and method")
    for name in ("limits", "generation", "context", "stats"):
        if not isinstance(config[name], dict):
            raise TypeError(f"Config section {name} must be an object")
    if type(config["order_seed"]) is not int:
        raise ValueError("order_seed must be an integer")
    for name in (
        "max_model_calls",
        "max_tool_calls",
        "max_sensor_reads",
        "max_prompt_chars",
        "stop_after_consecutive_api_errors",
    ):
        value = config["limits"].get(name)
        if type(value) is not int or value <= 0:
            raise ValueError(f"Invalid positive integer limit: {name}")
    for section, names in (
        ("limits", ("episode_wall_seconds",)),
        (
            "context",
            (
                "max_age_seconds",
                "max_nodes",
                "max_rows",
                "max_depth",
                "query_timeout_seconds",
                "rag_top_k",
            ),
        ),
    ):
        for name in names:
            value = config[section].get(name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"Invalid positive setting: {section}.{name}")
    budget = config["limits"].get("estimated_cost_limit_usd")
    if budget is not None and (
        type(budget) not in (int, float) or not math.isfinite(budget) or budget <= 0
    ):
        raise ValueError("estimated_cost_limit_usd must be positive or null")
    if (
        type(config["stats"].get("bootstrap_samples")) is not int
        or config["stats"]["bootstrap_samples"] < 200
    ):
        raise ValueError("Use at least 200 bootstrap samples")
    if type(config["stats"].get("bootstrap_seed")) is not int:
        raise ValueError("bootstrap_seed must be an integer")
    forbidden = {"model", "messages", "stream", "response_format", "tools", "n"}
    if forbidden & set(config["generation"]):
        raise ValueError("Generation settings cannot override the common model protocol")
    pricing = config.get("pricing")
    if pricing is not None:
        if (
            not isinstance(pricing, dict)
            or pricing.get("currency") != "USD"
            or not isinstance(pricing.get("model"), str)
        ):
            raise ValueError("Pricing must identify a model and USD currency")
        for name in ("input_per_million", "cached_input_per_million", "output_per_million"):
            value = pricing.get(name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"Invalid nonnegative pricing rate: {name}")
    return cast(JsonObject, config)


def settings_hash(config: JsonObject, provider: ProviderSettings, source_hash: str) -> str:
    comparison = copy.deepcopy(config)
    # A spending stop may be raised to finish the same already-fixed schedule.
    # All model, data, method, scoring and resource settings remain locked.
    comparison["limits"].pop("estimated_cost_limit_usd", None)
    return json_hash(
        {"config": comparison, "provider": provider.public(), "source_hash": source_hash}
    )
