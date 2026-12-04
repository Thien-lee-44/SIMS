from __future__ import annotations

import urllib.request
from dataclasses import dataclass, replace
from pathlib import Path
from unittest.mock import patch

import pytest

from incident_platform.experiments.digital_twin import runner
from incident_platform.experiments.digital_twin.common import JsonObject, write_json
from incident_platform.experiments.digital_twin.settings import ProviderSettings
from incident_platform.experiments.digital_twin.spending import BudgetBlocked, SpendBook


@dataclass
class ApiGuardSetup:
    root: Path
    provider: ProviderSettings
    config: JsonObject
    cached_check: JsonObject


@pytest.fixture
def api_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ApiGuardSetup:
    provider = ProviderSettings(
        "public-test-key",
        "https://api.openai.com/v1/responses",
        "gpt-6-luna",
        90,
        2,
        "responses",
    )
    setup = ApiGuardSetup(
        root=tmp_path,
        provider=provider,
        config={"generation": {"max_tokens": 4096}},
        cached_check={"ok": True, "fingerprint": "same-public-provider-and-code"},
    )
    write_json(
        tmp_path / "configs" / "budget.json",
        {
            "currency": "USD",
            "cap_usd": "1.00",
            "model": provider.model,
            "endpoint": provider.endpoint,
            "api_format": provider.api_format,
            "service_tier": "default",
            "reservation_mode": "exact_input_count",
            "input_usd_per_million_upper": "1",
            "output_usd_per_million_upper": "1",
            "max_billable_input_tokens_per_attempt": 1000,
            "max_billable_output_tokens_per_attempt": 4096,
            "other_per_attempt_usd_upper": "0",
        },
    )
    budget = SpendBook(tmp_path, provider.api_key, provider)
    budget.reserve("provider-check", 3)
    budget.finish("provider-check")
    write_json(tmp_path / ".state" / "api_check.json", setup.cached_check)

    def selected_provider(root: Path, require_key: bool = False) -> ProviderSettings:
        assert root == setup.root
        return setup.provider

    def fingerprint(root: Path, config: JsonObject, selected: ProviderSettings) -> str:
        return "same-public-provider-and-code"

    def reject_network(*args: object, **kwargs: object) -> None:
        raise AssertionError("API guard tests must not transmit a request")

    monkeypatch.setattr(runner, "load_provider", selected_provider)
    monkeypatch.setattr(runner, "_fingerprint", fingerprint)
    monkeypatch.setattr(urllib.request.OpenerDirector, "open", reject_network)
    return setup


def test_check_api_rejects_chat_before_using_a_cached_check(api_guard: ApiGuardSetup) -> None:
    api_guard.provider = replace(api_guard.provider, api_format="chat_completions")
    with patch.object(runner, "ChatProvider") as chat:
        with pytest.raises(ValueError, match="Responses provider and spending profile"):
            runner.check_api(api_guard.root, api_guard.config)
        chat.assert_not_called()


@pytest.mark.parametrize("split", ["calibration", "evaluation"])
def test_model_run_requires_budgeted_responses_without_selection(
    api_guard: ApiGuardSetup,
    split: str,
) -> None:
    api_guard.provider = replace(api_guard.provider, api_format="chat_completions")
    with patch.object(runner, "ChatProvider") as chat:
        with pytest.raises(ValueError, match="Responses provider and spending profile"):
            runner.run_study(
                api_guard.root,
                api_guard.config,
                api_guard.root / "results",
                split=split,
            )
        chat.assert_not_called()


def test_cached_api_check_requires_its_budget_file(api_guard: ApiGuardSetup) -> None:
    (api_guard.root / "configs" / "budget.json").unlink()
    with pytest.raises(FileNotFoundError):
        runner.check_api(api_guard.root, api_guard.config)


def test_cached_api_check_rejects_a_changed_key(api_guard: ApiGuardSetup) -> None:
    api_guard.provider = replace(api_guard.provider, api_key="another-public-test-key")
    with pytest.raises(BudgetBlocked, match="credential differ"):
        runner.check_api(api_guard.root, api_guard.config)


def test_valid_cached_api_check_makes_no_new_reservation(api_guard: ApiGuardSetup) -> None:
    ledger = api_guard.root / ".state" / "spending.json"
    before = ledger.read_bytes()
    with patch.object(runner, "ResponsesProvider") as client:
        assert runner.check_api(api_guard.root, api_guard.config) == api_guard.cached_check
        client.assert_not_called()
    assert ledger.read_bytes() == before


@pytest.mark.parametrize("split", ["calibration", "evaluation"])
def test_paid_run_locks_workspace_before_other_outputs_or_api_check(
    api_guard: ApiGuardSetup,
    split: str,
) -> None:
    ledger = api_guard.root / ".state" / "spending.json"
    before = ledger.read_bytes()

    def while_running(*args: object, **kwargs: object) -> JsonObject:
        with pytest.raises(ValueError, match="run lock"):
            runner.run_study(
                api_guard.root,
                api_guard.config,
                api_guard.root / "other-output",
                split=split,
            )
        with pytest.raises(ValueError, match="run lock"):
            runner.check_api(api_guard.root, api_guard.config)
        return {"ok": True}

    with (
        patch.object(runner, "_run_study_locked", side_effect=while_running) as run_body,
        patch.object(runner, "SpendBook") as budget,
        patch.object(runner, "ResponsesProvider") as client,
    ):
        assert runner.run_study(
            api_guard.root,
            api_guard.config,
            api_guard.root / "first-output",
            split=split,
        ) == {"ok": True}
        run_body.assert_called_once()
        budget.assert_not_called()
        client.assert_not_called()
    assert ledger.read_bytes() == before
    assert runner.check_api(api_guard.root, api_guard.config) == api_guard.cached_check


def test_workspace_and_output_lock_are_not_acquired_twice(api_guard: ApiGuardSetup) -> None:
    with patch.object(runner, "_run_study_locked", return_value={"ok": True}) as run_body:
        assert runner.run_study(
            api_guard.root,
            api_guard.config,
            api_guard.root / ".state",
        ) == {"ok": True}
        run_body.assert_called_once()
