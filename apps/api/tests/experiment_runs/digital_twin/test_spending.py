from __future__ import annotations

import hashlib
import io
import json
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, replace
from decimal import Decimal
from pathlib import Path

import pytest

from incident_platform.experiments.digital_twin.common import JsonObject, load_json, write_json
from incident_platform.experiments.digital_twin.provider import ModelError
from incident_platform.experiments.digital_twin.responses_provider import ResponsesProvider
from incident_platform.experiments.digital_twin.settings import ProviderSettings
from incident_platform.experiments.digital_twin.spending import BudgetBlocked, SpendBook

REQUEST_HASH = hashlib.sha256(b"test request").hexdigest()


@dataclass
class SpendingSetup:
    root: Path
    provider: ProviderSettings
    profile: JsonObject

    def change(self, **values: object) -> None:
        self.profile.update(values)
        write_json(self.root / "configs" / "budget.json", self.profile)

    def open(self) -> SpendBook:
        return SpendBook(self.root, self.provider.api_key, self.provider)


@pytest.fixture
def spending(tmp_path: Path) -> SpendingSetup:
    provider = ProviderSettings(
        "public-test-key",
        "https://api.openai.com/v1/responses",
        "gpt-6-luna",
        90,
        2,
        "responses",
    )
    setup = SpendingSetup(
        tmp_path,
        provider,
        {
            "currency": "USD",
            "cap_usd": "5.00",
            "model": provider.model,
            "endpoint": provider.endpoint,
            "api_format": provider.api_format,
            "service_tier": "default",
            "reservation_mode": "maximum_input",
            "input_usd_per_million_upper": "1",
            "output_usd_per_million_upper": "1",
            "max_billable_input_tokens_per_attempt": 1000,
            "max_billable_output_tokens_per_attempt": 4096,
            "other_per_attempt_usd_upper": "0",
        },
    )
    setup.change()
    return setup


class RecordedTransport:
    def __init__(self, reply: Callable[[urllib.request.Request], bytes]) -> None:
        self.reply = reply
        self.requests: list[urllib.request.Request] = []

    def open(self, request: urllib.request.Request, timeout: float) -> io.BytesIO:
        self.requests.append(request)
        return io.BytesIO(self.reply(request))


def response_bytes(
    *,
    model: str = "gpt-6-luna",
    status: str = "completed",
    include_usage: bool = True,
) -> bytes:
    response: JsonObject = {
        "status": status,
        "service_tier": "default",
        "model": model,
        "output": [
            {"type": "reasoning"},
            {
                "type": "message",
                "role": "assistant",
                "content": [
                    {"type": "output_text", "text": '{"status":"ok"}'},
                ],
            },
        ],
    }
    if include_usage:
        response["usage"] = {
            "input_tokens": 50,
            "output_tokens": 20,
            "input_tokens_details": {"cached_tokens": 10},
        }
    return json.dumps(response).encode()


def test_budget_requires_user_supplied_rates(spending: SpendingSetup) -> None:
    spending.change(input_usd_per_million_upper=None)
    with pytest.raises(BudgetBlocked, match="upper rate"):
        spending.open()
    assert not (spending.root / ".state" / "spending.json").exists()


@pytest.mark.parametrize("field", ["input_usd_per_million_upper", "cap_usd"])
@pytest.mark.parametrize("value", [True, "NaN", "Infinity", "-1"])
def test_invalid_money_cannot_enable_transmission(
    spending: SpendingSetup,
    field: str,
    value: object,
) -> None:
    spending.change(**{field: value})
    with pytest.raises(BudgetBlocked):
        spending.open()


def test_removed_account_evidence_is_not_accepted(spending: SpendingSetup) -> None:
    spending.change(verified=True)
    with pytest.raises(BudgetBlocked, match="without saved account evidence"):
        spending.open()


@pytest.mark.parametrize("field", ["model", "endpoint", "api_format"])
def test_profile_must_match_selected_provider(spending: SpendingSetup, field: str) -> None:
    spending.change(**{field: "different-value"})
    with pytest.raises(BudgetBlocked, match="selected provider"):
        spending.open()


def test_saved_ledger_rejects_a_different_credential(spending: SpendingSetup) -> None:
    book = spending.open()
    book.reserve("branch-event", 1)
    different = replace(spending.provider, api_key="another-public-test-key")
    before = book.path.read_bytes()
    with pytest.raises(BudgetBlocked, match="credential differ"):
        SpendBook(spending.root, different.api_key, different)
    assert book.path.read_bytes() == before
    assert "public-test-key" not in before.decode()


def test_saved_ledger_rejects_profile_changes(spending: SpendingSetup) -> None:
    book = spending.open()
    book.reserve("branch-event", 1)
    spending.change(cap_usd="10.00")
    with pytest.raises(BudgetBlocked, match="changed during"):
        book.before("branch-event", "first-request")
    with pytest.raises(BudgetBlocked, match="differ"):
        spending.open()


def test_complete_case_reservations_share_the_cap(spending: SpendingSetup) -> None:
    book = spending.open()
    for name in ("branch", "room", "sensor", "location", "normal"):
        book.reserve(name, 180)
    before = book.path.read_bytes()
    with pytest.raises(BudgetBlocked, match="complete paired case"):
        book.reserve("unrelated", 180)
    assert book.path.read_bytes() == before
    assert spending.open().total() <= Decimal(5)


def test_unknown_attempt_charge_survives_resume(spending: SpendingSetup) -> None:
    book = spending.open()
    book.reserve("branch-event", 180)
    book.before("branch-event", "lost-request")
    restarted = spending.open()
    restarted.reserve("branch-event", 180)
    assert restarted.total() == restarted.unit * 181
    restarted.finish("branch-event")
    assert spending.open().total() == restarted.unit


def test_stale_instances_cannot_overwrite_reservations(spending: SpendingSetup) -> None:
    first, second = spending.open(), spending.open()
    first.reserve("branch-event", 180)
    second.reserve("sensor-event", 180)
    assert spending.open().total() == first.unit * 360


def test_maximum_context_must_fit_a_complete_case(spending: SpendingSetup) -> None:
    spending.change(
        input_usd_per_million_upper="0.275",
        output_usd_per_million_upper="0.825",
        max_billable_input_tokens_per_attempt=1050000,
    )
    book = spending.open()
    with pytest.raises(BudgetBlocked, match="complete paired case"):
        book.reserve("branch-event", 180)
    assert not book.path.exists()


def test_reported_usage_releases_only_unused_allowance(spending: SpendingSetup) -> None:
    book = spending.open()
    book.reserve("branch-event", 180)
    book.before("branch-event", "completed-request")
    usage: JsonObject = {"available": True, "input_tokens": 50, "output_tokens": 20}
    book.received("branch-event", "completed-request", usage)
    book.received("branch-event", "completed-request", usage)
    book.finish("branch-event")
    assert spending.open().total() == Decimal("0.00007")
    with pytest.raises(BudgetBlocked, match="changed"):
        book.received(
            "branch-event",
            "completed-request",
            {
                "available": True,
                "input_tokens": 40,
                "output_tokens": 20,
            },
        )


def test_missing_or_excess_usage_keeps_the_full_charge(spending: SpendingSetup) -> None:
    book = spending.open()
    book.reserve("branch-event", 1)
    book.before("branch-event", "lost-request")
    book.received("branch-event", "lost-request", {"available": False})
    with pytest.raises(BudgetBlocked, match="exceeds"):
        book.received(
            "branch-event",
            "lost-request",
            {
                "available": True,
                "input_tokens": 1001,
                "output_tokens": 20,
            },
        )
    assert spending.open().total() == book.unit


def test_unreserved_attempt_never_reaches_transport(spending: SpendingSetup) -> None:
    book = spending.open()
    book.reserve("branch-event", 0)
    transport = RecordedTransport(lambda request: response_bytes())
    client = ResponsesProvider(
        spending.provider, {"max_tokens": 4096}, None, book, "branch-event", opener=transport
    )
    with pytest.raises(BudgetBlocked, match="reservation"):
        client.complete([{"role": "user", "content": "test request"}], "unfunded-request")
    assert transport.requests == []


def test_responses_messages_and_generation_settings_stay_the_same(spending: SpendingSetup) -> None:
    book = spending.open()
    book.reserve("branch-event", 3)
    messages: list[JsonObject] = [
        {"role": "system", "content": "Shared instructions"},
        {"role": "user", "content": "Same input for every context method"},
    ]

    def reply(request: urllib.request.Request) -> bytes:
        assert isinstance(request.data, bytes)
        data = json.loads(request.data)
        assert data == {
            "model": "gpt-6-luna",
            "input": messages,
            "store": False,
            "stream": False,
            "background": False,
            "service_tier": "default",
            "text": {"format": {"type": "json_object"}},
            "max_output_tokens": 4096,
        }
        saved = load_json(book.path)
        assert "response-request:0" in saved["blocks"]["branch-event"]["attempts"]
        return response_bytes()

    transport = RecordedTransport(reply)
    events: list[JsonObject] = []
    client = ResponsesProvider(
        spending.provider,
        {"max_tokens": 4096},
        events.append,
        book,
        "branch-event",
        opener=transport,
    )
    result = client.complete(messages, "response-request")
    assert result.model == "gpt-6-luna"
    assert result.usage["output_tokens"] == 20
    assert len(events) == 1
    assert spending.provider.api_key not in json.dumps(events)


def test_every_retry_is_reserved_and_unknown_charges_are_retained(spending: SpendingSetup) -> None:
    book = spending.open()
    book.reserve("branch-event", 3)

    def fail(request: urllib.request.Request) -> bytes:
        raise urllib.error.URLError("test connection failure")

    transport = RecordedTransport(fail)
    client = ResponsesProvider(
        spending.provider,
        {"max_tokens": 4096},
        None,
        book,
        "branch-event",
        opener=transport,
        sleeper=lambda _: None,
    )
    with pytest.raises(ModelError):
        client.complete([{"role": "user", "content": "test request"}], "retried-request")
    assert len(transport.requests) == 3
    book.finish("branch-event")
    assert spending.open().total() == book.unit * 3


@pytest.mark.parametrize(
    "model,status", [("different-model", "completed"), ("gpt-6-luna", "incomplete")]
)
def test_unaccepted_response_keeps_its_reservation(
    spending: SpendingSetup,
    model: str,
    status: str,
) -> None:
    book = spending.open()
    book.reserve("branch-event", 1)
    transport = RecordedTransport(lambda request: response_bytes(model=model, status=status))
    client = ResponsesProvider(
        spending.provider, {"max_tokens": 4096}, None, book, "branch-event", opener=transport
    )
    with pytest.raises(ModelError):
        client.complete([], "unaccepted-response")
    assert spending.open().total() == book.unit


def test_exact_count_reserves_only_attempts_but_keeps_unknown_charge(
    spending: SpendingSetup,
) -> None:
    spending.change(reservation_mode="exact_input_count")
    book = spending.open()
    book.reserve("branch-event", 180)
    assert book.total() == 0
    book.before("branch-event", "count-request", 0, REQUEST_HASH, counting=True)
    book.before("branch-event", "generation-request", 100, REQUEST_HASH)
    assert book.total() == Decimal("0.004196")
    book.finish("branch-event")
    assert spending.open().total() == Decimal("0.004196")


def test_exact_count_cap_is_atomic_across_instances(spending: SpendingSetup) -> None:
    spending.change(reservation_mode="exact_input_count", cap_usd="0.010192")
    first, second = spending.open(), spending.open()
    first.reserve("branch-event", 180)
    first.before("branch-event", "first-request", 1000, REQUEST_HASH)
    second.before("branch-event", "second-request", 1000, REQUEST_HASH)
    before = first.path.read_bytes()
    with pytest.raises(BudgetBlocked, match="spending limit"):
        first.before("branch-event", "over-limit-request", 1000, REQUEST_HASH)
    assert first.path.read_bytes() == before


def test_failed_input_count_never_sends_generation(spending: SpendingSetup) -> None:
    spending.change(reservation_mode="exact_input_count")
    book = spending.open()
    book.reserve("branch-event", 180)
    transport = RecordedTransport(lambda request: b'{"object":"wrong","input_tokens":50}')
    client = ResponsesProvider(
        spending.provider, {"max_tokens": 4096}, None, book, "branch-event", opener=transport
    )
    with pytest.raises(BudgetBlocked, match="input count"):
        client.complete([{"role": "user", "content": "test request"}], "counted-request")
    assert [request.full_url for request in transport.requests] == [
        "https://api.openai.com/v1/responses/input_tokens",
    ]
    assert spending.open().total() == 0


def test_input_count_and_generation_are_recorded_before_each_transmission(
    spending: SpendingSetup,
) -> None:
    spending.change(reservation_mode="exact_input_count")
    book = spending.open()
    book.reserve("branch-event", 180)

    def reply(request: urllib.request.Request) -> bytes:
        attempts = load_json(book.path)["blocks"]["branch-event"]["attempts"]
        if request.full_url.endswith("/input_tokens"):
            assert "counted-request:0:count" in attempts
            return b'{"object":"response.input_tokens","input_tokens":50}'
        assert "counted-request:0" in attempts
        assert Decimal(attempts["counted-request:0"]["charged"]) == Decimal("0.004146")
        return response_bytes()

    transport = RecordedTransport(reply)
    client = ResponsesProvider(
        spending.provider, {"max_tokens": 4096}, None, book, "branch-event", opener=transport
    )
    client.complete([{"role": "user", "content": "test request"}], "counted-request")
    assert len(transport.requests) == 2
    assert spending.open().total() == Decimal("0.00007")


def test_short_context_rates_apply_only_through_the_configured_threshold(
    spending: SpendingSetup,
) -> None:
    spending.change(
        reservation_mode="exact_input_count",
        max_billable_input_tokens_per_attempt=1050000,
        input_usd_per_million_upper="0.55",
        output_usd_per_million_upper="0.825",
        short_context_max_input_tokens=272000,
        short_input_usd_per_million_upper="0.275",
        short_output_usd_per_million_upper="0.55",
    )
    book = spending.open()
    book.reserve("branch-event", 180)
    book.before("branch-event", "short-request", 272000, REQUEST_HASH)
    book.before("branch-event", "long-request", 272001, REQUEST_HASH)
    attempts = book.data["blocks"]["branch-event"]["attempts"]
    assert Decimal(attempts["short-request"]["charged"]) == Decimal("0.0770528")
    assert Decimal(attempts["long-request"]["charged"]) == Decimal("0.15297975")
