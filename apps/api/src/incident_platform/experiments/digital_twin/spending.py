"""Record spending limits before requests and keep charges for unknown replies.

The rates are upper estimates supplied by the person running the comparison.
A workspace ledger is tied to its profile, credential, model and endpoint.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from decimal import ROUND_CEILING, Decimal, InvalidOperation
from enum import StrEnum
from pathlib import Path
from typing import cast

from .common import JsonObject, json_hash, load_json, utc_now
from .settings import ProviderSettings, load_provider

MONEY_STEP = Decimal("0.000000001")
MILLION = Decimal(1_000_000)
LEDGER_KIND = "digital_twin_spending"


class ReservationMode(StrEnum):
    EXACT_INPUT_COUNT = "exact_input_count"
    MAXIMUM_INPUT = "maximum_input"


class AttemptStatus(StrEnum):
    COUNTING_FREE = "counting_free"
    UNKNOWN = "unknown"
    REPORTED_USAGE = "reported_usage"


class BudgetBlocked(ValueError):
    """The next request cannot be covered by the saved spending settings."""


def _decimal(value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (str, int, float, Decimal)):
        raise BudgetBlocked("Set each spending limit and upper rate before calling the model")
    try:
        result = Decimal(str(value))
    except InvalidOperation:
        raise BudgetBlocked("Spending limits and upper rates must be finite numbers") from None
    if not result.is_finite() or result < 0:
        raise BudgetBlocked("Spending limits and upper rates must be finite and nonnegative")
    return result


def _positive_integer(value: object, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise BudgetBlocked(f"{name} must be a positive integer")
    return value


def _object(value: object, description: str) -> JsonObject:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise BudgetBlocked(f"{description} must be an object")
    return cast(JsonObject, value)


class SpendBook:
    def __init__(
        self,
        root: Path,
        api_key: str,
        provider: ProviderSettings | None = None,
    ) -> None:
        self.root = Path(root)
        self.provider = provider or load_provider(self.root, require_key=True)
        if not api_key or self.provider.api_key != api_key:
            raise BudgetBlocked("The spending settings and provider must use the same credential")
        self.profile_path = self.root / "configs" / "budget.json"
        self.profile = _object(load_json(self.profile_path), "Spending profile")
        profile = self.profile
        if {"verified", "account_key_sha256", "evidence_path", "evidence_sha256"} & profile.keys():
            raise BudgetBlocked("Use a new workspace budget profile without saved account evidence")
        if profile.get("currency") != "USD":
            raise BudgetBlocked("The spending profile must state USD")
        if (
            profile.get("model") != self.provider.model
            or profile.get("endpoint") != self.provider.endpoint
            or profile.get("api_format") != self.provider.api_format
            or profile.get("service_tier") != "default"
        ):
            raise BudgetBlocked("The spending profile does not match the selected provider")
        mode_value = profile.get("reservation_mode")
        if not isinstance(mode_value, str):
            raise BudgetBlocked("Select exact_input_count or maximum_input reservations")
        try:
            mode = ReservationMode(mode_value)
        except (TypeError, ValueError):
            raise BudgetBlocked("Select exact_input_count or maximum_input reservations") from None
        self.dynamic = mode == ReservationMode.EXACT_INPUT_COUNT
        self.cap = _decimal(profile.get("cap_usd"))
        self.in_rate = _decimal(profile.get("input_usd_per_million_upper"))
        self.out_rate = _decimal(profile.get("output_usd_per_million_upper"))
        self.in_tokens = _positive_integer(
            profile.get("max_billable_input_tokens_per_attempt"),
            "Input token limit",
        )
        self.out_tokens = _positive_integer(
            profile.get("max_billable_output_tokens_per_attempt"),
            "Output token limit",
        )
        self.other = _decimal(profile.get("other_per_attempt_usd_upper"))
        if self.cap <= 0 or self.in_rate <= 0 or self.out_rate <= 0 or self.out_tokens != 4096:
            raise BudgetBlocked("Use positive limits and rates with the study's 4096 output limit")
        short_names = {
            "short_context_max_input_tokens",
            "short_input_usd_per_million_upper",
            "short_output_usd_per_million_upper",
        }
        self.short_limit: int | None = None
        self.short_in_rate = self.in_rate
        self.short_out_rate = self.out_rate
        if short_names & profile.keys():
            if not short_names.issubset(profile):
                raise BudgetBlocked("Set the short context threshold and both upper rates together")
            self.short_limit = _positive_integer(
                profile["short_context_max_input_tokens"],
                "Short context threshold",
            )
            self.short_in_rate = _decimal(profile["short_input_usd_per_million_upper"])
            self.short_out_rate = _decimal(profile["short_output_usd_per_million_upper"])
            if (
                self.short_limit > self.in_tokens
                or not 0 < self.short_in_rate <= self.in_rate
                or not 0 < self.short_out_rate <= self.out_rate
            ):
                raise BudgetBlocked("Short context rates and threshold must fit the full limits")
        self.unit = self._amount(self.in_tokens, self.out_tokens, self.in_rate, self.out_rate)
        self.path = self.root / ".state" / "spending.json"
        self.identity: JsonObject = {
            "kind": LEDGER_KIND,
            "profile_sha256": json_hash(profile),
            "credential_sha256": hashlib.sha256(api_key.encode()).hexdigest(),
            "model": self.provider.model,
            "endpoint": self.provider.endpoint,
            "api_format": self.provider.api_format,
            "cap_usd": str(self.cap),
        }
        self.was_saved = self.path.exists()
        self.data = self._load_ledger() if self.was_saved else {**self.identity, "blocks": {}}

    def _amount(
        self,
        incoming: int,
        outgoing: int,
        in_rate: Decimal,
        out_rate: Decimal,
    ) -> Decimal:
        amount = (Decimal(incoming) * in_rate + Decimal(outgoing) * out_rate) / MILLION
        return (amount + self.other).quantize(MONEY_STEP, rounding=ROUND_CEILING)

    def _load_ledger(self) -> JsonObject:
        record = _object(load_json(self.path), "Spending ledger")
        if set(record) != {*self.identity, "blocks"} or any(
            record.get(name) != value for name, value in self.identity.items()
        ):
            raise BudgetBlocked(
                "Saved spending settings or credential differ; keep the existing run"
            )
        blocks = _object(record["blocks"], "Spending blocks")
        total = Decimal(0)
        for value in blocks.values():
            block = _object(value, "Spending block")
            if type(block.get("finished")) is not bool:
                raise BudgetBlocked("Saved spending block has no completion state")
            charged = _decimal(block.get("charged"))
            reserved = _decimal(block.get("reserved"))
            attempts = _object(block.get("attempts"), "Spending attempts")
            attempt_total = Decimal(0)
            for item in attempts.values():
                attempt = _object(item, "Spending attempt")
                status_value = attempt.get("status")
                if not isinstance(status_value, str):
                    raise BudgetBlocked("Saved spending attempt has an unknown status")
                try:
                    status = AttemptStatus(status_value)
                except (TypeError, ValueError):
                    raise BudgetBlocked("Saved spending attempt has an unknown status") from None
                amount = _decimal(attempt.get("charged"))
                if status == AttemptStatus.COUNTING_FREE and amount != 0:
                    raise BudgetBlocked("A counting request has an invalid charge")
                for name in ("input_rate", "output_rate"):
                    if _decimal(attempt.get(name)) <= 0:
                        raise BudgetBlocked("A saved spending rate is invalid")
                input_limit = attempt.get("input_bound")
                if input_limit is not None and (
                    type(input_limit) is not int or not 0 <= input_limit <= self.in_tokens
                ):
                    raise BudgetBlocked("A saved input token limit is invalid")
                if not isinstance(attempt.get("reserved_at"), str):
                    raise BudgetBlocked("A saved attempt has no reservation time")
                if status == AttemptStatus.REPORTED_USAGE:
                    for name in ("input_tokens", "output_tokens"):
                        if type(attempt.get(name)) is not int or attempt[name] < 0:
                            raise BudgetBlocked("Saved reported usage is invalid")
                attempt_total += amount
            if charged != attempt_total or (block["finished"] and reserved != 0):
                raise BudgetBlocked("Saved spending totals do not match their attempts")
            total += charged + reserved
        if total > self.cap:
            raise BudgetBlocked("Saved charges and reservations exceed the spending limit")
        return record

    @contextmanager
    def _locked_update(self) -> Iterator[None]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with (self.path.parent / ".spending.lock").open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                if json_hash(load_json(self.profile_path)) != self.identity["profile_sha256"]:
                    raise BudgetBlocked("The spending profile changed during this run")
                if self.path.exists():
                    self.data = self._load_ledger()
                elif self.was_saved:
                    raise BudgetBlocked("The spending ledger is missing; keep the existing run")
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def _block(self, name: str) -> JsonObject:
        blocks = cast(JsonObject, self.data["blocks"])
        if name not in blocks:
            raise BudgetBlocked("Reserve the case before recording a request")
        return cast(JsonObject, blocks[name])

    def total(self) -> Decimal:
        blocks = cast(JsonObject, self.data["blocks"])
        return sum(
            (_decimal(block["charged"]) + _decimal(block["reserved"]) for block in blocks.values()),
            Decimal(0),
        )

    def _save(self) -> None:
        temporary = self.path.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(self.data, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, self.path)
        descriptor = os.open(self.path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        self.was_saved = True

    def reserve(self, block: str, attempts: int) -> None:
        if not block or type(attempts) is not int or attempts < 0:
            raise BudgetBlocked("Use a case ID and a nonnegative attempt count")
        with self._locked_update():
            blocks = cast(JsonObject, self.data["blocks"])
            record = blocks.setdefault(
                block,
                {"charged": "0", "reserved": "0", "attempts": {}, "finished": False},
            )
            needed = Decimal(0) if self.dynamic else self.unit * attempts
            additional = max(needed - _decimal(record["reserved"]), Decimal(0))
            if self.total() + additional > self.cap:
                raise BudgetBlocked("The complete paired case exceeds the remaining spending limit")
            record["reserved"] = str(_decimal(record["reserved"]) + additional)
            record["finished"] = False
            self._save()

    def before(
        self,
        block: str,
        attempt_id: str,
        input_tokens: int | None = None,
        request_sha256: str | None = None,
        counting: bool = False,
    ) -> None:
        if not attempt_id:
            raise BudgetBlocked("Each transport attempt needs an ID")
        with self._locked_update():
            record = self._block(block)
            attempts = cast(JsonObject, record["attempts"])
            if record["finished"] or attempt_id in attempts:
                raise BudgetBlocked("The attempt is already recorded or the case is finished")
            in_rate, out_rate = self.in_rate, self.out_rate
            amount = self.unit
            if self.dynamic:
                if type(input_tokens) is not int or not 0 <= input_tokens <= self.in_tokens:
                    raise BudgetBlocked("The exact input count is missing or exceeds its limit")
                if not isinstance(request_sha256, str) or not re.fullmatch(
                    r"[0-9a-f]{64}",
                    request_sha256,
                ):
                    raise BudgetBlocked("An exact-count attempt needs the request checksum")
                if self.short_limit is not None and input_tokens <= self.short_limit:
                    in_rate, out_rate = self.short_in_rate, self.short_out_rate
                amount = (
                    Decimal(0)
                    if counting
                    else self._amount(
                        input_tokens,
                        self.out_tokens,
                        in_rate,
                        out_rate,
                    )
                )
                if self.total() + amount > self.cap:
                    raise BudgetBlocked(
                        "The next request exceeds the spending limit; no transmission"
                    )
                record["reserved"] = str(amount)
            elif counting:
                raise BudgetBlocked("Input counting requires exact_input_count reservations")
            if _decimal(record["reserved"]) < amount:
                raise BudgetBlocked("There is no unused reservation for this transport attempt")
            record["reserved"] = str(_decimal(record["reserved"]) - amount)
            record["charged"] = str(_decimal(record["charged"]) + amount)
            attempts[attempt_id] = {
                "charged": str(amount),
                "status": AttemptStatus.COUNTING_FREE if counting else AttemptStatus.UNKNOWN,
                "reserved_at": utc_now(),
                "input_bound": input_tokens,
                "request_sha256": request_sha256,
                "input_rate": str(in_rate),
                "output_rate": str(out_rate),
            }
            self._save()

    def received(self, block: str, attempt_id: str, usage: JsonObject) -> None:
        if usage.get("available") is not True:
            return
        incoming, outgoing = usage.get("input_tokens"), usage.get("output_tokens")
        if type(incoming) is not int or type(outgoing) is not int or min(incoming, outgoing) < 0:
            return
        with self._locked_update():
            record = self._block(block)
            attempts = cast(JsonObject, record["attempts"])
            if attempt_id not in attempts:
                raise BudgetBlocked("Reported usage has no recorded request")
            attempt = cast(JsonObject, attempts[attempt_id])
            input_limit = attempt["input_bound"]
            if (
                incoming > (self.in_tokens if input_limit is None else input_limit)
                or outgoing > self.out_tokens
            ):
                raise BudgetBlocked(
                    "Reported usage exceeds the saved limits; retain the reservation"
                )
            if attempt["status"] == AttemptStatus.COUNTING_FREE:
                raise BudgetBlocked("A counting request cannot be settled as a generation request")
            if attempt["status"] == AttemptStatus.REPORTED_USAGE:
                if (incoming, outgoing) != (attempt["input_tokens"], attempt["output_tokens"]):
                    raise BudgetBlocked("Reported usage changed for an already settled request")
                return
            actual = self._amount(
                incoming,
                outgoing,
                _decimal(attempt["input_rate"]),
                _decimal(attempt["output_rate"]),
            )
            if actual > _decimal(attempt["charged"]):
                raise BudgetBlocked("Reported cost exceeds the request reservation")
            record["charged"] = str(
                _decimal(record["charged"]) - _decimal(attempt["charged"]) + actual,
            )
            attempt.update(
                charged=str(actual),
                status=AttemptStatus.REPORTED_USAGE,
                input_tokens=incoming,
                output_tokens=outgoing,
            )
            self._save()

    def finish(self, block: str) -> None:
        with self._locked_update():
            record = self._block(block)
            record["reserved"] = "0"
            record["finished"] = True
            self._save()
