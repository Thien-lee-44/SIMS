"""Fail-closed accounting for this new study, with no old-ledger imports."""

from __future__ import annotations

import hashlib
import sqlite3
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

from .inputs import STAGE_COUNT
from .json_io import digest, integer_value, object_map, read

PICO_USD = 10**12
STUDY_COST_LIMIT = 6 * PICO_USD
MAX_INPUT_TOKENS = 12000
MAX_OUTPUT_TOKENS = 6144
INPUT_RATE = (
    137500  # $0.125/M, conservatively including possible cache writes, plus 10%.
)
OUTPUT_RATE = 550000  # $0.50/M plus 10% regional premium.
CALL_RESERVE = MAX_INPUT_TOKENS * INPUT_RATE + MAX_OUTPUT_TOKENS * OUTPUT_RATE
TOTAL_EPISODES = 360
MAX_PLAN_COST = TOTAL_EPISODES * STAGE_COUNT * CALL_RESERVE


class ChargeStatus(StrEnum):
    RESERVED = "reserved"
    SETTLED = "settled"


class BudgetError(RuntimeError):
    pass


class Ledger:
    def __init__(
        self,
        path: Path,
        cap: int = STUDY_COST_LIMIT,
        prior_record: dict[str, object] | None = None,
    ) -> None:
        self.path = path
        self.cap = cap
        self.prior_record = prior_record
        self.prior_exposure = (
            integer_value(prior_record["total_exposure_pico_usd"])
            if prior_record
            else 0
        )
        self.prior_hash = digest(prior_record)
        self.connection = sqlite3.connect(path, timeout=10, isolation_level=None)
        self.connection.execute("PRAGMA synchronous=FULL")
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS settings (id INTEGER PRIMARY KEY CHECK(id=1), cap INTEGER NOT NULL, prior_exposure INTEGER NOT NULL, prior_hash TEXT NOT NULL)"
        )
        self.connection.execute(
            "INSERT OR IGNORE INTO settings VALUES(1,?,?,?)",
            (cap, self.prior_exposure, self.prior_hash),
        )
        if self.connection.execute(
            "SELECT cap,prior_exposure,prior_hash FROM settings WHERE id=1"
        ).fetchone() != (cap, self.prior_exposure, self.prior_hash):
            raise BudgetError("Ledger cap mismatch")
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS calls (id TEXT PRIMARY KEY, request_hash TEXT NOT NULL, counted_input INTEGER NOT NULL, reserved INTEGER NOT NULL, accounted INTEGER NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL, response_hash TEXT, input_tokens INTEGER, output_tokens INTEGER)"
        )

    def exposure(self) -> int:
        return self.prior_exposure + integer_value(
            self.connection.execute(
                "SELECT COALESCE(SUM(accounted),0) FROM calls"
            ).fetchone()[0]
        )

    def assert_prior_unchanged(self) -> None:
        if self.prior_record is None:
            return
        record = self.prior_record
        process = Path(f"/proc/{record['worker_pid']}")
        if process.exists():
            fields = (process / "stat").read_text().split()
            if fields[21] != str(record["worker_start_ticks"]) or fields[2] not in {
                "T",
                "t",
            }:
                raise BudgetError(
                    "Prior campaign worker is not the verified paused process"
                )
        path = Path(str(record["ledger"]))
        if hashlib.sha256(path.read_bytes()).hexdigest() != record["ledger_sha256"]:
            raise BudgetError(
                "Prior ledger changed; check exposure before any new request"
            )
        connection = sqlite3.connect("file:" + str(path) + "?mode=ro", uri=True)
        try:
            total = connection.execute(
                "SELECT COALESCE(SUM(accounted),0) FROM calls"
            ).fetchone()[0]
        finally:
            connection.close()
        if total != self.prior_exposure:
            raise BudgetError("Prior exposure differs from reserved baseline")

    def has_call(self, call_id: str) -> bool:
        return (
            self.connection.execute(
                "SELECT 1 FROM calls WHERE id=?", (call_id,)
            ).fetchone()
            is not None
        )

    def reserve(self, call_id: str, request_hash: str, counted_input: int) -> None:
        self.assert_prior_unchanged()
        if type(counted_input) is not int or not 0 <= counted_input <= MAX_INPUT_TOKENS:
            raise BudgetError("Input token cap exceeded or count invalid")
        self.connection.execute("BEGIN IMMEDIATE")
        try:
            if self.connection.execute(
                "SELECT 1 FROM calls WHERE id=?", (call_id,)
            ).fetchone():
                raise BudgetError("Duplicate call reservation forbidden")
            if self.exposure() + CALL_RESERVE > self.cap:
                raise BudgetError("Hard study cap would be exceeded")
            self.connection.execute(
                "INSERT INTO calls(id,request_hash,counted_input,reserved,accounted,status,created_at) VALUES(?,?,?,?,?,?,?)",
                (
                    call_id,
                    request_hash,
                    counted_input,
                    CALL_RESERVE,
                    CALL_RESERVE,
                    ChargeStatus.RESERVED,
                    datetime.now(UTC).isoformat(),
                ),
            )
            self.connection.execute("COMMIT")
        # Roll back every interrupted transaction, then re-raise without changing the error.
        except BaseException:
            self.connection.execute("ROLLBACK")
            raise

    def settle(
        self,
        call_id: str,
        request_hash: str,
        response_hash: str,
        usage: dict[str, object],
    ) -> None:
        input_tokens, output_tokens = (
            usage.get("input_tokens"),
            usage.get("output_tokens"),
        )
        if type(input_tokens) is not int or type(output_tokens) is not int:
            raise BudgetError("Usage unknown; retain full reservation")
        if (
            not 0 <= input_tokens <= MAX_INPUT_TOKENS
            or not 0 <= output_tokens <= MAX_OUTPUT_TOKENS
        ):
            raise BudgetError(
                "Provider usage exceeds hard caps; stop with reservation retained"
            )
        accounted = input_tokens * INPUT_RATE + output_tokens * OUTPUT_RATE
        self.connection.execute("BEGIN IMMEDIATE")
        try:
            row = self.connection.execute(
                "SELECT request_hash,status FROM calls WHERE id=?", (call_id,)
            ).fetchone()
            if row != (request_hash, ChargeStatus.RESERVED):
                raise BudgetError(
                    "Missing reservation, changed payload, or repeated settlement"
                )
            self.connection.execute(
                "UPDATE calls SET accounted=?,status=?,response_hash=?,input_tokens=?,output_tokens=? WHERE id=?",
                (
                    accounted,
                    ChargeStatus.SETTLED,
                    response_hash,
                    input_tokens,
                    output_tokens,
                    call_id,
                ),
            )
            self.connection.execute("COMMIT")
        # Roll back every interrupted transaction, then re-raise without changing the error.
        except BaseException:
            self.connection.execute("ROLLBACK")
            raise

    def unsettled(self) -> list[str]:
        return [
            row[0]
            for row in self.connection.execute(
                "SELECT id FROM calls WHERE status=? ORDER BY created_at",
                (ChargeStatus.RESERVED,),
            )
        ]

    def summary(self) -> dict[str, object]:
        rows = self.connection.execute(
            "SELECT status,COUNT(*),SUM(accounted),SUM(input_tokens),SUM(output_tokens) FROM calls GROUP BY status"
        ).fetchall()
        return {
            "cap_usd": self.cap / PICO_USD,
            "prior_exposure_upper_usd": self.prior_exposure / PICO_USD,
            "new_usage_upper_usd": (self.exposure() - self.prior_exposure) / PICO_USD,
            "accounted_upper_usd": self.exposure() / PICO_USD,
            "unsettled_calls": self.unsettled(),
            "groups": [
                dict(
                    zip(
                        (
                            "status",
                            "calls",
                            "upper_pico_usd",
                            "input_tokens",
                            "output_tokens",
                        ),
                        row,
                    )
                )
                for row in rows
            ],
        }

    def verify_receipt(
        self, call_id: str, request_hash: str, path: Path
    ) -> dict[str, object]:
        row = self.connection.execute(
            "SELECT request_hash,status,response_hash,input_tokens,output_tokens,accounted FROM calls WHERE id=?",
            (call_id,),
        ).fetchone()
        if row is None or row[0] != request_hash or row[1] != ChargeStatus.SETTLED:
            raise BudgetError("Saved response has no matching settled request")
        if hashlib.sha256(path.read_bytes()).hexdigest() != row[2]:
            raise BudgetError("Saved response hash differs from the ledger")
        receipt = object_map(read(path))
        if (
            not isinstance(receipt, dict)
            or receipt.get("request_hash") != request_hash
            or receipt.get("http_status") != 200
        ):
            raise BudgetError("Saved response identity or HTTP status differs")
        response = receipt.get("response")
        if not isinstance(response, dict) or not isinstance(
            response.get("usage"), dict
        ):
            raise BudgetError("Saved response usage unavailable")
        usage = object_map(response["usage"])
        if (usage.get("input_tokens"), usage.get("output_tokens")) != (
            row[3],
            row[4],
        ) or row[5] != row[3] * INPUT_RATE + row[4] * OUTPUT_RATE:
            raise BudgetError("Saved response accounting differs")
        return receipt
