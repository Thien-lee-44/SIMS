"""Atomic reservations and immutable settled receipts, with one local worker lock."""
from __future__ import annotations

import fcntl
import sqlite3
from pathlib import Path
from types import TracebackType

from .contracts import CALL_RESERVE, INPUT_RATE_PICO_USD, OUTPUT_RATE_PICO_USD, write_json

SQLITE_BUSY_SECONDS = 5


class LedgerError(RuntimeError):
    pass


class Ledger:
    def __init__(self, path: Path, manifest: str, cap: int) -> None:
        if type(cap) is not int or cap <= 0:
            raise LedgerError("Positive integer cap is required")
        self.lock = path.with_suffix(path.suffix + ".lock").open("a+b")
        try:
            fcntl.flock(self.lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            self.lock.close()
            raise LedgerError("Campaign worker is already active") from error
        self.db = sqlite3.connect(path, timeout=SQLITE_BUSY_SECONDS, isolation_level=None)
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("CREATE TABLE IF NOT EXISTS campaign (id INTEGER PRIMARY KEY CHECK(id=1), manifest TEXT NOT NULL, cap INTEGER NOT NULL)")
        self.db.execute("CREATE TABLE IF NOT EXISTS calls (episode TEXT NOT NULL, turn INTEGER NOT NULL, request_hash TEXT NOT NULL, count_hash TEXT NOT NULL, input_count INTEGER NOT NULL, status TEXT NOT NULL, liability INTEGER NOT NULL, response_id TEXT UNIQUE, receipt BLOB, PRIMARY KEY(episode,turn))")
        self.db.execute("INSERT OR IGNORE INTO campaign VALUES (1,?,?)", (manifest, cap))
        if self.db.execute("SELECT manifest,cap FROM campaign").fetchone() != (manifest, cap):
            self.close()
            raise LedgerError("Campaign manifest or cap differs")
        self.cap = cap

    def __enter__(self) -> Ledger:
        return self

    def __exit__(self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None) -> None:
        self.close()

    def close(self) -> None:
        self.db.close()
        self.lock.close()

    def assert_ready(self, episode: str, turn: int) -> None:
        if self.db.execute("SELECT 1 FROM calls WHERE status!='settled'").fetchone():
            raise LedgerError("An unresolved call retains its full reserve; no further dispatch")
        if self.db.execute("SELECT 1 FROM calls WHERE episode=? AND turn=?", (episode, turn)).fetchone():
            raise LedgerError("Attempt already exists; no duplicate request")

    def reserve(self, episode: str, turn: int, request_hash: str, count_hash: str, input_count: int) -> None:
        self.db.execute("BEGIN IMMEDIATE")
        try:
            self.assert_ready(episode, turn)
            total = self.db.execute("SELECT COALESCE(SUM(liability),0) FROM calls").fetchone()[0]
            if total + CALL_RESERVE > self.cap:
                raise LedgerError("Aggregate cap cannot cover this request")
            self.db.execute("INSERT INTO calls VALUES (?,?,?,?,?,'reserved',?,NULL,NULL)", (episode,turn,request_hash,count_hash,input_count,CALL_RESERVE))
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise

    def capture(self, episode: str, turn: int, receipt: dict[str, object]) -> None:
        updated = self.db.execute("UPDATE calls SET receipt=? WHERE episode=? AND turn=? AND status='reserved' AND receipt IS NULL", (write_json(receipt), episode, turn))
        if updated.rowcount != 1:
            raise LedgerError("Receipt already exists or reservation is missing")

    def settle(self, episode: str, turn: int, request_hash: str, response_id: str, input_tokens: int, output_tokens: int, receipt: dict[str, object]) -> None:
        cost = input_tokens * INPUT_RATE_PICO_USD + output_tokens * OUTPUT_RATE_PICO_USD
        self.db.execute("BEGIN IMMEDIATE")
        try:
            previous = self.db.execute("SELECT request_hash,status FROM calls WHERE episode=? AND turn=?", (episode,turn)).fetchone()
            if previous != (request_hash, "reserved"):
                raise LedgerError("Receipt identity or settlement state differs")
            self.db.execute("UPDATE calls SET status='settled',liability=?,response_id=?,receipt=? WHERE episode=? AND turn=?", (cost,response_id,write_json(receipt),episode,turn))
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
        if cost > CALL_RESERVE or self.total() > self.cap:
            raise LedgerError("Recorded usage exceeded its reservation; stop with actual liability")

    def total(self) -> int:
        return int(self.db.execute("SELECT COALESCE(SUM(liability),0) FROM calls").fetchone()[0])
