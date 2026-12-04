"""Keep one process lock and reserve complete matched groups in SQLite."""
from __future__ import annotations

import fcntl
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from enum import StrEnum
from pathlib import Path

from .contracts import (
    Arm,
    CALL_RESERVE,
    INPUT_RATE_PICO_USD,
    INPUT_TOKEN_LIMIT,
    MODEL_TURN_LIMIT,
    OUTPUT_RATE_PICO_USD,
    OUTPUT_TOKEN_LIMIT,
    write_json,
)
from .ledger import LedgerError

SQLITE_BUSY_SECONDS = 5
GROUP_CALL_LIMIT = len(Arm) * MODEL_TURN_LIMIT
GROUP_RESERVE = GROUP_CALL_LIMIT * CALL_RESERVE


class GroupStart(StrEnum):
    STARTED = "started"
    FINISHED = "finished"
    WAIT_FOR_SPACE = "wait_for_space"
    BUDGET_STOP = "budget_stop"


class SharedLedger:
    def __init__(self, path: Path, manifest: str, cap: int, prior: int) -> None:
        if type(cap) is not int or type(prior) is not int or not 0 <= prior < cap:
            raise LedgerError("Invalid aggregate budget")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = path.with_suffix(".lock").open("a+b")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            self.lock.close()
            raise LedgerError("Another campaign supervisor has this ledger") from error
        self.cap, self.prior = cap, prior
        self.mutex = threading.RLock()
        self.halt_reason: str | None = None
        try:
            self.db = sqlite3.connect(
                path, timeout=SQLITE_BUSY_SECONDS, isolation_level=None, check_same_thread=False
            )
            try:
                self._open_campaign(manifest)
            except BaseException:
                self.db.close()
                raise
        except BaseException:
            self.lock.close()
            raise

    def _open_campaign(self, manifest: str) -> None:
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS campaign (
                id INTEGER PRIMARY KEY CHECK(id=1), manifest TEXT, cap INTEGER, prior INTEGER, halt TEXT
            );
            CREATE TABLE IF NOT EXISTS calls (
                episode TEXT, turn INTEGER, request_hash TEXT, count_hash TEXT, input_count INTEGER,
                status TEXT, liability INTEGER, response_id TEXT UNIQUE, receipt BLOB,
                PRIMARY KEY (episode, turn)
            );
            CREATE TABLE IF NOT EXISTS episodes (id TEXT PRIMARY KEY, status TEXT, trace BLOB, evaluation BLOB);
            CREATE TABLE IF NOT EXISTS matched_groups (
                id TEXT PRIMARY KEY, status TEXT NOT NULL CHECK(status IN ('running', 'done')),
                slots INTEGER NOT NULL CHECK(slots >= 0)
            );
            CREATE TABLE IF NOT EXISTS group_episodes (
                episode TEXT PRIMARY KEY, group_id TEXT NOT NULL REFERENCES matched_groups(id),
                position INTEGER NOT NULL, UNIQUE(group_id, position)
            );
            """
        )
        self.db.execute("INSERT OR IGNORE INTO campaign VALUES (1,?,?,?,NULL)", (manifest, self.cap, self.prior))
        row = self.db.execute("SELECT manifest,cap,prior,halt FROM campaign").fetchone()
        if row[:3] != (manifest, self.cap, self.prior):
            raise LedgerError("Saved campaign identity differs")
        self.halt_reason = row[3]
        if (
            self.db.execute("SELECT 1 FROM calls WHERE status!='settled'").fetchone()
            or self.db.execute("SELECT 1 FROM episodes WHERE status='running'").fetchone()
            or self.db.execute("SELECT 1 FROM matched_groups WHERE status='running'").fetchone()
        ):
            self.halt("Interrupted attempt requires offline review before any further dispatch")

    def close(self) -> None:
        self.db.close()
        self.lock.close()

    @contextmanager
    def _write(self) -> Iterator[None]:
        with self.mutex:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                yield
                self.db.execute("COMMIT")
            except BaseException:
                if self.db.in_transaction:
                    self.db.execute("ROLLBACK")
                raise

    def halt(self, reason: str) -> None:
        with self.mutex:
            if self.halt_reason is None:
                self.halt_reason = reason
            self.db.execute("UPDATE campaign SET halt=COALESCE(halt,?) WHERE id=1", (self.halt_reason,))

    def _ready(self) -> None:
        if self.halt_reason:
            raise LedgerError(self.halt_reason)

    def begin_group(self, group: str, episodes: tuple[str, ...]) -> GroupStart:
        if len(episodes) != len(Arm) or len(set(episodes)) != len(Arm):
            raise LedgerError("A matched group requires one distinct episode per arm")
        with self._write():
            self._ready()
            row = self.db.execute("SELECT status FROM matched_groups WHERE id=?", (group,)).fetchone()
            if row:
                members = tuple(
                    member[0] for member in self.db.execute(
                        "SELECT episode FROM group_episodes WHERE group_id=? ORDER BY position", (group,)
                    )
                )
                if members == episodes and row[0] == "done":
                    return GroupStart.FINISHED
                raise LedgerError("Matched group already reserved or its episode identities differ")
            active_slots = self._open_slots()
            if self.total() + GROUP_RESERVE > self.cap:
                active_group = self.db.execute("SELECT 1 FROM matched_groups WHERE status='running'").fetchone()
                settled = self._call_cost("settled")
                if not active_group or self.prior + settled + GROUP_RESERVE > self.cap:
                    return GroupStart.BUDGET_STOP
                return GroupStart.WAIT_FOR_SPACE
            if any(self.db.execute("SELECT 1 FROM episodes WHERE id=?", (episode,)).fetchone() for episode in episodes):
                raise LedgerError("Matched group contains an episode with a saved attempt")
            self.db.execute(
                "INSERT INTO matched_groups VALUES (?,'running',?)",
                (group, GROUP_CALL_LIMIT),
            )
            self.db.executemany(
                "INSERT INTO group_episodes VALUES (?,?,?)",
                [(episode, group, position) for position, episode in enumerate(episodes)],
            )
            if self._open_slots() != active_slots + GROUP_CALL_LIMIT:
                raise LedgerError("Matched group reservation did not add the expected slots")
            return GroupStart.STARTED

    def begin_episode(self, episode: str) -> bool:
        with self._write():
            self._ready()
            row = self.db.execute("SELECT status FROM episodes WHERE id=?", (episode,)).fetchone()
            if row:
                if row[0] == "done":
                    return False
                raise LedgerError("Episode already has an unresolved attempt")
            membership = self.db.execute(
                "SELECT group_id,position FROM group_episodes WHERE episode=?", (episode,)
            ).fetchone()
            if membership:
                group, position = membership
                previous = self.db.execute(
                    "SELECT COUNT(*) FROM group_episodes AS members JOIN episodes ON episodes.id=members.episode "
                    "WHERE members.group_id=? AND members.position<? AND episodes.status='done'",
                    (group, position),
                ).fetchone()[0]
                if previous != position:
                    raise LedgerError("Matched episodes must follow their saved order")
            self.db.execute("INSERT INTO episodes VALUES (?,'running',NULL,NULL)", (episode,))
            return True

    def finish_episode(self, episode: str, trace: dict[str, object], evaluation: dict[str, object]) -> None:
        with self._write():
            calls, unsettled = self.db.execute(
                "SELECT COUNT(*),COALESCE(SUM(status!='settled'),0) FROM calls WHERE episode=?", (episode,)
            ).fetchone()
            if calls > MODEL_TURN_LIMIT or (unsettled and not self.halt_reason):
                raise LedgerError("Episode has calls outside its finishing contract")
            changed = self.db.execute(
                "UPDATE episodes SET status='done',trace=?,evaluation=? WHERE id=? AND status='running'",
                (write_json(trace), write_json(evaluation), episode),
            ).rowcount
            if changed != 1:
                raise LedgerError("Episode finalization identity differs")
            membership = self.db.execute("SELECT group_id FROM group_episodes WHERE episode=?", (episode,)).fetchone()
            if not membership:
                return
            group = membership[0]
            self._take_slots(group, MODEL_TURN_LIMIT - calls)
            remaining_episodes = self.db.execute(
                "SELECT 1 FROM group_episodes AS members LEFT JOIN episodes ON episodes.id=members.episode "
                "WHERE members.group_id=? AND (episodes.status IS NULL OR episodes.status!='done')",
                (group,),
            ).fetchone()
            if not remaining_episodes:
                changed = self.db.execute(
                    "UPDATE matched_groups SET status='done' WHERE id=? AND status='running' AND slots=0", (group,)
                ).rowcount
                if changed != 1:
                    raise LedgerError("Finished matched group still has reserved slots")

    def _take_slots(self, group: str, count: int) -> None:
        changed = self.db.execute(
            "UPDATE matched_groups SET slots=slots-? WHERE id=? AND status='running' AND slots>=?",
            (count, group, count),
        ).rowcount
        if changed != 1:
            raise LedgerError("Matched group has no matching reservation slots")

    def prepare(self, episode: str, turn: int, request_hash: str, count_hash: str) -> None:
        with self._write():
            self._ready()
            if not 1 <= turn <= MODEL_TURN_LIMIT:
                raise LedgerError("Call is outside the episode budget")
            if self.db.execute("SELECT status FROM episodes WHERE id=?", (episode,)).fetchone() != ("running",):
                raise LedgerError("Call requires a running episode")
            if self.db.execute("SELECT 1 FROM calls WHERE episode=? AND turn=?", (episode, turn)).fetchone():
                raise LedgerError("Duplicate call ID; token count and generation both prohibited")
            prior_calls = self.db.execute(
                "SELECT COUNT(*), COALESCE(SUM(status!='settled'),0) FROM calls WHERE episode=?", (episode,)
            ).fetchone()
            if prior_calls != (turn - 1, 0):
                raise LedgerError("Calls must follow their saved order and settled usage")
            membership = self.db.execute("SELECT group_id FROM group_episodes WHERE episode=?", (episode,)).fetchone()
            if membership:
                self._take_slots(membership[0], 1)
            elif self.total() + CALL_RESERVE > self.cap:
                raise LedgerError("Aggregate budget cannot cover another full reservation")
            self.db.execute(
                "INSERT INTO calls VALUES (?,?,?,?,NULL,'counting',?,NULL,NULL)",
                (episode, turn, request_hash, count_hash, CALL_RESERVE),
            )

    def counted(self, episode: str, turn: int, count: int) -> None:
        if type(count) is not int or not 0 <= count <= INPUT_TOKEN_LIMIT:
            raise LedgerError("Exact input count is outside the call limit")
        liability = count * INPUT_RATE_PICO_USD + OUTPUT_TOKEN_LIMIT * OUTPUT_RATE_PICO_USD
        with self._write():
            self._ready()
            changed = self.db.execute(
                "UPDATE calls SET status='reserved',input_count=?,liability=? "
                "WHERE episode=? AND turn=? AND status='counting'",
                (count, liability, episode, turn),
            ).rowcount
            if changed != 1:
                raise LedgerError("Token count reservation identity differs")

    def dispatch(self, episode: str, turn: int) -> None:
        with self._write():
            self._ready()
            changed = self.db.execute(
                "UPDATE calls SET status='dispatched' WHERE episode=? AND turn=? AND status='reserved'",
                (episode, turn),
            ).rowcount
            if changed != 1:
                raise LedgerError("Generation dispatch identity differs")

    def capture(self, episode: str, turn: int, receipt: dict[str, object]) -> None:
        with self._write():
            changed = self.db.execute(
                "UPDATE calls SET receipt=? WHERE episode=? AND turn=? AND status='dispatched' AND receipt IS NULL",
                (write_json(receipt), episode, turn),
            ).rowcount
            if changed != 1:
                raise LedgerError("Missing reservation or duplicate receipt")

    def settle(
        self, episode: str, turn: int, request_hash: str, response_id: str,
        input_tokens: int, output_tokens: int, receipt: dict[str, object],
    ) -> None:
        if any(type(value) is not int or value < 0 for value in (input_tokens, output_tokens)):
            raise LedgerError("Call usage is invalid")
        cost = input_tokens * INPUT_RATE_PICO_USD + output_tokens * OUTPUT_RATE_PICO_USD
        with self.mutex:
            with self._write():
                row = self.db.execute(
                    "SELECT request_hash,status,liability,receipt,input_count FROM calls WHERE episode=? AND turn=?",
                    (episode, turn),
                ).fetchone()
                payload = write_json(receipt)
                if not row or row[:2] != (request_hash, "dispatched") or row[3] != payload:
                    raise LedgerError("Settlement identity or saved receipt differs")
                breach = cost > row[2] or input_tokens != row[4] or output_tokens > OUTPUT_TOKEN_LIMIT
                self.db.execute(
                    "UPDATE calls SET status='settled',liability=?,response_id=? WHERE episode=? AND turn=?",
                    (cost, response_id, episode, turn),
                )
                if breach or self.total() > self.cap:
                    self.halt("Provider usage differed from its exact count or output cap")
            if breach or self.total() > self.cap:
                raise LedgerError("Recorded provider usage exceeded or differed from its allowance")

    def _call_cost(self, status: str | None = None) -> int:
        if status is not None:
            return int(self.db.execute(
                "SELECT COALESCE(SUM(liability),0) FROM calls WHERE status=?", (status,)
            ).fetchone()[0])
        return int(self.db.execute("SELECT COALESCE(SUM(liability),0) FROM calls").fetchone()[0])

    def _open_slots(self) -> int:
        return int(self.db.execute(
            "SELECT COALESCE(SUM(slots),0) FROM matched_groups WHERE status='running'"
        ).fetchone()[0])

    def total(self) -> int:
        with self.mutex:
            return self.prior + self._call_cost() + self._open_slots() * CALL_RESERVE

    def snapshot(self) -> dict[str, object]:
        with self.mutex:
            settled = self._call_cost("settled")
            return {
                "aggregate_liability_pico_usd": self.total(), "prior_pico_usd": self.prior,
                "settled_new_pico_usd": settled, "unsettled_pico_usd": self._call_cost() - settled,
                "group_reserved_pico_usd": self._open_slots() * CALL_RESERVE,
                "calls": dict(self.db.execute("SELECT status,COUNT(*) FROM calls GROUP BY status")),
                "episodes": dict(self.db.execute("SELECT status,COUNT(*) FROM episodes GROUP BY status")),
                "groups": dict(self.db.execute("SELECT status,COUNT(*) FROM matched_groups GROUP BY status")),
                "halt": self.halt_reason,
            }
