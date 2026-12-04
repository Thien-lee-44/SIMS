"""One process lock and atomic aggregate reservations for three family workers."""
import fcntl
import sqlite3
import threading
from pathlib import Path

from .contracts import CALL_RESERVE, INPUT_RATE_PICO_USD, OUTPUT_RATE_PICO_USD, write_json
from .ledger import LedgerError

SQLITE_BUSY_SECONDS = 5

class SharedLedger:
    def __init__(self, path: Path, manifest: str, cap: int, prior: int):
        path.parent.mkdir(parents=True, exist_ok=True)
        if type(cap) is not int or type(prior) is not int or not 0 <= prior < cap:
            raise LedgerError("Invalid aggregate budget")
        self.lock = path.with_suffix('.lock').open('a+b')
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.lock.close()
            raise LedgerError("Another campaign supervisor owns this ledger")
        self.mutex = threading.RLock()
        self.db = sqlite3.connect(path, timeout=SQLITE_BUSY_SECONDS, isolation_level=None, check_same_thread=False)
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.execute('CREATE TABLE IF NOT EXISTS campaign (id INTEGER PRIMARY KEY CHECK(id=1),manifest TEXT,cap INTEGER,prior INTEGER,halt TEXT)')
        self.db.execute('CREATE TABLE IF NOT EXISTS calls (episode TEXT,turn INTEGER,request_hash TEXT,count_hash TEXT,input_count INTEGER,status TEXT,liability INTEGER,response_id TEXT UNIQUE,receipt BLOB,PRIMARY KEY(episode,turn))')
        self.db.execute('CREATE TABLE IF NOT EXISTS episodes (id TEXT PRIMARY KEY,status TEXT,trace BLOB,evaluation BLOB)')
        self.db.execute("INSERT OR IGNORE INTO campaign VALUES (1,?,?,?,NULL)",(manifest,cap,prior))
        if self.db.execute('SELECT manifest,cap,prior FROM campaign').fetchone() != (manifest,cap,prior):
            self.close(); raise LedgerError('Frozen campaign identity differs')
        self.cap, self.prior = cap, prior
        if self.db.execute("SELECT 1 FROM calls WHERE status!='settled'").fetchone() or self.db.execute("SELECT 1 FROM episodes WHERE status='running'").fetchone():
            self.halt('Interrupted attempt requires offline reconciliation; never resend automatically')

    def close(self):
        self.db.close(); self.lock.close()

    def halt(self, reason):
        with self.mutex:
            self.db.execute('UPDATE campaign SET halt=COALESCE(halt,?) WHERE id=1',(reason,))

    def _ready(self):
        reason = self.db.execute('SELECT halt FROM campaign').fetchone()[0]
        if reason: raise LedgerError(reason)

    def begin_episode(self, episode):
        with self.mutex:
            self._ready()
            row = self.db.execute('SELECT status FROM episodes WHERE id=?',(episode,)).fetchone()
            if row:
                if row[0] == 'done': return False
                raise LedgerError('Episode already has an unresolved attempt')
            self.db.execute("INSERT INTO episodes VALUES (?,'running',NULL,NULL)",(episode,))
            return True

    def finish_episode(self, episode, trace, evaluation):
        with self.mutex:
            changed = self.db.execute("UPDATE episodes SET status='done',trace=?,evaluation=? WHERE id=? AND status='running'",(write_json(trace),write_json(evaluation),episode)).rowcount
            if changed != 1: raise LedgerError('Episode finalization identity differs')

    def prepare(self, episode, turn, request_hash, count_hash):
        with self.mutex:
            self.db.execute('BEGIN IMMEDIATE')
            try:
                self._ready()
                if self.db.execute('SELECT 1 FROM calls WHERE episode=? AND turn=?',(episode,turn)).fetchone():
                    raise LedgerError('Duplicate call ID; token count and generation both prohibited')
                if self.total() + CALL_RESERVE > self.cap:
                    raise LedgerError('Aggregate budget cannot cover another full reservation')
                self.db.execute("INSERT INTO calls VALUES (?,?,?,?,NULL,'counting',?,NULL,NULL)",(episode,turn,request_hash,count_hash,CALL_RESERVE))
                self.db.execute('COMMIT')
            except BaseException:
                self.db.execute('ROLLBACK'); raise

    def counted(self, episode, turn, count):
        with self.mutex:
            self._ready()
            changed = self.db.execute("UPDATE calls SET status='reserved',input_count=? WHERE episode=? AND turn=? AND status='counting'",(count,episode,turn)).rowcount
            if changed != 1: raise LedgerError('Token-count reservation identity differs')

    def dispatch(self, episode, turn):
        with self.mutex:
            self._ready()
            changed = self.db.execute("UPDATE calls SET status='dispatched' WHERE episode=? AND turn=? AND status='reserved'",(episode,turn)).rowcount
            if changed != 1: raise LedgerError('Generation dispatch identity differs')

    def capture(self, episode, turn, receipt):
        with self.mutex:
            changed = self.db.execute("UPDATE calls SET receipt=? WHERE episode=? AND turn=? AND status='dispatched' AND receipt IS NULL",(write_json(receipt),episode,turn)).rowcount
            if changed != 1: raise LedgerError('Missing reservation or duplicate receipt')

    def settle(self, episode, turn, request_hash, response_id, input_tokens, output_tokens, receipt):
        cost = input_tokens * INPUT_RATE_PICO_USD + output_tokens * OUTPUT_RATE_PICO_USD
        with self.mutex:
            self.db.execute('BEGIN IMMEDIATE')
            try:
                row = self.db.execute('SELECT request_hash,status FROM calls WHERE episode=? AND turn=?',(episode,turn)).fetchone()
                if row != (request_hash,'dispatched'): raise LedgerError('Settlement identity differs')
                self.db.execute("UPDATE calls SET status='settled',liability=?,response_id=?,receipt=? WHERE episode=? AND turn=?",(cost,response_id,write_json(receipt),episode,turn))
                self.db.execute('COMMIT')
            except BaseException:
                self.db.execute('ROLLBACK'); raise
            if cost > CALL_RESERVE or self.total() > self.cap:
                self.halt('Actual liability exceeded reserve'); raise LedgerError('Reservation breached')

    def total(self):
        with self.mutex:
            return self.prior + self.db.execute('SELECT COALESCE(SUM(liability),0) FROM calls').fetchone()[0]

    def snapshot(self):
        with self.mutex:
            return {'aggregate_liability_pico_usd': self.total(), 'prior_pico_usd': self.prior,
                    'calls': dict(self.db.execute('SELECT status,COUNT(*) FROM calls GROUP BY status')),
                    'episodes': dict(self.db.execute('SELECT status,COUNT(*) FROM episodes GROUP BY status')),
                    'halt': self.db.execute('SELECT halt FROM campaign').fetchone()[0]}
