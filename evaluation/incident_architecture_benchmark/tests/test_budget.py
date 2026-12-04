"""Cross-process cap and prior-exposure guards; no model calls."""

import hashlib
import multiprocessing
import os
import tempfile
import unittest
from pathlib import Path
from typing import Protocol


class ResultQueue(Protocol):
    def put(self, value: str) -> None: ...


from architecture_study.budget import (
    CALL_RESERVE,
    MAX_PLAN_COST,
    STUDY_COST_LIMIT,
    BudgetError,
    Ledger,
)

PRIOR_EXPOSURE = 67698675000


def compete(
    path: str, cap: int, prior: dict[str, object], name: str, queue: ResultQueue
) -> None:
    book = Ledger(Path(path), cap, prior)
    try:
        book.reserve(name, "request", 50)
        queue.put("reserved")
    except BudgetError:
        queue.put("cap_rejected")
    finally:
        book.connection.close()


class BudgetTests(unittest.TestCase):
    def prior(self, root: Path) -> dict[str, object]:
        path = root / "prior.sqlite"
        book = Ledger(path)
        book.reserve("prior-call", "prior-hash", 1)
        book.connection.close()
        return {
            "total_exposure_pico_usd": CALL_RESERVE,
            "worker_pid": 999999999,
            "worker_start_ticks": "0",
            "ledger": str(path),
            "ledger_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }

    def test_all_360_fit_including_prior_unknown_call(self) -> None:
        self.assertEqual(MAX_PLAN_COST + PRIOR_EXPOSURE, 5499234675000)
        self.assertLess(MAX_PLAN_COST + PRIOR_EXPOSURE, STUDY_COST_LIMIT)

    def test_atomic_shared_cap_across_processes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prior = self.prior(root)
            path = root / "new.sqlite"
            cap = 2 * CALL_RESERVE
            Ledger(path, cap, prior).connection.close()
            context = multiprocessing.get_context("fork")
            queue = context.Queue()
            children = [
                context.Process(
                    target=compete, args=(str(path), cap, prior, str(i), queue)
                )
                for i in range(2)
            ]
            for child in children:
                child.start()
            for child in children:
                child.join(10)
                self.assertEqual(child.exitcode, 0)
            self.assertEqual(
                sorted(queue.get(timeout=1) for _ in children),
                ["cap_rejected", "reserved"],
            )
            book = Ledger(path, cap, prior)
            self.assertEqual(book.exposure(), cap)
            book.connection.close()

    def test_changed_prior_or_active_worker_blocks_before_reservation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prior = self.prior(root)
            active = {
                **prior,
                "worker_pid": os.getpid(),
                "worker_start_ticks": Path(f"/proc/{os.getpid()}/stat")
                .read_text()
                .split()[21],
            }
            book = Ledger(root / "active.sqlite", prior_record=active)
            with self.assertRaisesRegex(BudgetError, "paused"):
                book.reserve("new", "hash", 1)
            self.assertEqual(book.exposure(), CALL_RESERVE)
            Path(str(prior["ledger"])).write_bytes(b"changed test file")
            book = Ledger(root / "changed.sqlite", prior_record=prior)
            with self.assertRaisesRegex(BudgetError, "ledger changed"):
                book.reserve("new", "hash", 1)

    def test_unsettled_and_duplicate_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            book = Ledger(root / "book.sqlite")
            book.reserve("one", "hash", 100)
            with self.assertRaises(BudgetError):
                book.reserve("one", "hash", 100)
            with self.assertRaises(BudgetError):
                book.settle("one", "hash", "receipt", {})
            self.assertEqual(book.exposure(), CALL_RESERVE)
            self.assertEqual(book.unsettled(), ["one"])
            book.settle(
                "one", "hash", "receipt", {"input_tokens": 100, "output_tokens": 100}
            )
            with self.assertRaises(BudgetError):
                book.settle(
                    "one",
                    "hash",
                    "receipt",
                    {"input_tokens": 100, "output_tokens": 100},
                )


if __name__ == "__main__":
    unittest.main()
