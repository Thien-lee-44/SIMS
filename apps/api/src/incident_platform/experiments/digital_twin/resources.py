"""Sample local resident memory and CPU without treating API waiting as CPU work."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from types import TracebackType
from typing import Self

import psutil

from .common import JsonObject


def folder_bytes(path: Path) -> int:
    return (
        sum(item.stat().st_size for item in path.rglob("*") if item.is_file())
        if path.exists()
        else 0
    )


class ResourceSample:
    """RSS is a sampled sum, not unique pages or the whole machine's RAM use."""

    def __init__(self, interval_seconds: float = 0.05) -> None:
        self.interval = interval_seconds
        self.process = psutil.Process()
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._watch, daemon=True)
        self.start_cpu = 0.0
        self.initial_rss: int | None = None
        self.peak_rss: int | None = None
        self.sample_count = 0
        self.failures = 0
        self.parent_cpu = 0.0

    def _sample(self) -> None:
        try:
            processes = [self.process] + self.process.children(recursive=True)
            resident = 0
            for process in processes:
                try:
                    resident += process.memory_info().rss
                except psutil.NoSuchProcess:
                    continue
            self.sample_count += 1
            if self.initial_rss is None:
                self.initial_rss = resident
            self.peak_rss = max(self.peak_rss or 0, resident)
        except (psutil.Error, OSError):
            self.failures += 1

    def _watch(self) -> None:
        while not self.stop_event.wait(self.interval):
            self._sample()

    def __enter__(self) -> Self:
        self.start_cpu = time.process_time()
        self._sample()
        self.thread.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.stop_event.set()
        self.thread.join()
        self._sample()
        self.parent_cpu = time.process_time() - self.start_cpu

    def measured(self) -> JsonObject:
        return {
            "parent_cpu_seconds": self.parent_cpu,
            "peak_rss_bytes": self.peak_rss,
            "rss_delta_bytes": self.peak_rss - self.initial_rss
            if self.initial_rss is not None and self.peak_rss is not None
            else None,
            "memory_sampling": {
                "interval_seconds": self.interval,
                "samples": self.sample_count,
                "failed_samples": self.failures,
                "scope": "Sum of resident bytes in the runner and descendants; shared pages can be counted more than once; peaks between samples may be missed",
            },
        }
