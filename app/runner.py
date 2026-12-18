"""Background job runner: worker thread, thread-safe progress, stop flag.

No streamlit import here. The worker never touches the screen; the screen reads
`Job.snapshot()`, which returns a plain copy taken under a lock.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

MAX_LOG_LINES = 200


@dataclass
class Snapshot:
    """Immutable-by-convention copy of a job's state, safe to read anywhere."""

    state: str = "idle"  # idle | running | done | stopped | error
    fraction: float = 0.0
    log: list[str] = field(default_factory=list)
    result: Any = None
    error: str | None = None
    tries: int = 0


class Progress:
    """Thread-safe progress object handed to the worker function."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._fraction = 0.0
        self._tries = 0
        self._log: deque[str] = deque(maxlen=MAX_LOG_LINES)

    def report(self, fraction: float, line: str | None = None, tries: int | None = None) -> None:
        with self._lock:
            self._fraction = min(1.0, max(0.0, float(fraction)))
            if tries is not None:
                self._tries = tries
            if line is not None:
                self._log.append(line)

    def read(self) -> tuple[float, int, list[str]]:
        with self._lock:
            return self._fraction, self._tries, list(self._log)


class Job:
    """Runs `fn(progress, should_stop)` on a daemon thread.

    `fn` returns the result. It must poll `should_stop()` and return early when True.
    """

    def __init__(self, fn: Callable[[Progress, Callable[[], bool]], Any]) -> None:
        self._fn = fn
        self._progress = Progress()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._state = "idle"
        self._result: Any = None
        self._error: str | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        with self._lock:
            if self._state == "running":
                return
            self._state = "running"
        self._thread = threading.Thread(target=self._run, daemon=True, name="simworld-job")
        self._thread.start()

    def _run(self) -> None:
        try:
            result = self._fn(self._progress, self._stop.is_set)
            with self._lock:
                self._result = result
                self._state = "stopped" if self._stop.is_set() else "done"
        except Exception as exc:  # report to the screen instead of dying silently
            with self._lock:
                self._error = f"{type(exc).__name__}: {exc}"
                self._state = "error"

    def request_stop(self) -> None:
        self._stop.set()

    @property
    def running(self) -> bool:
        with self._lock:
            return self._state == "running"

    def join(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    def snapshot(self) -> Snapshot:
        fraction, tries, log = self._progress.read()
        with self._lock:
            return Snapshot(
                state=self._state,
                fraction=fraction,
                log=log,
                result=self._result,
                error=self._error,
                tries=tries,
            )


def fake_job(seconds: float = 10.0, tick: float = 0.05) -> Callable[[Progress, Callable[[], bool]], dict]:
    """Return a worker that pretends to search for `seconds`, logging like the real engine will."""

    def _work(progress: Progress, should_stop: Callable[[], bool]) -> dict:
        start = time.monotonic()
        tries = 0
        best = 0.0
        last_logged = -1.0
        while True:
            elapsed = time.monotonic() - start
            frac = min(1.0, elapsed / seconds) if seconds > 0 else 1.0
            tries = int(frac * 900)
            temp = 0.5 * (1.0 - frac) ** 2 + 0.001
            best = 0.35 + 0.4 * (1 - (1 - frac) ** 3)
            if frac - last_logged >= 0.012 or frac >= 1.0:
                last_logged = frac
                p_win = min(0.99, best * 0.9 + 0.05)
                p_dis = max(0.005, 0.08 * (1 - frac) + 0.025)
                line = (
                    f">> try {tries} | temp {temp:.3f} | best {best:.2f} | "
                    f"P(win) {p_win * 100:.0f}% | P(disaster) {p_dis * 100:.1f}%"
                )
                progress.report(frac, line, tries)
            else:
                progress.report(frac, None, tries)
            if should_stop():
                progress.report(frac, ">> stopped by user", tries)
                return {"tries": tries, "best": best, "stopped": True}
            if frac >= 1.0:
                progress.report(1.0, ">> done", tries)
                return {"tries": tries, "best": best, "stopped": False}
            time.sleep(tick)

    return _work
