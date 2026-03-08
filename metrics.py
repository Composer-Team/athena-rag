"""Lightweight metrics collector toggled by a single config flag."""

from __future__ import annotations

import json
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, Generator


class MetricsCollector:
    """Collect wall-clock timing metrics for pipeline stages.

    When *enabled* is ``False`` every method is a no-op so callers don't need
    conditional logic.
    """

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self.records: list[tuple[str, float]] = []

    @contextmanager
    def timed(self, label: str) -> Generator[None, None, None]:
        """Context manager that records elapsed seconds under *label*.

        Returns a ``nullcontext`` when collection is disabled.
        """
        if not self.enabled:
            yield
            return
        start = time.perf_counter()
        yield
        elapsed = time.perf_counter() - start
        self.records.append((label, elapsed))

    def summary(self) -> dict[str, float]:
        """Return a ``{label: seconds}`` dict of all recorded timings."""
        return {label: seconds for label, seconds in self.records}

    def save(self, path: str | Path) -> None:
        """Write the summary to a JSON file (no-op when disabled)."""
        if not self.enabled:
            return
        Path(path).write_text(json.dumps(self.summary(), indent=2))
