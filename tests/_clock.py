"""A made-up clock for tests of the live loop, whose budget is seconds of time.perf_counter: with it the work a budget pays for is the same on every machine, busy or not."""
from __future__ import annotations


class Clock:
    """time.perf_counter of a machine on which each reading comes `step` seconds after the one before (monkeypatch.setattr(time, "perf_counter", Clock(step)))."""

    def __init__(self, step: float):
        self.t, self.step = 0.0, step

    def __call__(self) -> float:
        self.t += self.step
        return self.t

    def sleep(self, seconds: float) -> None:
        """time.sleep on this clock: work that takes so long, at once (with step 0 nothing else takes any time)."""
        self.t += seconds
