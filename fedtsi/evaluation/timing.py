"""High-resolution, CUDA-aware server aggregation timing utilities."""

from __future__ import annotations

from contextlib import nullcontext


class NullAggregationTimer:
    """Disable instrumentation when measuring predictive performance only."""

    def measure(self, component):
        return nullcontext()

    def finalize_round(self, round_idx):
        pass

import contextlib
import math
import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, List

import torch


def _synchronize(device: str) -> None:
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


@dataclass
class AggregationTimer:
    """Accumulate named aggregation components and close one record per round."""

    device: str
    expected_rounds: int
    _current: Dict[str, float] = field(default_factory=dict)
    rounds: List[Dict[str, object]] = field(default_factory=list)

    @contextlib.contextmanager
    def measure(self, component: str):
        _synchronize(self.device)
        start = time.perf_counter_ns()
        try:
            yield
        finally:
            _synchronize(self.device)
            elapsed = (time.perf_counter_ns() - start) / 1e9
            if not math.isfinite(elapsed) or elapsed < 0:
                raise RuntimeError(f"Invalid timing for {component}: {elapsed}")
            self._current[component] = self._current.get(component, 0.0) + elapsed

    def finalize_round(self, round_idx: int) -> None:
        expected = len(self.rounds) + 1
        if int(round_idx) != expected:
            raise RuntimeError(
                f"Aggregation timing round order mismatch: got {round_idx}, expected {expected}."
            )
        if not self._current:
            raise RuntimeError(f"No aggregation component was timed in round {round_idx}.")
        components = dict(sorted(self._current.items()))
        self.rounds.append({
            "round": int(round_idx),
            "components_seconds": components,
            "total_seconds": float(sum(components.values())),
        })
        self._current.clear()

    def validate_complete(self) -> None:
        if self._current:
            raise RuntimeError("Unfinalized aggregation timing components remain.")
        if len(self.rounds) != self.expected_rounds:
            raise RuntimeError(
                f"Expected {self.expected_rounds} timed rounds, got {len(self.rounds)}."
            )
        indices = [item["round"] for item in self.rounds]
        if indices != list(range(1, self.expected_rounds + 1)):
            raise RuntimeError("Aggregation timing rounds are incomplete or out of order.")

    def payload(self) -> Dict[str, object]:
        self.validate_complete()
        return {
            "clock": "time.perf_counter_ns",
            "cuda_synchronize": True,
            "unit": "seconds",
            "rounds": self.rounds,
        }


def timed_method(instance, name: str, timer: AggregationTimer) -> None:
    """Wrap a bound method in-place without editing the algorithm source file."""

    original = getattr(instance, name)

    def wrapped(*args, **kwargs):
        with timer.measure(name):
            return original(*args, **kwargs)

    setattr(instance, name, wrapped)


def timed_function(module, name: str, timer: AggregationTimer):
    """Temporarily wrap a module function and return a restoration callback."""

    original = getattr(module, name)

    def wrapped(*args, **kwargs):
        with timer.measure(name):
            return original(*args, **kwargs)

    setattr(module, name, wrapped)

    def restore() -> None:
        setattr(module, name, original)

    return restore


def finalize_on_evaluation(
    instance,
    method_name: str,
    timer: AggregationTimer,
) -> None:
    """Close the current timing record immediately before each round evaluation."""

    original = getattr(instance, method_name)

    def wrapped(round_idx, *args, **kwargs):
        if int(round_idx) > 0:
            timer.finalize_round(int(round_idx))
        return original(round_idx, *args, **kwargs)

    setattr(instance, method_name, wrapped)


def component_totals(rounds: Iterable[Dict[str, object]]) -> Dict[str, float]:
    totals: Dict[str, float] = {}
    for item in rounds:
        for name, value in item["components_seconds"].items():
            totals[name] = totals.get(name, 0.0) + float(value)
    return totals
