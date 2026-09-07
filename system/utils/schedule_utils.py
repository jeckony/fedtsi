"""Scheduling helpers shared by FedAdaMaskVIB training and diagnostics."""

import math


def linear_warmup_anneal_strength(progress, warmup, anneal):
    """Return a [0, 1] strength after warm-up and linear annealing.

    ``progress`` may be a communication-round index or a cumulative expected
    client-participation count.  Keeping the calculation independent of that
    choice makes the schedule easy to test and keeps all clients synchronized.
    """
    progress = float(progress)
    warmup = float(warmup)
    anneal = float(anneal)
    if not all(math.isfinite(value) for value in (progress, warmup, anneal)):
        raise ValueError("Schedule values must be finite.")
    if progress < 0.0:
        raise ValueError("Schedule progress must be non-negative.")
    if warmup < 0.0 or anneal < 0.0:
        raise ValueError("Warm-up and annealing lengths must be non-negative.")
    if progress <= warmup:
        return 0.0
    if anneal == 0.0:
        return 1.0
    return float(min(1.0, (progress - warmup) / anneal))


def advance_schedule_progress(
    clock,
    current_progress,
    global_round,
    selected_clients,
    total_clients,
):
    """Advance the synchronized server-side schedule clock by one round."""
    if clock == "global":
        if global_round < 0:
            raise ValueError("Global round must be non-negative.")
        return float(global_round)
    if clock != "participation":
        raise ValueError(f"Unsupported schedule clock: {clock!r}")
    if total_clients <= 0:
        raise ValueError("Total clients must be positive.")
    if selected_clients < 0 or selected_clients > total_clients:
        raise ValueError(
            "Selected-client count must lie between zero and total clients."
        )
    if not math.isfinite(float(current_progress)) or current_progress < 0:
        raise ValueError("Current schedule progress must be finite and non-negative.")
    return float(current_progress) + selected_clients / float(total_clients)
