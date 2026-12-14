"""V4.10.1 training schedule and delayed batch discovery, independent of torch.

Mirrors `delayed_train`, `BatchDiscovery`, `context_phase`, `bounded_dispatch`
and `make_optimizer`'s learning-rate schedule from the pinned V4.10.1 runner.
The only adaptation is memory admission: JAX used XLA compiler memory analysis
and `device.memory_stats()`; the CUDA port uses the torch allocator counters
passed in by the training loop through `memory_probe`.
"""

from __future__ import annotations

from typing import Callable

from . import v4101_reference as ref


def context_phase(tokens: int, short_batch: int = 3) -> str:
    return "long" if tokens % 4000000 >= 3000000 else "short"


def tokens_to_boundary(tokens: int) -> int:
    position = tokens % 4000000
    return (3000000 if position < 3000000 else 4000000) - position


def learning_rate_for_update(config: dict, update_index: int) -> float:
    """Optax linear_schedule(0, lr, 5) then constant_schedule(lr)."""
    warmup = int(config["warmup_updates"])
    lr = float(config["learning_rate"])
    if update_index < warmup:
        return lr * update_index / warmup
    return lr


def memory_snapshot(elapsed: float, capacity: int | None, allocated: int | None,
                    reserved: int | None, peak_allocated: int | None) -> dict:
    sample = {"training_elapsed_seconds": float(elapsed),
              "bytes_in_use": None if allocated is None else int(allocated),
              "bytes_limit": None if capacity is None else int(capacity),
              "bytes_reserved": None if reserved is None else int(reserved),
              "peak_bytes_in_use": None if peak_allocated is None else int(peak_allocated),
              "peak_bytes_reserved": None}
    limit = sample["bytes_limit"]
    for key, result in (("bytes_in_use", "active_percent"), ("bytes_reserved", "reserved_percent")):
        sample[result] = 100. * sample[key] / limit if limit and sample[key] is not None else None
    return sample


def is_memory_error(error: BaseException) -> bool:
    name = type(error).__name__.lower()
    if "outofmemory" in name or "memoryerror" in name:
        return True
    message = str(error).lower()
    return any(marker in message for marker in (
        "out of memory", "outofmemory", "cuda error", "cublas", "failed to allocate",
        "bad_alloc", "resource exhausted", "resource_exhausted"))


class BatchDiscovery:
    """Delayed bounded batch discovery, faithful to V4.10.1.

    Semantics kept: +1 candidates, 16-update measurement windows, 2% useful
    throughput acceptance, lock once without rechecking, safety cap 32,
    256-update discovery budget, 85% memory admission, <60 s wall-clock lock.
    """

    def __init__(self, config: dict):
        self.config = config
        self.updates = 0
        self.turn = "short"
        self.finished_at_update = None
        self.contexts = {
            mode: {
                "current_batch": config.get("discovery_initial_batches", {"short": 3, "long": 1})[mode],
                "selected_batch": config.get("discovery_initial_batches", {"short": 3, "long": 1})[mode],
                "selected_tps": None,
                "locked": False,
                "lock_reason": None,
                "observations": [],
                "window_updates": 0,
                "window_tokens": 0,
                "window_seconds": 0.0,
            }
            for mode in ("short", "long")
        }

    def finished(self) -> bool:
        return all(row["locked"] for row in self.contexts.values())

    def mode(self) -> str:
        if self.finished():
            raise ValueError("The batch controller is locked and must not be called again.")
        if self.contexts[self.turn]["locked"]:
            self.turn = "long" if self.turn == "short" else "short"
        return self.turn

    def remaining_in_window(self, mode: str) -> int:
        return min(
            self.config["discovery_window_updates"] - self.contexts[mode]["window_updates"],
            self.config["discovery_max_updates"] - self.updates,
        )

    def observe(self, mode: str, metrics: dict, seconds: float) -> bool:
        row = self.contexts[mode]
        row["window_updates"] += int(metrics["updates"])
        row["window_tokens"] += int(metrics["tokens"])
        row["window_seconds"] += float(seconds)
        self.updates += int(metrics["updates"])
        return row["window_updates"] == self.config["discovery_window_updates"]

    def lock(self, mode: str, reason: str) -> None:
        row = self.contexts[mode]
        row["locked"], row["lock_reason"] = True, reason

    def lock_all(self, reason: str) -> None:
        for mode in self.contexts:
            if not self.contexts[mode]["locked"]:
                self.lock(mode, reason)

    def choose(self, mode: str, state: dict, remaining_seconds: float,
               elapsed: float, memory_probe: Callable[[str, int], dict] | None = None) -> dict:
        row = self.contexts[mode]
        batch = row["current_batch"]
        tps = row["window_tokens"] / row["window_seconds"]
        check = {"at_update": int(state["step"]), "discovery_updates": self.updates,
                 "mode": mode, "batch": batch, "window_updates": row["window_updates"],
                 "window_tokens": row["window_tokens"],
                 "dispatch_seconds": row["window_seconds"],
                 "tokens_per_second": tps,
                 "previous_selected_tokens_per_second": row["selected_tps"],
                 "elapsed_seconds": elapsed}
        improves = row["selected_tps"] is None or tps >= row["selected_tps"] * 1.02
        if improves:
            row["selected_batch"], row["selected_tps"] = batch, tps
        else:
            self.lock(mode, "Larger batch did not improve useful dispatch tokens/s by at least 2%.")
        row["observations"].append({"batch": batch, "updates": row["window_updates"],
                                    "tokens": row["window_tokens"],
                                    "dispatch_seconds": row["window_seconds"],
                                    "tokens_per_second": tps, "accepted": improves})
        if self.updates >= self.config["discovery_max_updates"]:
            self.lock_all("The 256-update discovery budget is exhausted; retain measured batches.")
        if not row["locked"]:
            probe = memory_probe(mode, batch) if memory_probe is not None else {}
            check.update(probe)
            limit = probe.get("device_capacity_bytes")
            candidate = batch + 1
            estimated = probe.get("projected_next_peak_bytes")
            if batch >= self.config.get("discovery_memory_caps", {}).get(mode, self.config["safety_batch_cap"]):
                self.lock(mode, "Memory-failure upper bound or safety cap reached; retain measured batch.")
            elif batch >= self.config["safety_batch_cap"]:
                self.lock(mode, "Safety batch cap reached; no claim of a global optimum.")
            elif estimated is None or limit is None:
                self.lock(mode, "Memory estimate or device capacity unavailable; retain measured batch.")
            elif remaining_seconds < 60.0:
                self.lock_all("Under 60 seconds remain in the training wall budget; end discovery.")
            elif estimated > limit * self.config["memory_budget_fraction"]:
                self.lock(mode, "Candidate executable exceeds the memory budget or has no estimate; never executed.")
            else:
                row["current_batch"] = candidate
                check["next_candidate_batch"] = candidate
        check.update(action="lock" if row["locked"] else "increase",
                     selected_batch=row["selected_batch"],
                     reason=row["lock_reason"] or "Measure the next admitted batch using real training updates.")
        row["window_updates"] = row["window_tokens"] = 0
        row["window_seconds"] = 0.0
        self.turn = "long" if mode == "short" else "short"
        return check

    def report(self) -> dict:
        return {
            "maximum_discovery_updates": self.config["discovery_max_updates"],
            "discovery_updates": self.updates,
            "window_updates": self.config["discovery_window_updates"],
            "both_locked": self.finished(),
            "finished_at_update": self.finished_at_update,
            "selected_batches": {mode: row["selected_batch"] for mode, row in self.contexts.items()},
            "contexts": self.contexts,
            "scope": "Largest measured reasonable batch within a bounded real-training search; not a proof of the physical OOM limit.",
        }


def memory_discovery_fallback(config: dict, mode: str, batch: int, error: BaseException,
                              stage: str, update: int) -> None:
    if not is_memory_error(error):
        raise error
    if batch <= 1:
        raise RuntimeError(
            "Memory failure at 1x%d; batch discovery cannot reduce below one sequence."
            % (1024 if mode == "short" else 2048)
        ) from error
    config["early_memory_discovery"] = True
    config.setdefault("discovery_initial_batches", {"short": 3, "long": 1})[mode] = 1
    config.setdefault("discovery_memory_caps", {})[mode] = batch - 1
    config.setdefault("memory_discovery_events", []).append({
        "mode": mode, "failed_batch": batch, "fallback_batch": 1,
        "stage": stage, "at_update": update,
        "error_type": type(error).__name__, "error": str(error),
    })
    print("MEMORY FALLBACK: %s batch %d -> 1; start discovery early, excluding failed batch %d."
          % (mode, batch, batch), flush=True)


def bounded_dispatch(prefix_tokens, rows: int, batch: int, proposed: int,
                     tokens: int, short_batch: int = 3) -> int:
    """Switch on the first complete optimizer update crossing a token boundary."""
    remaining = tokens_to_boundary(tokens)
    start = int(ref.completed_prefix(prefix_tokens, rows))
    for count in range(1, proposed + 1):
        if int(ref.completed_prefix(prefix_tokens, rows + count * batch)) - start >= remaining:
            return count
    return proposed
