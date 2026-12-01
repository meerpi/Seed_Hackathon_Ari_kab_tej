"""Anytime wall-clock and LLM-call budget governor.

Owned by Lane 2 (Kabir). Implements `BudgetGovernorProtocol` from `contracts.py`.
Flips `is_degraded_mode()` at 80% of call or wall-clock budget, disabling optional
voting and EVSE while keeping Stage 3A deterministic gates always active.
"""

from __future__ import annotations

import time
from collections.abc import Callable

from chain_of_command.config import ProfileSettings


class BudgetGovernor:
    """Tracks wall-clock time, LLM calls, token counts, and degraded-mode thresholds."""

    def __init__(
        self,
        profile: ProfileSettings,
        *,
        clock: Callable[[], float] | None = None,
        degraded_ratio: float = 0.8,
    ) -> None:
        self.profile = profile
        self._clock = clock or time.monotonic
        self._degraded_ratio = degraded_ratio
        self._start_time = self._clock()
        self.calls_used = 0
        self.tokens_in = 0
        self.tokens_out = 0
        self.evse_probes_used = 0

    def elapsed_sec(self) -> float:
        """Seconds elapsed since this run's budget governor started."""
        return max(0.0, self._clock() - self._start_time)

    def remaining_calls(self) -> int:
        return max(0, self.profile.max_llm_calls - self.calls_used)

    def remaining_time_sec(self) -> float:
        return max(0.0, float(self.profile.time_budget_sec) - self.elapsed_sec())

    def record_call(self, tokens_in: int, tokens_out: int) -> None:
        """Record one completed LLM API call and its token usage."""
        self.calls_used += 1
        self.tokens_in += max(0, int(tokens_in))
        self.tokens_out += max(0, int(tokens_out))

    def record_evse_probe(self) -> None:
        """Record one completed claim-level EVSE probe against the profile's top-K cap."""
        self.evse_probes_used += 1

    def has_time_remaining(self) -> bool:
        """Return True while elapsed wall-clock time is strictly under the profile budget."""
        return self.elapsed_sec() < float(self.profile.time_budget_sec)

    def exhausted(self) -> bool:
        """Return True when either call count or wall-clock time budget is fully exhausted."""
        return self.calls_used >= self.profile.max_llm_calls or not self.has_time_remaining()

    def is_degraded_mode(self) -> bool:
        """Return True once >= 80% of call budget OR >= 80% of time budget has been consumed."""
        call_ratio = (
            self.calls_used / float(self.profile.max_llm_calls)
            if self.profile.max_llm_calls > 0
            else 1.0
        )
        time_ratio = (
            self.elapsed_sec() / float(self.profile.time_budget_sec)
            if self.profile.time_budget_sec > 0
            else 1.0
        )
        return call_ratio >= self._degraded_ratio or time_ratio >= self._degraded_ratio

    def allow_voting(self) -> bool:
        """Allow optional MAKER micro-voting only when profile enables it and budget is healthy."""
        return self.profile.enable_voting and not self.is_degraded_mode() and not self.exhausted()

    def allow_evse(self) -> bool:
        """Allow closed-book EVSE probes while under top-K cap and not in degraded mode."""
        return (
            not self.is_degraded_mode()
            and not self.exhausted()
            and self.evse_probes_used < self.profile.evse_top_k
        )


__all__ = ["BudgetGovernor"]
