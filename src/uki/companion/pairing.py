"""Pairing policy (5.7). The one-time code is shown on the laptop and typed on the phone; the cryptographic check is
a vetted PAKE (CPace/SPAKE2) in the app shell — ADR-0012: we do not hand-roll crypto. This core enforces the
policy around it: 8-digit CSPRNG code, single use, TTL, attempt cap counted BEFORE the PAKE runs, and a
process-wide ledger so that opening new sessions does not reset the guess budget. Clocks must be monotonic.
"""

from __future__ import annotations

import math
import secrets
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, replace

from uki.core.errors import ErrorCode, UkiError

CODE_DIGITS = 8


def new_code() -> str:
    return f"{secrets.randbelow(10**CODE_DIGITS):0{CODE_DIGITS}d}"


@dataclass(frozen=True)
class PairingPolicy:
    max_attempts: int = 5
    ttl_s: float = 120.0

    def __post_init__(self) -> None:
        if self.max_attempts < 1 or not (math.isfinite(self.ttl_s) and self.ttl_s > 0):  # NaN TTL never expires
            raise ValueError("invalid pairing policy")


class AttemptLedger:
    """Process-wide cap on pairing attempts across sessions (default 20 per hour)."""

    def __init__(self, clock: Callable[[], float], max_per_window: int = 20, window_s: float = 3600.0) -> None:
        if max_per_window < 1 or not (math.isfinite(window_s) and window_s > 0):
            raise ValueError("invalid ledger")
        self.clock, self.max, self.window = clock, max_per_window, window_s
        self._t: deque[float] = deque()

    def spend(self) -> None:
        now = self.clock()
        while self._t and now - self._t[0] >= self.window:
            self._t.popleft()
        if len(self._t) >= self.max:
            raise UkiError(ErrorCode.E_COMPANION_UNREACHABLE, {"attempts": len(self._t)})
        self._t.append(now)


@dataclass(frozen=True)
class PairingState:
    policy: PairingPolicy
    issued_s: float
    clock: Callable[[], float]
    attempts: int = 0
    consumed: bool = False
    in_flight: bool = False

    @staticmethod
    def issue(code: str, policy: PairingPolicy, clock: Callable[[], float]) -> PairingState:
        if len(code) != CODE_DIGITS or not code.isdigit():
            raise ValueError("pairing code must be 8 digits")
        return PairingState(policy, clock(), clock)

    def begin_attempt(self) -> PairingState:
        expired = self.clock() - self.issued_s > self.policy.ttl_s
        if self.consumed or expired or self.in_flight or self.attempts >= self.policy.max_attempts:
            raise UkiError(ErrorCode.E_COMPANION_UNREACHABLE, {"attempts": self.attempts})
        return replace(self, attempts=self.attempts + 1, in_flight=True)

    def finish(self, pake_ok: bool) -> PairingState:
        if not self.in_flight:
            raise UkiError(ErrorCode.E_COMPANION_UNREACHABLE)
        return replace(self, in_flight=False, consumed=pake_ok)

    def attempt(self, pake_ok: bool) -> tuple[PairingState, bool]:
        return self.begin_attempt().finish(pake_ok), pake_ok
