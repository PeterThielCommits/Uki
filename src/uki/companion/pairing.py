"""Pairing policy (5.7). The one-time code is shown on the laptop and typed on the phone; the cryptographic check is
a vetted PAKE (CPace/SPAKE2) in the app shell — ADR-0012: we do not hand-roll crypto. This core enforces the
policy around it: 8-digit CSPRNG code, single use, TTL, attempt cap with lock-out.
"""

from __future__ import annotations

import secrets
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
        if self.max_attempts < 1 or self.ttl_s <= 0:
            raise ValueError("invalid pairing policy")


@dataclass(frozen=True)
class PairingState:
    policy: PairingPolicy
    issued_s: float
    clock: Callable[[], float]
    attempts: int = 0
    consumed: bool = False

    @staticmethod
    def issue(code: str, policy: PairingPolicy, clock: Callable[[], float]) -> PairingState:
        if len(code) != CODE_DIGITS or not code.isdigit():
            raise ValueError("pairing code must be 8 digits")
        return PairingState(policy, clock(), clock)

    def attempt(self, pake_ok: bool) -> tuple[PairingState, bool]:
        expired = self.clock() - self.issued_s > self.policy.ttl_s
        if self.consumed or expired or self.attempts >= self.policy.max_attempts:
            raise UkiError(ErrorCode.E_COMPANION_UNREACHABLE, {"attempts": self.attempts})
        nxt = replace(self, attempts=self.attempts + 1, consumed=pake_ok)
        return nxt, pake_ok
