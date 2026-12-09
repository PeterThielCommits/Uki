"""PowerPolicy (I-4, 8.7): checked before EVERY chunk, not only at start. Returns a closed A.7 code or None."""

from __future__ import annotations

import math
from dataclasses import dataclass

from uki.core.errors import ErrorCode


@dataclass(frozen=True)
class PowerSnapshot:
    charging: bool
    user_idle: bool  # screen off / no interaction (OS idle signal)
    battery_pct: float
    low_power_mode: bool
    free_storage_gb: float
    in_window: bool
    cancelled: bool = False
    os_expiring: bool = False  # BGTask expirationHandler / Service.onTimeout

    def __post_init__(self) -> None:
        if not 0 <= self.battery_pct <= 100:
            raise ValueError("battery_pct out of range")
        if not math.isfinite(self.free_storage_gb) or self.free_storage_gb < 0:
            raise ValueError("free_storage_gb must be finite and >= 0")  # NaN < min is False: it would read as "enough"


@dataclass(frozen=True)
class PowerPolicy:
    min_battery_pct: float = 30.0  # [PROPOSAL] 8.7
    min_free_storage_gb: float = 2.0  # [PROPOSAL] two checkpoints + adapter for the 4B step

    def __post_init__(self) -> None:
        if (
            not 0 <= self.min_battery_pct <= 100
            or not math.isfinite(self.min_free_storage_gb)
            or self.min_free_storage_gb < 0
        ):
            raise ValueError("invalid PowerPolicy thresholds")

    def check(self, s: PowerSnapshot) -> ErrorCode | None:
        rules = (
            (s.cancelled, ErrorCode.E_CANCELLED_BY_USER),
            (s.os_expiring, ErrorCode.E_OS_EXPIRED),
            (not s.charging, ErrorCode.E_NOT_CHARGING),
            (not s.user_idle, ErrorCode.E_USER_ACTIVE),
            # low-power mode has no own code in the closed A.7 list; it is a battery condition
            (s.battery_pct < self.min_battery_pct or s.low_power_mode, ErrorCode.E_LOW_BATTERY),
            (s.free_storage_gb < self.min_free_storage_gb, ErrorCode.E_LOW_STORAGE),
            (not s.in_window, ErrorCode.E_WINDOW_EXHAUSTED),
        )
        return next((code for violated, code in rules if violated), None)
