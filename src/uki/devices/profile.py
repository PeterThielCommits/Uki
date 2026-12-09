"""DeviceProfile (section 5.2): validated, immutable. Numbers in `measured` exist only for measured devices (I-7)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    ValidationError,
    field_serializer,
    field_validator,
    model_validator,
)

from uki.core.errors import ErrorCode, UkiError
from uki.core.frozen import FrozenMap
from uki.core.fsutil import read_capped

_STRICT = ConfigDict(frozen=True, extra="forbid")
# numbers: no bool/str coercion, no NaN/Infinity (tuples stay lax so YAML lists load)
Num = Annotated[float, Field(strict=True, allow_inf_nan=False)]
MAX_PROFILE_BYTES = 1 << 20  # a device profile is a few hundred bytes of YAML


class OsInfo(BaseModel):
    model_config = _STRICT
    name: Literal["ios", "android", "macos", "linux", "windows"]
    version: str = Field(min_length=1, max_length=32)


class Memory(BaseModel):
    model_config = _STRICT
    ram_gb: Num = Field(gt=0, le=1024)
    process_budget_gb: Num | None = Field(default=None, gt=0, le=1024)  # None = not measured


class Storage(BaseModel):
    model_config = _STRICT
    free_gb: Num | None = Field(default=None, ge=0, le=100_000)


class Thermal(BaseModel):
    model_config = _STRICT
    api: Literal["ios_thermal_state", "android_thermal_status", "none"]
    headroom_api: StrictBool = False


class Power(BaseModel):
    model_config = _STRICT
    charge_detect: StrictBool
    idle_detect: StrictBool


class Measured(BaseModel):
    model_config = _STRICT
    train_tps: Mapping[str, Annotated[Num, Field(ge=0, le=1_000_000)] | None] = Field(default_factory=dict)  # ladder step -> training tokens/s
    sustained_ratio_6h: Num | None = Field(default=None, gt=0, le=1)
    background_gpu: StrictBool | None = None  # S-0 E2/E4: training on GPU while app is in background (None = unknown)

    @field_validator("train_tps", mode="after")
    @classmethod
    def _freeze(cls, v: Mapping[str, float | None]) -> Mapping[str, float | None]:
        return FrozenMap(v)

    @field_serializer("train_tps")
    def _dump(self, v: Mapping[str, float | None]) -> dict[str, float | None]:
        return dict(v)


class DeviceProfile(BaseModel):
    model_config = _STRICT
    device_id: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]{0,63}$")
    source: Literal["measured", "simulated"]
    os: OsInfo
    memory: Memory
    storage: Storage
    thermal: Thermal
    power: Power
    backends: tuple[str, ...]
    measured: Measured

    @model_validator(mode="after")
    def _simulated_has_no_numbers(self) -> DeviceProfile:
        has_numbers = any(v is not None for v in self.measured.train_tps.values())
        has_numbers = has_numbers or self.measured.sustained_ratio_6h is not None
        has_numbers = has_numbers or self.measured.background_gpu is not None
        if self.source == "simulated" and (has_numbers or self.memory.process_budget_gb is not None):
            raise ValueError("simulated profile must not carry measured values")
        if any(v is not None and v < 0 for v in self.measured.train_tps.values()):
            raise ValueError("train_tps must be non-negative")
        return self


def parse_profile(raw: Any) -> DeviceProfile:
    try:
        return DeviceProfile.model_validate(raw)
    except ValidationError as e:
        raise UkiError(ErrorCode.E_SCHEMA_INVALID, {"errors": e.error_count()}) from None


def load_profile(path: Path) -> DeviceProfile:
    """Unreadable, oversized, non-UTF-8 or malformed YAML is E_SCHEMA_INVALID; parser messages (which quote the file)
    never travel with the error."""
    try:
        raw = yaml.safe_load(read_capped(path, MAX_PROFILE_BYTES).decode("utf-8"))
    except (UkiError, yaml.YAMLError, UnicodeDecodeError, RecursionError):
        raise UkiError(ErrorCode.E_SCHEMA_INVALID, {"errors": 1}) from None
    if not isinstance(raw, dict):
        raise UkiError(ErrorCode.E_SCHEMA_INVALID, {"errors": 1})
    return parse_profile(raw)
