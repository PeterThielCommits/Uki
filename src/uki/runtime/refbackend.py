"""Reference CPU training backend (numpy, float64): LoRA on a frozen linear layer with AdamW.

Deterministic by construction — batches are a pure function of (seed, global_step) — so it is the bit-exact
oracle for chaos-resume tests and the executable spec that device backends are compared against. Not a language
model. The only mutable object in the runtime (ADR-0009), isolated here.
"""

from __future__ import annotations

import io
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from uki.core.errors import ErrorCode, UkiError

_KEYS = ("A", "B", "mA", "vA", "mB", "vB", "step")


@dataclass(frozen=True)
class RefConfig:
    dim: int = 16
    rank: int = 4
    batch: int = 8
    lr: float = 1e-2
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    weight_decay: float = 0.0
    seed: int = 42


class RefBackend:
    def __init__(self, cfg: RefConfig) -> None:
        self.cfg = cfg
        g = np.random.default_rng([cfg.seed, 0])
        self._w = g.standard_normal((cfg.dim, cfg.dim)) / np.sqrt(cfg.dim)
        self._target = g.standard_normal((cfg.dim, cfg.rank)) @ g.standard_normal((cfg.rank, cfg.dim)) * 0.1
        self._s: dict[str, np.ndarray] = {
            "A": g.standard_normal((cfg.rank, cfg.dim)) * 0.01, "B": np.zeros((cfg.dim, cfg.rank)),
            "mA": np.zeros((cfg.rank, cfg.dim)), "vA": np.zeros((cfg.rank, cfg.dim)),
            "mB": np.zeros((cfg.dim, cfg.rank)), "vB": np.zeros((cfg.dim, cfg.rank)), "step": np.array(0),
        }  # fmt: skip

    @property
    def global_step(self) -> int:
        return int(self._s["step"])

    @property
    def tokens_seen(self) -> int:
        return self.global_step * self.cfg.batch

    def _adam(self, p: str, grad: np.ndarray, t: int) -> None:
        b1, b2 = self.cfg.betas
        m = self._s["m" + p] = b1 * self._s["m" + p] + (1 - b1) * grad
        v = self._s["v" + p] = b2 * self._s["v" + p] + (1 - b2) * grad * grad
        mh, vh = m / (1 - b1**t), v / (1 - b2**t)
        self._s[p] = self._s[p] * (1 - self.cfg.lr * self.cfg.weight_decay) - self.cfg.lr * mh / (np.sqrt(vh) + self.cfg.eps)

    def step(self) -> float:
        t = self.global_step + 1
        x = np.random.default_rng([self.cfg.seed, 1, t]).standard_normal((self.cfg.dim, self.cfg.batch))
        y = (self._w + self._target) @ x
        a, b = self._s["A"], self._s["B"]
        ax = a @ x
        err = self._w @ x + b @ ax - y
        loss = float(np.mean(err * err))
        g_out = 2 * err / err.size
        grad_b, grad_a = g_out @ ax.T, b.T @ g_out @ x.T
        self._adam("A", grad_a, t)
        self._adam("B", grad_b, t)
        self._s["step"] = np.array(t)
        return loss

    def snapshot(self) -> Mapping[str, bytes]:
        buf = io.BytesIO()
        np.savez(buf, **self._s)  # type: ignore[arg-type]  # numpy stub types allow_pickle in **kwds
        return {"state.npz": buf.getvalue()}

    def restore(self, files: Mapping[str, bytes]) -> None:
        try:
            with np.load(io.BytesIO(files["state.npz"]), allow_pickle=False) as z:
                loaded = {k: z[k].copy() for k in _KEYS}
        except (KeyError, ValueError, OSError, EOFError):
            raise UkiError(ErrorCode.E_CHECKPOINT_CORRUPT) from None
        self._s = loaded
