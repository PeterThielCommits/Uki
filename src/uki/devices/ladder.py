"""Model ladder of one family and the computed memory formula (same as Stage 1 M1 budget run).

Formula [HYPOTHESIS until S-0 measures peak RSS on phones]: q4 weights (4.5 bit/param) + LoRA state
(16 B/param: fp32 master, grad, AdamW m,v) + checkpointed activations + fp32 logits + fixed overhead.
"""

from __future__ import annotations

from dataclasses import dataclass

GB = 1e9
OVERHEAD_GB = 0.35  # runtime, allocator, tokenizer [HYPOTHESIS]
Q4_BITS = 4.5


@dataclass(frozen=True)
class ModelStep:
    name: str
    params: float
    layers: int
    hidden: int
    intermediate: int
    vocab: int
    heads: int
    kv_heads: int
    head_dim: int
    rank: int

    def __post_init__(self) -> None:
        ints = (self.layers, self.hidden, self.intermediate, self.vocab, self.heads, self.kv_heads, self.head_dim)
        if self.params <= 0 or self.rank <= 0 or min(ints) <= 0:
            raise ValueError("ModelStep fields must be positive")

    @property
    def lora_params(self) -> int:
        h, q, kv, i = self.hidden, self.heads * self.head_dim, self.kv_heads * self.head_dim, self.intermediate
        per_layer = self.rank * ((h + q) + 2 * (h + kv) + (q + h) + 2 * (h + i) + (i + h))
        return self.layers * per_layer


def _weights_gb(s: ModelStep, bits: float = Q4_BITS) -> float:
    if not bits > 0:
        raise ValueError("weight_bits must be positive")
    return s.params * bits / 8 / GB


def train_memory_gb(s: ModelStep, seq: int, weight_bits: float = Q4_BITS) -> float:
    state = s.lora_params * 16 / GB
    act = (s.layers * seq * s.hidden * 2 + seq * (4 * s.hidden + 3 * s.intermediate) * 4) / GB
    logits = seq * s.vocab * 4 / GB
    return _weights_gb(s, weight_bits) + state + act + logits + OVERHEAD_GB


def infer_memory_gb(s: ModelStep, ctx: int = 4096) -> float:
    kv_cache = 2 * s.layers * ctx * s.kv_heads * s.head_dim * 2 / GB
    return _weights_gb(s) + OVERHEAD_GB + kv_cache


# Largest first. Configs verified from HF config.json (SOURCES S-01 revisions); params from Stage 1 M1.
QWEN3_LADDER: tuple[ModelStep, ...] = (
    ModelStep("qwen3-4b", 4.02e9, 36, 2560, 9728, 151936, 32, 8, 128, rank=16),
    ModelStep("qwen3-1.7b", 1_720_574_976, 28, 2048, 6144, 151936, 16, 8, 128, rank=16),
    ModelStep("qwen3-0.6b", 596_049_920, 28, 1024, 3072, 151936, 16, 8, 128, rank=8),
)
