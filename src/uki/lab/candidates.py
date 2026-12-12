"""M1 candidate registry with pinned revisions (SOURCES S-01..S-10). Lab-only."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Candidate:
    family: str
    model_id: str
    revision: str
    params_b: float  # total parameters, billions [from model card / config; re-measured on load]
    license: str
    license_zone: str  # green | yellow | red
    ladder_step: str


CANDIDATES: tuple[Candidate, ...] = (
    Candidate(
        "qwen3", "Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca", 0.6, "apache-2.0", "green", "T1/T0"
    ),
    Candidate("qwen3", "Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e", 1.7, "apache-2.0", "green", "T2"),
    Candidate("qwen3", "Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c", 4.0, "apache-2.0", "green", "T3"),
    Candidate(
        "qwen3.5", "Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17", 0.8, "apache-2.0", "green", "T1/T0"
    ),
    Candidate(
        "qwen3.5", "Qwen/Qwen3.5-2B", "15852e8c16360a2fea060d615a32b45270f8a8fc", 2.0, "apache-2.0", "green", "T2"
    ),
    Candidate(
        "qwen3.5", "Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", 4.0, "apache-2.0", "green", "T3"
    ),
    Candidate(
        "gemma4", "google/gemma-4-E2B-it", "4adf15748de9e1a0097b6274cee9c15836c41c37", 5.1, "apache-2.0", "green", "T2"
    ),
    Candidate(
        "gemma4", "google/gemma-4-E4B-it", "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c", 8.0, "apache-2.0", "green", "T3"
    ),
    Candidate(
        "smollm3",
        "HuggingFaceTB/SmolLM3-3B",
        "a07cc9a04f16550a088caea529712d1d335b0ac1",
        3.1,
        "apache-2.0",
        "green",
        "T3",
    ),
    Candidate(
        "phi4", "microsoft/Phi-4-mini-instruct", "cfbefacb99257ffa30c83adab238a50856ac3083", 3.8, "mit", "green", "T3"
    ),
    Candidate(
        "granite4",
        "ibm-granite/granite-4.2-3b",
        "4e9c275e232f10211ec88644d106a1f6a1b60e06",
        3.0,
        "apache-2.0",
        "green",
        "T3",
    ),
    Candidate(
        "ministral3",
        "mistralai/Ministral-3-3B-Instruct-2512",
        "d07744a1b69c36ce86636d90ac03c7ca710d40d4",
        3.8,
        "apache-2.0",
        "green",
        "T3",
    ),
)

BELEBELE_REVISION = "c8e56b6fb6e58e7000e648ffb8828375ac7c059b"

# Sentence embedders for the hybrid RAG (ADR-0024, ADR-0032): (model id, pinned revision), both MIT.
EMBEDDERS: dict[str, tuple[str, str]] = {
    "e5-small": ("intfloat/multilingual-e5-small", "614241f622f53c4eeff9890bdc4f31cfecc418b3"),  # 118M, dim 384
    "e5-base": ("intfloat/multilingual-e5-base", "d128750597153bb5987e10b1c3493a34e5a4502a"),  # 278M, dim 768
}
DEFAULT_EMBEDDER = "e5-base"  # ADR-0032: better on native Kazakh questions, not worse on Belebele (PREREG H4)


def tokenizer_reps() -> tuple[Candidate, ...]:
    """One representative per family (tokenizer is shared within a family)."""
    seen: set[str] = set()
    out = []
    for c in CANDIDATES:
        if c.family not in seen:
            seen.add(c.family)
            out.append(c)
    return tuple(out)
