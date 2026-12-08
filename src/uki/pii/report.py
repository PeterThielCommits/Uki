"""PIIReport: counts only, never values (Appendix A.8)."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from types import MappingProxyType

from uki.pii.scrub import ScrubResult

DETECTOR_VERSION = "pii-rules-v1"


@dataclass(frozen=True)
class PIIReport:
    by_type: MappingProxyType[str, int] = field(default_factory=lambda: MappingProxyType({}))
    dropped_examples: int = 0
    examples: int = 0
    detector_versions: tuple[str, ...] = (DETECTOR_VERSION,)

    @staticmethod
    def from_results(results: Iterable[ScrubResult]) -> PIIReport:
        total: Counter[str] = Counter()
        dropped = n = 0
        for r in results:
            total.update(r.counts)
            dropped += int(r.dropped)
            n += 1
        return PIIReport(MappingProxyType(dict(total)), dropped, n)

    def to_json(self) -> str:
        return json.dumps(
            {"by_type": dict(self.by_type), "dropped_examples": self.dropped_examples, "examples": self.examples,
             "detector_versions": list(self.detector_versions)}, sort_keys=True)  # fmt: skip
