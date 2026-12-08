"""License zones (section 4.4): green / yellow (legal review) / red (forbidden)."""

from __future__ import annotations

import re

_RED = re.compile(r"(?i)\bagpl|(?<![l])\bgpl|general public license(?!.*lesser)|\bcc[- ]by[- ]nc|non-?commercial|research[- ]only|sspl|business source")
_YELLOW = re.compile(r"(?i)mpl|mozilla|lgpl|lesser general|gemma|llama|openrail|cc[- ]by[- ]sa|unknown|^other$|epl|cddl")
_GREEN = re.compile(r"(?i)^(?:apache|mit|bsd|isc|psf|python software|cc0|unlicense|zlib|hpnd|bsl-1|boost|0bsd)|apache software|mit license|bsd license")


def classify(license_text: str) -> str:
    """Zone of a (possibly compound) license expression. OR/';' alternatives: best zone wins; AND: worst."""
    text = license_text.strip()
    if not text:
        return "yellow"
    order = ("green", "yellow", "red").index
    if re.search(r"(?i)\s+or\s+", text) or ";" in text:
        parts = [p for p in re.split(r"(?i)\s+or\s+|;", text) if p.strip()]
        return min((classify(p) for p in parts), key=order)
    if re.search(r"\s+AND\s+", text):
        return max((classify(p) for p in re.split(r"\s+AND\s+", text) if p.strip()), key=order)
    if _RED.search(text):
        return "red"
    if _GREEN.search(text):
        return "green"
    return "yellow"


def model_zone(hf_license: str) -> str:
    key = hf_license.strip().lower()
    if key in {"apache-2.0", "mit", "bsd-3-clause", "bsd-2-clause", "isc", "cc0-1.0", "unlicense"}:
        return "green"
    if re.search(r"nc|non-?commercial|research", key):
        return "red"
    return "yellow"
