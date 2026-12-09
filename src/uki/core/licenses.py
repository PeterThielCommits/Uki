"""License zones (section 4.4): green / yellow (legal review) / red (forbidden)."""

from __future__ import annotations

import re

_RED = re.compile(r"(?i)\bagpl|(?<![l])\bgpl|(?<!lesser\s)(?<!library\s)general public license|\bcc[- ]by[- ]nc|non-?commercial|research[- ]only|sspl|business source")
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
    if re.search(r"(?i)\s+and\s+", text):
        return max((classify(p) for p in re.split(r"(?i)\s+and\s+", text) if p.strip()), key=order)
    if _RED.search(text):
        return "red"
    if _GREEN.search(text):
        return "green"
    return "yellow"


_MODEL_GREEN = frozenset({
    "apache-2.0", "mit", "bsd-2-clause", "bsd-3-clause", "bsd-3-clause-clear", "0bsd", "isc", "cc0-1.0", "unlicense", "ncsa", "zlib",
})  # fmt: skip
# Hugging Face license keys are hyphenated tokens: match whole tokens, never substrings ("ncsa" is not "nc").
_MODEL_RED_TOKENS = frozenset({"nc", "nd", "noncommercial", "research", "gpl", "agpl"})


def model_zone(hf_license: str) -> str:
    """Zone of a Hugging Face `license:` key. Copyleft (GPL/AGPL), non-commercial, no-derivatives and research-only are
    red: a fine-tuned adapter is a derivative of the weights, so ND forbids exactly what Uki does."""
    key = hf_license.strip().lower()
    if key in _MODEL_GREEN:
        return "green"
    tokens = set(re.split(r"[-_.\s/]+", key))
    if tokens & _MODEL_RED_TOKENS or re.search(r"non-?commercial|research", key):
        return "red"
    return "yellow"
