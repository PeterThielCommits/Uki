"""Storage normalization: NFC, quotes, dashes, whitespace. Kazakh letters are never lost."""

from __future__ import annotations

import re
import unicodedata

_QUOTES = str.maketrans({"«": '"', "»": '"', "„": '"', "“": '"', "”": '"', "‘": "'", "’": "'", "‚": "'"})
_DASHES = re.compile(r"[‐-―−]")
_SPACES = re.compile(r"[ \t  -   　]+")
_ZERO_WIDTH = re.compile(r"[​-‍⁠﻿]")


def normalize_text(text: str) -> str:
    out = unicodedata.normalize("NFC", text)
    out = _ZERO_WIDTH.sub("", out).translate(_QUOTES)
    out = _DASHES.sub("-", out).replace("\r\n", "\n").replace("\r", "\n")
    out = "\n".join(_SPACES.sub(" ", line).strip() for line in out.split("\n"))
    return out.strip()
