"""Zip safety shared by every archive format (DOCX, WhatsApp export zip): entry count, names, sizes, ratios."""

from __future__ import annotations

import io
import zipfile

from uki.core.errors import ErrorCode, UkiError
from uki.ingest.limits import Limits


def _unsafe_name(name: str) -> bool:
    n = name.replace("\\", "/")
    return n.startswith("/") or ".." in n.split("/") or (len(n) > 1 and n[0].isalpha() and n[1] == ":")


def safe_members(zf: zipfile.ZipFile, limits: Limits) -> list[zipfile.ZipInfo]:
    """Members of an archive whose names are safe; too many entries or any traversal name rejects the archive."""
    infos = zf.infolist()
    if len(infos) > limits.max_zip_entries:
        raise UkiError(ErrorCode.E_UNSAFE_ARCHIVE, {"entries": len(infos)})
    if any(_unsafe_name(i.filename) for i in infos):
        raise UkiError(ErrorCode.E_UNSAFE_ARCHIVE, {"entries": len(infos)})
    return infos


def check_member(info: zipfile.ZipInfo, limits: Limits) -> None:
    """One member about to be read: its declared size and compression ratio must stay within the budget."""
    if info.file_size > limits.max_zip_uncompressed:
        raise UkiError(ErrorCode.E_UNSAFE_ARCHIVE, {"declared": info.file_size})
    if info.file_size / max(1, info.compress_size) > limits.max_zip_ratio:
        raise UkiError(ErrorCode.E_UNSAFE_ARCHIVE, {"ratio": round(info.file_size / max(1, info.compress_size), 1)})


def check_zip(data: bytes, limits: Limits) -> None:
    """Whole-archive check for formats that read every member (DOCX): count, names, total size and overall ratio."""
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        infos = safe_members(z, limits)
        total = sum(i.file_size for i in infos)
        packed = max(1, sum(i.compress_size for i in infos))
        if total > limits.max_zip_uncompressed:
            raise UkiError(ErrorCode.E_UNSAFE_ARCHIVE, {"entries": len(infos)})
        if total / packed > limits.max_zip_ratio:
            raise UkiError(ErrorCode.E_UNSAFE_ARCHIVE, {"ratio": round(total / packed, 1)})
