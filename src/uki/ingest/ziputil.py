"""Zip safety shared by the OOXML parsers (DOCX, PPTX): entry count, total size, ratio and path traversal."""

from __future__ import annotations

import io
import zipfile

from uki.core.errors import ErrorCode, UkiError
from uki.ingest.limits import Limits


def check_zip(data: bytes, limits: Limits) -> None:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        infos = z.infolist()
        total = sum(i.file_size for i in infos)
        packed = max(1, sum(i.compress_size for i in infos))
        names = (i.filename.replace("\\", "/") for i in infos)
        unsafe = any(n.startswith("/") or ".." in n.split("/") for n in names)
        if len(infos) > limits.max_zip_entries or total > limits.max_zip_uncompressed:
            raise UkiError(ErrorCode.E_UNSAFE_ARCHIVE, {"entries": len(infos)})
        if total / packed > limits.max_zip_ratio or unsafe:
            raise UkiError(ErrorCode.E_UNSAFE_ARCHIVE, {"ratio": round(total / packed, 1)})
