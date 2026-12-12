"""Single entry point. Never raises on untrusted input: failures become ImportIssue."""

from __future__ import annotations

from pathlib import PurePath

from uki.core.errors import ErrorCode, UkiError
from uki.core.logging_scrub import get_logger
from uki.ingest.base import ImportContext, ImportIssue, ImportResult
from uki.ingest.limits import Limits
from uki.ingest.telegram import parse_telegram
from uki.ingest.text import decode, parse_text
from uki.ingest.whatsapp import looks_like_whatsapp, parse_whatsapp_text, parse_whatsapp_zip

_AUDIO = {".ogg", ".oga", ".opus", ".mp3", ".m4a", ".wav"}
log = get_logger("uki.ingest")
_UNSUPPORTED = ImportResult(issues=(ImportIssue(ErrorCode.E_UNSUPPORTED),))


def _route(ext: str, data: bytes, ctx: ImportContext, limits: Limits) -> ImportResult:
    if ext == ".json":
        return parse_telegram(data, ctx, limits)
    if ext == ".txt":
        # a WhatsApp export is a .txt too, and the device stores imports under a content hash: sniff, never trust names
        text = decode(data)
        if looks_like_whatsapp(text):
            return parse_whatsapp_text(text, ctx, limits)[0]
        return parse_text(data, ctx, "txt", limits)
    if ext in {".md", ".markdown"}:
        return parse_text(data, ctx, "md", limits)
    if ext == ".zip":
        return parse_whatsapp_zip(data, ctx, limits)
    # PDF / DOCX parsers need the optional `docs` extra (pypdf, python-docx): imported here, so chats and notes
    # still import without it, and such a file is unsupported rather than a crash of the whole ingest package.
    if ext == ".pdf":
        try:
            from uki.ingest.pdf import parse_pdf
        except ImportError:
            return _UNSUPPORTED
        return parse_pdf(data, ctx, limits)
    if ext == ".docx":
        try:
            from uki.ingest.docx import parse_docx
        except ImportError:
            return _UNSUPPORTED
        return parse_docx(data, ctx, limits)
    if ext == ".pptx":  # standard library only: no optional extra needed
        from uki.ingest.pptx import parse_pptx

        return parse_pptx(data, ctx, limits)
    return _UNSUPPORTED  # audio: ASR is W2+ (ADR-0003)


def import_bytes(name: str, data: bytes, ctx: ImportContext, limits: Limits | None = None) -> ImportResult:
    lim = limits or Limits()
    ext = PurePath(name).suffix.lower()
    if len(data) > lim.max_file_bytes or (ext == ".json" and len(data) > lim.max_json_bytes):
        return ImportResult(issues=(ImportIssue(ErrorCode.E_FILE_TOO_LARGE),))
    try:
        res = _route(ext, data, ctx, lim)
    except UkiError as err:
        res = ImportResult(issues=(ImportIssue(err.code),))
    except Exception:  # noqa: BLE001 - untrusted-file boundary: one bad file must not kill the batch
        res = ImportResult(issues=(ImportIssue(ErrorCode.E_PARSE_FAILED),))
    log.info("import ext=%s records=%d issues=%d", ext, len(res.records), len(res.issues))
    return res
