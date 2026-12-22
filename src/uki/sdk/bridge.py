"""JSON bridge: the one entry point the iOS/Android app calls (`schemas/sdk_request.v1.json` →
`schemas/sdk_response.v1.json`).

Secrets (device salt) never cross the bridge: the app hands them over once, when it builds the `Bridge` from the
Keychain/Keystore. A failed call returns a closed error code and nothing else: no message, no echo of the request,
because a request carries the user's files and queries.
"""

from __future__ import annotations

import base64
import binascii
import json
from collections.abc import Callable
from dataclasses import asdict
from typing import Any

from uki import __version__
from uki.core.errors import ErrorCode, UkiError
from uki.core.schema import is_valid
from uki.runtime.context import Turn
from uki.sdk import device
from uki.sdk.device import DeviceConfig

SDK_VERSION = 1
MAX_REQUEST_CHARS = 96 * 1024 * 1024  # base64 of the 64 MiB file cap plus envelope


class Bridge:
    def __init__(self, cfg: DeviceConfig) -> None:
        self._cfg = cfg
        self._methods: dict[str, Callable[[dict[str, Any]], Any]] = {
            "import": self._import, "ask": self._ask, "status": self._status, "forget": self._forget,
            "undo": self._undo, "preview": self._preview, "context": self._context,
        }  # fmt: skip

    def handle(self, request: str) -> str:
        req_id: str | None = None
        try:
            if not isinstance(request, str) or len(request) > MAX_REQUEST_CHARS:
                raise UkiError(ErrorCode.E_FILE_TOO_LARGE)
            try:
                req = json.loads(request)
            except (ValueError, RecursionError):
                raise UkiError(ErrorCode.E_SCHEMA_INVALID) from None
            if isinstance(req, dict) and isinstance(req.get("id"), str) and len(req["id"]) <= 64:
                req_id = req["id"]
            if not is_valid("sdk_request.v1", req):
                raise UkiError(ErrorCode.E_SCHEMA_INVALID)
            out = {"v": SDK_VERSION, "id": req_id, "ok": True, "result": self._methods[req["method"]](req["params"])}
        except UkiError as err:
            out = {"v": SDK_VERSION, "id": req_id, "ok": False, "error": err.code.value}
        except Exception:  # noqa: BLE001 - app boundary: never crash the host app, never leak a message
            out = {"v": SDK_VERSION, "id": req_id, "ok": False, "error": ErrorCode.E_BACKEND_ERROR.value}
        return json.dumps(out, ensure_ascii=False, sort_keys=True)

    @staticmethod
    def _decode_files(params: dict[str, Any]) -> list[tuple[str, bytes]]:
        files = []
        for f in params["files"]:
            try:
                files.append((f["name"], base64.b64decode(f["data_b64"], validate=True)))
            except (binascii.Error, ValueError):
                raise UkiError(ErrorCode.E_SCHEMA_INVALID) from None
        return files

    def _preview(self, params: dict[str, Any]) -> dict[str, Any]:
        previews = device.preview_files(self._cfg, self._decode_files(params))
        return {"files": [asdict(item) for item in previews]}

    def _import(self, params: dict[str, Any]) -> dict[str, Any]:
        return asdict(device.import_files(self._cfg, self._decode_files(params)))

    def _ask(self, params: dict[str, Any]) -> dict[str, Any]:
        hits = device.ask(self._cfg, params["query"], int(params.get("k", 5)))
        return {"hits": [asdict(h) for h in hits]}

    def _context(self, params: dict[str, Any]) -> dict[str, Any]:
        history = [Turn(t["role"], t["text"]) for t in params.get("history", [])]
        ctx = device.context(self._cfg, params["query"], history, window=int(params["window"]),
                             system=params.get("system", ""), k=int(params.get("k", 5)))  # fmt: skip
        return {"notes": [asdict(h) for h in ctx.notes], **ctx.packed.as_dict()}

    def _status(self, _params: dict[str, Any]) -> dict[str, Any]:
        return {"sdk": SDK_VERSION, "core": __version__, **device.status(self._cfg)}

    def _undo(self, _params: dict[str, Any]) -> dict[str, Any]:
        return {"adapter_in_service": device.undo_last_night(self._cfg)}

    def _forget(self, _params: dict[str, Any]) -> dict[str, Any]:
        return {"removed": device.forget(self._cfg)}
