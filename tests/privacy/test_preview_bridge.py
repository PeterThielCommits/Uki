"""The preview bridge returns counts only, even for private file names and malformed input."""

import base64
import json
from pathlib import Path

import pytest

from uki.core.schema import is_valid
from uki.sdk import Bridge, DeviceConfig


def _preview(tmp_path: Path, files: list[dict[str, str]]) -> dict:
    cfg = DeviceConfig(tmp_path / "device", None, b"preview-test-salt")
    req = {"v": 1, "id": "p1", "method": "preview", "params": {"files": files}}
    response = json.loads(Bridge(cfg).handle(json.dumps(req)))
    assert is_valid("sdk_response.v1", response)
    assert not cfg.root.exists()
    return response


def test_only_counts_returned_in_file_order(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    data = base64.b64encode(b"private note for alex@example.org").decode()
    files = [{"name": "personal-name.txt", "data_b64": data}, {"name": "bad.bin", "data_b64": ""}]
    with caplog.at_level("INFO"):
        response = _preview(tmp_path, files)
    assert response == {
        "v": 1,
        "id": "p1",
        "ok": True,
        "result": {
            "files": [
                {
                    "records": 1,
                    "records_dropped_secrets": 0,
                    "would_keep_original": True,
                    "detections": {"email": 1},
                    "issues": {},
                },
                {
                    "records": 0,
                    "records_dropped_secrets": 0,
                    "would_keep_original": False,
                    "detections": {},
                    "issues": {"E_UNSUPPORTED": 1},
                },
            ]
        },
    }
    for value in (data, "personal-name", "alex@example.org", "private note"):
        assert value not in caplog.text


@pytest.mark.parametrize(
    "files",
    [
        [],
        [{"name": "a.txt"}],
        [{"name": "a.txt", "data_b64": "!!!"}],
        [{"name": "x.txt", "data_b64": "", "extra": "private"}],
        [{"name": "x.txt", "data_b64": ""}] * 65,
    ],
)
def test_preview_rejects_invalid_batch(tmp_path: Path, files: list[dict[str, str]]) -> None:
    assert _preview(tmp_path, files) == {"v": 1, "id": "p1", "ok": False, "error": "E_SCHEMA_INVALID"}
