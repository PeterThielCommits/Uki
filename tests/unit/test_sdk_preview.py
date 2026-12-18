"""A preview uses the real parser and PII policy without committing an import."""

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from uki.core.errors import ErrorCode, UkiError
from uki.ingest.limits import Limits
from uki.sdk import DeviceConfig, ask, import_files, preview_files

SECRET = "Пароль от почты: qwerty12345, код из смс 4821"
CHAT = json.dumps(
    {
        "id": 3,
        "messages": [
            {"type": "message", "id": 1, "from_id": "user1", "text": SECRET},
            {"type": "message", "id": 2, "from_id": "user2", "text": "Кітапхана ертең ашық."},
        ],
    }
).encode()
FILES = [
    ("contact.txt", b"contact me at alex@example.org"),
    ("private.txt", SECRET.encode()),
    ("chat.json", CHAT),
    ("empty.md", b""),
    ("no_extension", b"x"),
    ("unknown.xyz", b"x"),
    ("broken.json", b"{"),
]


@pytest.fixture
def cfg(tmp_path: Path) -> DeviceConfig:
    return DeviceConfig(tmp_path / "device", "user1", b"preview-test-salt")


def test_preview_matches_import_including_mixed_chat(cfg: DeviceConfig) -> None:
    previews = preview_files(cfg, FILES)
    assert not cfg.root.exists()
    assert [p.would_keep_original for p in previews] == [True, False, True, False, False, False, False]
    assert previews[0].detections == {"email": 1}
    assert previews[1].detections["password"] == 1
    assert previews[2].records == 2 and previews[2].records_dropped_secrets == 1
    assert previews[2].detections == previews[1].detections
    assert previews[3].issues == {}
    assert previews[4].issues == previews[5].issues == {"E_UNSUPPORTED": 1}
    assert previews[6].issues == {"E_PARSE_FAILED": 1}
    issues: Counter[str] = Counter()
    for item in previews:
        issues.update(item.issues)
    report = import_files(cfg, FILES)
    assert report.files_kept == sum(p.would_keep_original for p in previews)
    assert report.records == sum(p.records for p in previews)
    assert report.records_dropped_secrets == sum(p.records_dropped_secrets for p in previews)
    assert report.issues == issues


def test_preview_respects_limits_and_owner(cfg: DeviceConfig) -> None:
    small = replace(cfg, limits=Limits(max_file_bytes=2))
    assert preview_files(small, FILES[:1])[0].issues == {"E_FILE_TOO_LARGE": 1}
    assert preview_files(replace(cfg, owner_id=None), FILES[2:3])[0].issues == {"E_OWNER_UNKNOWN": 1}
    assert not cfg.root.exists()


@pytest.mark.parametrize("size", [0, 65])
def test_invalid_batch_has_no_side_effects(cfg: DeviceConfig, size: int) -> None:
    with pytest.raises(UkiError) as err:
        preview_files(cfg, FILES[:1] * size)
    assert err.value.code is ErrorCode.E_SCHEMA_INVALID
    assert not cfg.root.exists()


def test_preview_preserves_existing_device(cfg: DeviceConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    import_files(cfg, [("note.txt", b"existing library")])

    def snapshot() -> dict[Path, tuple[int, bytes]]:
        return {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in cfg.root.rglob("*") if p.is_file()}

    before = snapshot()
    with monkeypatch.context() as patch:
        patch.setattr("uki.sdk.device.RagIndex", lambda *_: pytest.fail("opened index"))
        patch.setattr("uki.sdk.device._sync_dense", lambda *_: pytest.fail("called embedder"))
        assert preview_files(cfg, FILES) == preview_files(cfg, FILES)
    assert snapshot() == before
    assert ask(cfg, "library") and not ask(cfg, "contact")
