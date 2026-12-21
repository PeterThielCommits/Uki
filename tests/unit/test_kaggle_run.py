import io
import tarfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from benchmarks import kaggle_run as run


def test_private_kernel_auth(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("KAGGLE_API_TOKEN", "fake-token\n")
    monkeypatch.setattr(run, "USER", "person")
    with patch.object(run.requests, "request") as api, patch.object(run.requests, "get") as download:
        api.return_value.status_code = 200
        api.return_value.json.side_effect = [
            {"versionNumber": 1, "url": "private"},
            {"status": "COMPLETE"},
            {"files": [{"fileName": "metrics", "url": "https://storage.example.org/signed"}]},
        ]
        download.return_value.__enter__.return_value.content = b"ok"
        monkeypatch.setattr(run, "pack", lambda root: b"code")
        run.push("test", ["true"], "test", True, tmp_path)
        assert run.status("test") == "complete"
        assert run.fetch("test", tmp_path) == ["metrics"]
        assert api.call_count == 3
        for call in api.call_args_list:
            assert call.kwargs["headers"] == {"Authorization": "Bearer fake-token"}
        body = api.call_args_list[0].kwargs["json"]
        assert body["slug"] == "person/test" and body["isPrivate"]
        assert "fake-token" not in str(body)
        download.assert_called_once_with("https://storage.example.org/signed", stream=True, timeout=300)


@pytest.mark.parametrize("token", ["", "fake-token"])
def test_unauthorized(monkeypatch: pytest.MonkeyPatch, token: str) -> None:
    monkeypatch.setenv("KAGGLE_API_TOKEN", token)
    with patch.object(run.requests, "request", return_value=MagicMock(status_code=401)) as api:
        with pytest.raises(SystemExit, match="401") as err:
            run.status("test")
        assert "fake-token" not in str(err.value)
        assert api.call_count == 1
        if not token:
            assert api.call_args.kwargs["headers"] == {}
            assert "missing" in str(err.value)


def test_archive_contains_committed_code_only() -> None:
    root = Path(__file__).resolve().parents[2]
    if not (root / ".git").exists():
        pytest.skip("requires a git checkout")
    with tarfile.open(fileobj=io.BytesIO(run.pack(root))) as archive:
        files = [f.name for f in archive if f.isfile()]
    assert "src/uki/lab/lora_lab.py" in files and "benchmarks/w3_lab_lora.py" in files
    assert all(
        name.startswith(("src/", "benchmarks/", "schemas/", "configs/")) or name == "pyproject.toml" for name in files
    )
    assert not any(".private." in name or ".cache/" in name for name in files)
