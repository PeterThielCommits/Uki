import ast
import base64
import io
import json
import tarfile
from pathlib import Path

import pytest

from benchmarks.uki_t4 import prepare
from benchmarks.uki_t4_train import select


def test_private_notebook_sources(tmp_path, monkeypatch):
    if not Path(".git").exists():
        pytest.skip("requires git")
    monkeypatch.setenv("KAGGLE_API_TOKEN", "never-include-this-test-value")
    prepare(tmp_path, "owner", "uki-test", "HEAD")
    metadata = json.loads((tmp_path / "kernel-metadata.json").read_text())
    assert metadata["is_private"] and metadata["enable_gpu"] and metadata["machine_shape"] == "NvidiaTeslaT4"
    code = json.loads((tmp_path / "uki.ipynb").read_text())["cells"][0]["source"][0]
    assert "never-include-this-test-value" not in code
    payload = ast.literal_eval(ast.parse(code).body[0].value)
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(payload))) as archive:
        files = [f.name for f in archive if f.isfile()]
    assert "benchmarks/uki_t4_train.py" in files and "src/uki/lab/reread.py" in files
    assert all(f.startswith(("src/uki/", "schemas/")) or f == "benchmarks/uki_t4_train.py" for f in files)


def test_selection_ignores_test_and_rejects_leaks():
    rows = {"base": {}, "a": {"dev_nll": 1, "test_nll": 2, "leaks": 0}, "b": {"dev_nll": 2, "test_nll": 1, "leaks": 0}}
    assert select(rows) == "a"
    rows["a"]["leaks"] = 1
    assert select(rows) == "b"
    rows["b"]["dev_nll"] = float("nan")
    with pytest.raises(ValueError):
        select(rows)
