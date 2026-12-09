"""Atomic checkpoint store (8.6, Appendix F.2).

save: write into ckpt.tmp-<step>/ -> fsync files -> manifest.json (sha256 per file) -> fsync dir -> rename to
ckpt-<step>/ -> fsync parent -> prune (keep N latest + last accepted). load: newest dir whose manifest verifies;
corrupt ones are skipped; none verifies -> E_CHECKPOINT_CORRUPT; hashes differ -> E_ADAPTER_INCOMPATIBLE.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

from uki.core.errors import ErrorCode, UkiError

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_RESERVED = {"state.json", "manifest.json"}
_DIR = re.compile(r"^ckpt-(\d{8})$")
REQUIRED_HASHES = ("base", "tokenizer", "dataset_manifest", "config")


@dataclass(frozen=True)
class TrainState:
    global_step: int
    tokens_seen: int
    hashes: Mapping[str, str]
    extra: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))  # cursor, thermal stats (A.6)

    def to_json(self) -> str:
        return json.dumps({"ckpt_version": 1, "global_step": self.global_step, "tokens_seen": self.tokens_seen,
                           "hashes": dict(self.hashes), "extra": dict(self.extra)}, sort_keys=True)  # fmt: skip

    @staticmethod
    def from_json(raw: bytes) -> TrainState:
        d = json.loads(raw)
        if d.get("ckpt_version") != 1:
            raise ValueError("ckpt_version")
        return TrainState(int(d["global_step"]), int(d["tokens_seen"]), MappingProxyType(dict(d["hashes"])),
                          MappingProxyType(dict(d.get("extra", {}))))  # fmt: skip


def _sha(b: bytes) -> str:
    return "sha256:" + hashlib.sha256(b).hexdigest()


def _write_synced(path: Path, data: bytes) -> None:
    with open(path, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class CheckpointStore:
    def __init__(self, root: Path, keep: int = 2) -> None:
        if keep < 1:
            raise ValueError("keep >= 1")
        self.root, self.keep = root, keep
        root.mkdir(parents=True, exist_ok=True)

    def _dir(self, step: int) -> Path:
        return self.root / f"ckpt-{step:08d}"

    def steps(self) -> tuple[int, ...]:
        found = (_DIR.match(p.name) for p in self.root.iterdir() if p.is_dir())
        return tuple(sorted(int(m.group(1)) for m in found if m))

    def accepted(self) -> int | None:
        p = self.root / "accepted"
        return int(p.read_text()) if p.exists() else None

    def save(self, state: TrainState, files: Mapping[str, bytes]) -> Path:
        bad = [n for n in files if not _NAME.match(n) or n in _RESERVED]
        if bad or not 0 <= state.global_step < 10**8:
            raise ValueError("unsafe checkpoint file name or step")
        payload = {**files, "state.json": state.to_json().encode()}
        tmp = self.root / f"ckpt.tmp-{state.global_step:08d}"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        for name, data in payload.items():
            _write_synced(tmp / name, data)
        manifest = {"files": {n: _sha(d) for n, d in payload.items()}}
        _write_synced(tmp / "manifest.json", json.dumps(manifest, sort_keys=True).encode())
        _fsync_dir(tmp)
        final = self._dir(state.global_step)
        shutil.rmtree(final, ignore_errors=True)
        os.replace(tmp, final)
        _fsync_dir(self.root)
        self._prune()
        return final

    def mark_accepted(self, step: int) -> None:
        if step not in self.steps():
            raise ValueError("unknown checkpoint")
        tmp = self.root / "accepted.tmp"
        _write_synced(tmp, str(step).encode())
        os.replace(tmp, self.root / "accepted")
        _fsync_dir(self.root)

    def _prune(self) -> None:
        for tmp in self.root.glob("ckpt.tmp-*"):
            shutil.rmtree(tmp, ignore_errors=True)
        keep = set(self.steps()[-self.keep:]) | {self.accepted()}
        for s in self.steps():
            if s not in keep:
                shutil.rmtree(self._dir(s), ignore_errors=True)

    def _verified(self, step: int) -> tuple[TrainState, dict[str, bytes]] | None:
        d = self._dir(step)
        try:
            manifest = json.loads((d / "manifest.json").read_bytes())["files"]
            files = {n: (d / n).read_bytes() for n in manifest if _NAME.match(n)}
            if set(files) != set(manifest) or any(_sha(files[n]) != h for n, h in manifest.items()):
                return None
            state = TrainState.from_json(files.pop("state.json"))
        except (OSError, ValueError, KeyError, TypeError):
            return None
        return state, files

    def load_latest(self, expected_hashes: Mapping[str, str]) -> tuple[TrainState, dict[str, bytes]] | None:
        steps = self.steps()
        if not steps:
            return None
        for step in reversed(steps):
            got = self._verified(step)
            if got is None:
                continue
            if any(got[0].hashes.get(k) != expected_hashes.get(k) for k in REQUIRED_HASHES):
                raise UkiError(ErrorCode.E_ADAPTER_INCOMPATIBLE)
            return got
        raise UkiError(ErrorCode.E_CHECKPOINT_CORRUPT, {"tried": len(steps)})
