"""Atomic checkpoint store (8.6, Appendix F.2).

save: write into ckpt.tmp-<step>/ -> fsync files -> manifest.json (sha256 per file) -> fsync dir -> rename to
ckpt-<step>/ -> fsync parent -> drop steps newer than the one written (a rollback / replay starts a new timeline;
the accepted step is kept) -> prune (keep N latest + last accepted + the one just written). load: newest dir whose manifest verifies AND whose hashes match the current (base, tokenizer, dataset, config);
corrupt ones are skipped; checkpoints of another configuration are stale (ignored => fresh start / warm start
from the accepted adapter); dirs exist but none verifies -> E_CHECKPOINT_CORRUPT. Re-saving an existing step never
deletes the committed copy first (old dir is moved aside, new one renamed in, then the old one removed); a crash
between the two renames is recovered on open/load (ckpt.old-N is moved back when ckpt-N is missing).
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
from uki.core.fsutil import atomic_write, read_capped

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")  # fullmatch: no trailing newline
_RESERVED = {"state.json", "manifest.json"}
_DIR = re.compile(r"ckpt-(\d{8})")  # fullmatch
_OLD = re.compile(r"ckpt\.old-(\d{8})")  # fullmatch
MAX_FILE_BYTES = 4 << 30
REQUIRED_HASHES = ("base", "tokenizer", "dataset_manifest", "config")


def _require_hashes(hashes: Mapping[str, str]) -> None:
    """Resume safety rests on these four: an absent or empty one on both sides would compare equal (None == None)
    and let any checkpoint, of any base / dataset / config, resume."""
    if not all(isinstance(hashes.get(k), str) and hashes[k] for k in REQUIRED_HASHES):
        raise ValueError("every required hash must be a non-empty string: " + ", ".join(REQUIRED_HASHES))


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
        if not isinstance(d, dict) or d.get("ckpt_version") != 1:
            raise ValueError("ckpt_version")
        if not isinstance(d["hashes"], dict) or not isinstance(d.get("extra", {}), dict):
            raise ValueError("hashes / extra must be objects")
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
        self._recover()

    def _dir(self, step: int) -> Path:
        return self.root / f"ckpt-{step:08d}"

    def steps(self) -> tuple[int, ...]:
        found = (_DIR.fullmatch(p.name) for p in self.root.iterdir() if p.is_dir() and not p.is_symlink())
        return tuple(sorted(int(m.group(1)) for m in found if m))

    def accepted(self) -> int | None:
        p = self.root / "accepted"
        try:
            return int(read_capped(p, 32)) if p.exists() else None
        except (UkiError, ValueError):
            return None

    def save(self, state: TrainState, files: Mapping[str, bytes]) -> Path:
        bad = [n for n in files if not _NAME.fullmatch(n) or n in _RESERVED]
        if bad or not 0 <= state.global_step < 10**8:
            raise ValueError("unsafe checkpoint file name or step")
        _require_hashes(state.hashes)
        payload = {**files, "state.json": state.to_json().encode()}
        self._forget_foreign_accepted(state)
        final = self._dir(state.global_step)
        committed = self._verified(state.global_step) if state.global_step in self.steps() else None
        if committed is not None and committed[0].to_json() == state.to_json() and committed[1] == dict(files):
            self._drop_newer(state.global_step)
            self._prune(state.global_step)
            return final  # identical content already committed (e.g. final save right after a timer save)
        tmp = self.root / f"ckpt.tmp-{state.global_step:08d}"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        for name, data in payload.items():
            _write_synced(tmp / name, data)
        manifest = {"files": {n: _sha(d) for n, d in payload.items()}}
        _write_synced(tmp / "manifest.json", json.dumps(manifest, sort_keys=True).encode())
        _fsync_dir(tmp)
        trash = self.root / f"ckpt.old-{state.global_step:08d}"
        if final.exists():
            shutil.rmtree(trash, ignore_errors=True)
            os.replace(final, trash)  # a corrupt copy of this step: keep it until the new one is in place
        os.replace(tmp, final)
        _fsync_dir(self.root)
        shutil.rmtree(trash, ignore_errors=True)
        self._drop_newer(state.global_step)
        self._prune(state.global_step)
        return final

    def mark_accepted(self, step: int) -> None:
        if step not in self.steps():
            raise ValueError("unknown checkpoint")
        atomic_write(self.root / "accepted", str(step).encode())  # O_EXCL temp: a planted symlink is never followed

    def _forget_foreign_accepted(self, state: TrainState) -> None:
        """The accepted marker names a step, not its contents: once a timeline of another configuration (new base,
        dataset, ...) starts writing, the old acceptance does not vouch for anything this timeline can produce."""
        acc = self.accepted()
        committed = self._verified(acc) if acc is not None and acc in self.steps() else None
        if acc is not None and (committed is None or dict(committed[0].hashes) != dict(state.hashes)):
            (self.root / "accepted").unlink(missing_ok=True)
            _fsync_dir(self.root)

    def _recover(self) -> None:
        """A crash between moving the committed ckpt-N aside and renaming the new one in leaves only ckpt.old-N."""
        for p in self.root.iterdir():
            m = _OLD.fullmatch(p.name)
            if m and p.is_dir() and not p.is_symlink() and not self._dir(int(m.group(1))).exists():
                os.replace(p, self._dir(int(m.group(1))))
                _fsync_dir(self.root)

    def _drop_newer(self, step: int) -> None:
        """Steps newer than the one just written belong to an abandoned timeline (rollback, replay after a kill)."""
        acc = self.accepted()
        for s in self.steps():
            if s > step and s != acc:
                shutil.rmtree(self._dir(s), ignore_errors=True)

    def _prune(self, written: int) -> None:
        self._recover()
        for tmp in [*self.root.glob("ckpt.tmp-*"), *self.root.glob("ckpt.old-*")]:
            shutil.rmtree(tmp, ignore_errors=True)
        keep = set(self.steps()[-self.keep :]) | {self.accepted(), written}
        for s in self.steps():
            if s not in keep:
                shutil.rmtree(self._dir(s), ignore_errors=True)

    def _verified(self, step: int) -> tuple[TrainState, dict[str, bytes]] | None:
        d = self._dir(step)
        try:
            doc = json.loads(read_capped(d / "manifest.json", 1 << 20))
            manifest = doc["files"] if isinstance(doc, dict) else None
            if not isinstance(manifest, dict):
                return None
            files = {n: read_capped(d / n, MAX_FILE_BYTES) for n in manifest if _NAME.fullmatch(n) or n in _RESERVED}
            if set(files) != set(manifest) or any(_sha(files[n]) != h for n, h in manifest.items()):
                return None
            state = TrainState.from_json(files.pop("state.json"))
        except (OSError, ValueError, KeyError, TypeError, RecursionError, UkiError):
            return None
        return state, files

    def _load(self, steps: tuple[int, ...], expected: Mapping[str, str]) -> tuple[TrainState, dict[str, bytes]] | None:
        _require_hashes(expected)
        verified = 0
        for step in reversed(steps):
            got = self._verified(step)
            if got is None:
                continue
            verified += 1
            if all(got[0].hashes.get(k) == expected.get(k) for k in REQUIRED_HASHES):
                return got
        if steps and verified == 0:
            raise UkiError(ErrorCode.E_CHECKPOINT_CORRUPT, {"tried": len(steps)})
        return None  # empty, or only stale checkpoints of another configuration

    def load_latest(self, expected_hashes: Mapping[str, str]) -> tuple[TrainState, dict[str, bytes]] | None:
        _require_hashes(expected_hashes)
        self._recover()
        return self._load(self.steps(), expected_hashes)

    def load_accepted(self, expected_hashes: Mapping[str, str]) -> tuple[TrainState, dict[str, bytes]] | None:
        """State at the last Guard-accepted step (resume point after a rollback)."""
        _require_hashes(expected_hashes)
        self._recover()
        acc = self.accepted()
        return None if acc is None or acc not in self.steps() else self._load((acc,), expected_hashes)
