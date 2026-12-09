"""Seams found by the cross-module review of review 3."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from uki.core.errors import UkiError
from uki.core.schema import SCHEMA_DIR, is_valid_at
from uki.pii.scrub import ScrubContext, scrub
from uki.runtime.checkpoint import CheckpointStore, TrainState

SALT = b"s" * 32


def _patterns() -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []

    def walk(node: object, name: str) -> None:
        if isinstance(node, dict):
            if isinstance(node.get("pattern"), str):
                out.append((name, node["pattern"]))
            for v in node.values():
                walk(v, name)
        elif isinstance(node, list):
            for v in node:
                walk(v, name)

    for f in sorted(SCHEMA_DIR.glob("*.json")):
        walk(json.loads(f.read_text(encoding="utf-8")), f.name)
    return out


def test_schema_patterns_are_portable_ecma262() -> None:
    """JSON Schema patterns are ECMA-262: `\\Z` is a literal Z in JS and `$` in Java/ICU (Swift/Kotlin ports)."""
    assert not [(n, p) for n, p in _patterns() if "\\Z" in p]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_schema_patterns_behave_the_same_in_javascript() -> None:
    cases = [(p, "rec_0123456789abcdef", "rec_0123456789abcdef\n") for n, p in _patterns() if "rec_" in p]
    cases += [(p, "ex_0123456789abcdef", "ex_0123456789abcdef\n") for n, p in _patterns() if "ex_" in p]
    assert cases
    js = "const c=JSON.parse(process.argv[1]);console.log(JSON.stringify(c.map(([p,ok,bad])=>" \
         "[new RegExp(p,'u').test(ok),new RegExp(p,'u').test(bad)])))"  # fmt: skip
    res = json.loads(subprocess.run(["node", "-e", js, json.dumps(cases)], capture_output=True, text=True,
                                    check=True, timeout=30).stdout)  # fmt: skip
    assert res == [[True, False]] * len(cases)
    for p, ok, bad in cases:
        assert is_valid_at("record.v1" if "rec_" in p else "training_example.v1", ("properties", "id"), ok)
        assert not is_valid_at("record.v1" if "rec_" in p else "training_example.v1", ("properties", "id"), bad)


@pytest.mark.parametrize(("known", "text", "spelled"), [
    (("Нуржан",), "Привет, Нұржан, как дела?", "Нұржан"),
    (("Акбота",), "Ақбота, привет", "Ақбота"),
    (("Гулнар",), "Гүлнар пришла", "Гүлнар"),
])  # fmt: skip
def test_contact_spelled_without_kazakh_letters_is_still_replaced(known: tuple[str, ...], text: str, spelled: str) -> None:
    ctx = ScrubContext("other", known_other_names=known, names_policy="surrogate", salt=SALT)
    out = scrub(text, ctx).text
    assert spelled not in out and known[0] not in out


def test_no_one_is_relabelled_with_a_contacts_name() -> None:
    ctx = ScrubContext("other", known_other_names=("Нуржан", "Дәурен"), names_policy="surrogate", salt=SALT)
    out = scrub("Дәурен написала", ctx).text
    assert "Нұржан" not in out and "Нуржан" not in out and "Дәурен" not in out


def test_record_id_with_trailing_newline_is_refused() -> None:
    from uki.core.types import Record

    good = {"id": "rec_0123456789abcdef", "source": {"type": "txt", "uri_hash": "u", "loc": {}},
            "author": {"role": "user"}, "ts": "2026-01-01T00:00:00Z", "lang": {"primary": "ru", "script": "cyrl"},
            "text": "x"}  # fmt: skip
    Record.from_dict(good)
    with pytest.raises((UkiError, ValueError)):
        Record.from_dict({**good, "id": good["id"] + "\n"})


def test_fresh_timeline_of_another_config_does_not_inherit_the_accepted_marker(tmp_path: Path) -> None:
    a = {"base": "b", "tokenizer": "t", "dataset_manifest": "night1", "config": "c"}
    b = {**a, "dataset_manifest": "night2"}
    st = CheckpointStore(tmp_path)
    for s in (1, 2, 3):
        st.save(TrainState(s, s, a), {"w.bin": b"A%d" % s})
    st.mark_accepted(3)
    for s in (1, 2, 3):
        st.save(TrainState(s, s, b), {"w.bin": b"B%d" % s})  # new dataset: fresh start, unvetted
    assert st.load_accepted(b) is None  # night 2's step 3 was never accepted
