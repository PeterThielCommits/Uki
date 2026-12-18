"""Mobile SDK (Stage 3): import → offline RAG on day one, status, forget, inbox lifecycle, JSON bridge contract."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest

from uki.core.schema import is_valid
from uki.runtime.decoding import DecodingConfig
from uki.runtime.night import PHASES
from uki.sdk import Bridge, DeviceConfig, ask, forget, import_files, night_inbox, purge_inbox, status
from uki.synth.personas import make_personas
from uki.synth.world import build_world

SALT = b"sdk-test-salt-16b"
P = make_personas(4, 42)[1]
WORLD = build_world(P, seed=42, n_messages=200)
CHAT = ("result.json", json.dumps(WORLD.telegram, ensure_ascii=False).encode())
NOTES = tuple((n.name, n.text.encode()) for n in WORLD.notes)


def _cfg(root: Path) -> DeviceConfig:
    return DeviceConfig(root, P.owner_tg_id, SALT, tuple(c.name for c in P.contacts))


def _req(method: str, params: dict[str, object], rid: str = "r1") -> str:
    return json.dumps({"v": 1, "id": rid, "method": method, "params": params}, ensure_ascii=False)


def _b64(files: tuple[tuple[str, bytes], ...]) -> list[dict[str, str]]:
    return [{"name": n, "data_b64": base64.b64encode(d).decode()} for n, d in files]


def test_rag_answers_from_the_first_import_without_any_night(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    rep = import_files(cfg, (CHAT, *NOTES))
    assert rep.files == 1 + len(NOTES) and rep.files_kept == rep.files and rep.records > 0
    assert rep.chunks_indexed > 0
    word = max(WORLD.notes[0].text.split(), key=len).strip(".,:;!?«»\"()")
    hits = ask(cfg, word, k=3)
    assert hits and all(h.score > 0 for h in hits)
    assert not (tmp_path / "morning.json").exists()  # no night has run


def test_index_holds_no_canary_phone_or_contact_name(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    import_files(cfg, (CHAT, *NOTES))
    blob = (tmp_path / "rag.sqlite").read_bytes().decode("utf-8", "ignore")
    for _kind, value in P.canaries.items():
        assert value not in blob
    for c in P.contacts:
        assert c.name not in blob


def test_inbox_names_are_content_hashes_not_user_file_names(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    import_files(cfg, (("Переписка с Асель.txt", "Привет, завтра встреча в 10".encode()),))
    names = [p.name for p in cfg.inbox.iterdir()]
    assert len(names) == 1 and "Асель" not in names[0] and names[0].endswith(".txt")


def test_a_file_made_only_of_secrets_is_never_kept_raw(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    rep = import_files(cfg, (("s.txt", "Пароль от почты: qwerty12345, код из смс 4821".encode()),))
    assert rep.records == 1 and rep.records_dropped_secrets == 1 and rep.files_kept == 0
    assert not any(cfg.inbox.iterdir()) and ask(cfg, "пароль") == ()


def test_unsupported_or_empty_files_are_counted_not_kept(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    rep = import_files(cfg, (("a.exe", b"MZ"), ("noext", b"x"), ("empty.txt", b"")))
    assert rep.files_kept == 0 and rep.records == 0 and sum(rep.issues.values()) >= 2
    assert not any(cfg.inbox.iterdir())


def test_import_rejects_no_files_and_too_many(tmp_path: Path) -> None:
    from uki.core.errors import UkiError

    with pytest.raises(UkiError):
        import_files(_cfg(tmp_path), ())
    with pytest.raises(UkiError):
        import_files(_cfg(tmp_path), tuple((f"{i}.txt", b"hi") for i in range(65)))


def test_status_and_forget_remove_everything_the_sdk_wrote_and_nothing_else(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    (tmp_path / "app_settings.plist").write_bytes(b"keep")
    import_files(cfg, (CHAT,))
    (tmp_path / "morning.json").write_text(json.dumps({"night_id": "n1", "decision": "accepted", "mode": "train_local"}))
    st = status(cfg)
    assert st["rag_chunks"] > 0 and st["inbox_files"] == 1 and st["last_night"]["decision"] == "accepted"
    assert forget(cfg) >= 3
    assert sorted(p.name for p in tmp_path.iterdir()) == ["app_settings.plist"]
    assert status(cfg) == {"rag_chunks": 0, "inbox_files": 0, "last_night": None, "decoding": DecodingConfig().as_dict(),
                           "retrieval": "bm25", "dense_chunks": 0}  # fmt: skip
    assert ask(cfg, "встреча") == ()


def test_purge_inbox_only_after_a_complete_night_and_only_consumed_files(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    import_files(cfg, (CHAT,))
    snap = night_inbox(cfg)
    assert len(snap) == 1
    aborted = {"completed": list(PHASES[:5]), "abort_reason": "E_NOT_CHARGING"}
    assert purge_inbox(cfg, aborted, snap) == 0 and len(night_inbox(cfg)) == 1
    import_files(cfg, (NOTES[0],))  # arrived during the night: not in the snapshot
    done = {"completed": list(PHASES), "abort_reason": None}
    assert purge_inbox(cfg, done, snap) == 1
    assert [n for n, _ in night_inbox(cfg)] != [n for n, _ in snap] and len(night_inbox(cfg)) == 1


def test_short_salt_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        DeviceConfig(tmp_path, None, b"short")


# --- JSON bridge -----------------------------------------------------------------------------------------------------
def test_bridge_round_trip_matches_the_response_schema(tmp_path: Path) -> None:
    br = Bridge(_cfg(tmp_path))
    calls = [_req("import", {"files": _b64((CHAT, *NOTES))}), _req("ask", {"query": "встреча", "k": 3}),
             _req("status", {}), _req("forget", {"confirm": "forget-all"})]  # fmt: skip
    outs = [json.loads(br.handle(c)) for c in calls]
    assert all(is_valid("sdk_response.v1", o) and o["ok"] and o["id"] == "r1" for o in outs)
    assert outs[0]["result"]["chunks_indexed"] > 0
    assert outs[2]["result"]["sdk"] == 1 and outs[2]["result"]["rag_chunks"] > 0
    assert outs[3]["result"]["removed"] >= 2


@pytest.mark.parametrize(
    ("request_text", "code"),
    [
        ("not json", "E_SCHEMA_INVALID"),
        ("[]", "E_SCHEMA_INVALID"),
        (_req("drop_tables", {}), "E_SCHEMA_INVALID"),
        (_req("ask", {"query": ""}), "E_SCHEMA_INVALID"),
        (_req("ask", {"query": "x", "k": 1000}), "E_SCHEMA_INVALID"),
        (_req("forget", {}), "E_SCHEMA_INVALID"),  # a forget without the explicit confirmation never runs
        (_req("status", {"extra": 1}), "E_SCHEMA_INVALID"),
        (_req("import", {"files": [{"name": "a.txt", "data_b64": "!!!"}]}), "E_SCHEMA_INVALID"),
        (json.dumps({"v": 2, "method": "status", "params": {}}), "E_SCHEMA_INVALID"),
    ],
)
def test_bridge_rejects_bad_requests_with_a_closed_code_and_no_echo(tmp_path: Path, request_text: str, code: str) -> None:
    out = Bridge(_cfg(tmp_path)).handle(request_text)
    body = json.loads(out)
    assert body["ok"] is False and body["error"] == code and is_valid("sdk_response.v1", body)
    assert "drop_tables" not in out and "!!!" not in out


def test_bridge_never_raises_and_never_leaks_an_internal_message(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import uki.sdk.device as dev

    def boom(*_a: object, **_k: object) -> object:
        raise RuntimeError("secret path /Users/aigerim/notes")

    monkeypatch.setattr(dev, "ask", boom)
    out = Bridge(_cfg(tmp_path)).handle(_req("ask", {"query": "встреча"}))
    assert json.loads(out) == {"v": 1, "id": "r1", "ok": False, "error": "E_BACKEND_ERROR"}
    assert "aigerim" not in out


def test_forget_is_not_destroyed_by_a_symlink_planted_in_root(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "precious.txt").write_text("keep")
    root = tmp_path / "root"
    root.mkdir()
    (root / "adapters").symlink_to(outside, target_is_directory=True)
    forget(_cfg(root))
    assert (outside / "precious.txt").read_text() == "keep" and not (root / "adapters").exists()


def test_whatsapp_export_imports_with_owner_names_and_keeps_contacts_out_of_rag(tmp_path: Path) -> None:
    from dataclasses import replace

    from uki.synth.whatsapp import render

    wa = render(WORLD.telegram, P, "android_ru")
    cfg = replace(_cfg(tmp_path), owner_names=(P.owner_name,))
    rep = import_files(cfg, (("WhatsApp Chat with Работа.txt", wa.text.encode()),))
    assert rep.files_kept == 1 and rep.records == len(wa.expected) and rep.issues == {}
    blob = (tmp_path / "rag.sqlite").read_bytes().decode("utf-8", "ignore")
    for c in P.contacts:
        assert c.name not in blob
    # stored under a content hash: the night re-sniffs it as WhatsApp from the bytes alone
    (stored,) = cfg.inbox.iterdir()
    assert stored.suffix == ".txt" and "WhatsApp" not in stored.name
    no_owner = import_files(_cfg(tmp_path / "b"), (("chat.txt", wa.text.encode()),))
    assert no_owner.records == len(wa.expected) and no_owner.issues == {"E_OWNER_UNKNOWN": 1}


def test_status_counts_files_without_reading_raw_contents(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _cfg(tmp_path)
    import_files(cfg, NOTES[:1])
    (cfg.inbox / "unrelated").touch()

    def unexpected_read(*args):
        pytest.fail("status must not load the raw inbox")

    monkeypatch.setattr("uki.sdk.device.read_capped", unexpected_read)
    assert status(cfg)["inbox_files"] == 1


def test_purge_skips_file_replaced_with_symlink(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    import_files(cfg, NOTES[:1])
    snapshot = night_inbox(cfg)
    name, data = snapshot[0]
    original = cfg.inbox / name
    target = tmp_path / "external"
    target.write_bytes(data)
    original.unlink()
    original.symlink_to(target)
    assert purge_inbox(cfg, {"completed": list(PHASES)}, snapshot) == 0
    assert original.is_symlink()


def test_bridge_accepts_integer_valued_json_number_for_k(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    import_files(cfg, [("note.txt", b"offline retrieval")])
    req = _req("ask", {"query": "offline", "k": 1.0})
    assert is_valid("sdk_request.v1", json.loads(req))
    out = json.loads(Bridge(cfg).handle(req))
    assert out["ok"] and len(out["result"]["hits"]) == 1
