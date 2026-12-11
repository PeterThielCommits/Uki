from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from uki.ingest.base import ImportContext
from uki.ingest.dispatch import import_bytes

CTX = ImportContext(owner_id="user1", source_uri="fuzz")


@given(st.binary(max_size=4096), st.sampled_from(["a.json", "a.txt", "a.md", "a.pdf", "a.docx", "a.ogg", "a.bin", "a.zip"]))
@settings(max_examples=300, suppress_health_check=[HealthCheck.too_slow], deadline=None)
def test_import_never_raises(blob: bytes, name: str) -> None:
    res = import_bytes(name, blob, CTX)
    assert isinstance(res.records, tuple)


@given(
    st.recursive(
        st.none() | st.booleans() | st.integers() | st.text(max_size=20),
        lambda c: st.lists(c, max_size=4) | st.dictionaries(st.text(max_size=8), c, max_size=4),
        max_leaves=30,
    )
)
@settings(max_examples=300, deadline=None)
def test_telegram_arbitrary_json_never_raises(obj: object) -> None:
    import json

    res = import_bytes("result.json", json.dumps({"messages": [obj, {"type": "message", "text": obj}]}).encode(), CTX)
    assert isinstance(res.issues, tuple)


_HEADERS = st.sampled_from(["31.12.2025, 21:15 - ", "[31.12.25, 21:15:07] ", "12/31/25, 9:15\u202fPM - ", "\u200e[1/2/26, 0:00:00] ", "2025-02-30, 25:61 - ", ""])
_BODIES = st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=40)


@given(st.lists(st.tuples(_HEADERS, st.sampled_from(["A: ", "Б: ", "", "+7 701 000 00 00: "]), _BODIES), min_size=1, max_size=30))
@settings(max_examples=300, deadline=None)
def test_whatsapp_like_text_never_raises(lines: list[tuple[str, str, str]]) -> None:
    from uki.core.schema import is_valid

    text = "\n".join(h + s + b for h, s, b in lines)
    res = import_bytes("chat.txt", text.encode("utf-8"), ImportContext(owner_id="A", source_uri="fuzz"))
    assert isinstance(res.issues, tuple)
    assert all(is_valid("record.v1", r.to_dict()) for r in res.records)


@given(st.binary(max_size=2048))
@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_zip_wrapped_bytes_never_raise(blob: bytes) -> None:
    import io
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("_chat.txt", blob)
    res = import_bytes("x.zip", buf.getvalue(), ImportContext(owner_id="A", source_uri="fuzz"))
    assert isinstance(res.records, tuple)
