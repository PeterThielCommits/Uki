from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from uki.ingest.base import ImportContext
from uki.ingest.dispatch import import_bytes

CTX = ImportContext(owner_id="user1", source_uri="fuzz")


@given(st.binary(max_size=4096), st.sampled_from(["a.json", "a.txt", "a.md", "a.pdf", "a.docx", "a.ogg", "a.bin"]))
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
