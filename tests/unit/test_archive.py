import io
import zipfile

import pytest

from uki.core.errors import ErrorCode, UkiError
from uki.ingest.archive import check_member, check_zip, safe_members
from uki.ingest.limits import Limits


def _zf(members: dict[str, bytes]) -> zipfile.ZipFile:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for k, v in members.items():
            z.writestr(k, v)
    return zipfile.ZipFile(io.BytesIO(buf.getvalue()))


@pytest.mark.parametrize("name", ["../x", "a/../../x", "/etc/x", "C:/x", "c:\\x", "a\\..\\x"])
def test_unsafe_names(name: str) -> None:
    with pytest.raises(UkiError) as err:
        safe_members(_zf({name: b"x"}), Limits())
    assert err.value.code is ErrorCode.E_UNSAFE_ARCHIVE


def test_safe_names_pass() -> None:
    assert [i.filename for i in safe_members(_zf({"a/b.txt": b"x", "c..d.txt": b"y"}), Limits())] == [
        "a/b.txt",
        "c..d.txt",
    ]


def test_member_ratio_and_size() -> None:
    z = _zf({"a.txt": b"0" * 100_000})
    with pytest.raises(UkiError):
        check_member(z.infolist()[0], Limits())  # ratio ~ 1000:1
    with pytest.raises(UkiError):
        check_member(z.infolist()[0], Limits(max_zip_uncompressed=10, max_zip_ratio=1e9))
    check_member(_zf({"b.txt": bytes(range(256))}).infolist()[0], Limits())


def test_check_zip_total_budget() -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        z.writestr("a", bytes(range(256)) * 10)
    with pytest.raises(UkiError):
        check_zip(buf.getvalue(), Limits(max_zip_uncompressed=100))
    check_zip(buf.getvalue(), Limits())


def test_check_zip_overall_ratio() -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("a", b"0" * 200_000)
    with pytest.raises(UkiError) as err:
        check_zip(buf.getvalue(), Limits())
    assert err.value.code is ErrorCode.E_UNSAFE_ARCHIVE
