"""U6: LAN companion core (5.7) — address guard, pairing policy, strict protocol, upload checks, wipe.
Evals C24–C28. Transport (sockets/TLS/mDNS) lives in the app shell, never in the ML core (I-1)."""

import hashlib
import json
from pathlib import Path

import pytest

from uki.companion.netguard import is_lan_address
from uki.companion.pairing import PairingPolicy, PairingState, new_code
from uki.companion.session import CompanionSession, Limits, SessionState
from uki.core.errors import ErrorCode, UkiError


# --- C24 address guard -------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("ip", ["10.1.2.3", "172.16.0.9", "172.31.255.254", "192.168.1.20", "169.254.3.4",
                                "fe80::1", "fd12:3456::1", "::ffff:192.168.0.5"])  # fmt: skip
def test_lan_addresses_allowed(ip: str) -> None:
    assert is_lan_address(ip)


@pytest.mark.parametrize("ip", ["8.8.8.8", "172.32.0.1", "100.64.0.1", "127.0.0.1", "::1", "0.0.0.0", "::",
                                "224.0.0.251", "ff02::fb", "2001:4860::8888", "::ffff:8.8.8.8", "255.255.255.255",
                                "not-an-ip", "", "192.168.1.1/24", "192.168.1.1%eth0"])  # fmt: skip
def test_non_lan_addresses_refused(ip: str) -> None:
    assert not is_lan_address(ip)


# --- C25 pairing -----------------------------------------------------------------------------------------------------------
class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def test_code_is_random_and_well_formed() -> None:
    codes = {new_code() for _ in range(200)}
    assert len(codes) > 190 and all(len(c) == 8 and c.isdigit() for c in codes)


def test_pairing_success_is_single_use() -> None:
    clock = Clock()
    st = PairingState.issue("12345678", PairingPolicy(), clock)
    st, ok = st.attempt(True)
    assert ok and st.consumed
    with pytest.raises(UkiError):
        st.attempt(True)


def test_pairing_attempts_are_limited() -> None:
    clock = Clock()
    st = PairingState.issue("12345678", PairingPolicy(max_attempts=5), clock)
    for _ in range(5):
        st, ok = st.attempt(False)
        assert not ok
    with pytest.raises(UkiError) as e:
        st.attempt(True)  # even the right answer is refused after lock-out
    assert e.value.code is ErrorCode.E_COMPANION_UNREACHABLE


def test_pairing_code_expires() -> None:
    clock = Clock()
    st = PairingState.issue("12345678", PairingPolicy(ttl_s=120), clock)
    clock.t = 121
    with pytest.raises(UkiError):
        st.attempt(True)


def test_weak_code_refused() -> None:
    with pytest.raises(ValueError):
        PairingState.issue("1234", PairingPolicy(), Clock())


# --- C26–C28 session ----------------------------------------------------------------------------------------------------
BASE_ID = "Qwen/Qwen3-1.7B@70d244c"


def _example(i: int, text: str = "Привет, как дела?", clean: bool = True) -> dict:
    return {"id": f"ex_{i:016x}", "kind": "style", "lang": "ru",
            "messages": [{"role": "user", "content": "Ответь", "train": False},
                         {"role": "assistant", "content": text, "train": True}],
            "source_ref": ["r"], "quality": {"pii_clean": clean}}  # fmt: skip


def _payload(examples: list[dict]) -> tuple[bytes, str]:
    blob = "\n".join(json.dumps(e, ensure_ascii=False) for e in examples).encode()
    return blob, hashlib.sha256(blob).hexdigest()


def _session(tmp_path: Path, clock: Clock | None = None, limits: Limits | None = None) -> CompanionSession:
    return CompanionSession(tmp_path, base_id=BASE_ID, clock=clock or Clock(), limits=limits or Limits())


def _paired(tmp_path: Path, **kw) -> CompanionSession:
    s = _session(tmp_path, **kw)
    s.pair(peer_ip="192.168.1.10", pake_ok=True)
    return s


def test_happy_path_and_wipe(tmp_path: Path) -> None:
    s = _paired(tmp_path)
    s.offer({"base_id": BASE_ID, "steps": 100, "seq": 512})
    blob, sha = _payload([_example(i) for i in range(3)])
    s.upload(blob, sha)
    workdir = s.workdir
    assert workdir is not None and workdir.exists() and (workdir.stat().st_mode & 0o777) == 0o700
    s.start_training()
    out = s.return_adapter(b"adapter-bytes")
    assert out == b"adapter-bytes"
    s.wipe()
    assert s.state is SessionState.WIPED and not workdir.exists()


def test_order_is_strict(tmp_path: Path) -> None:
    s = _session(tmp_path)
    with pytest.raises(UkiError):
        s.offer({"base_id": BASE_ID, "steps": 1, "seq": 128})
    s = _paired(tmp_path / "b")
    blob, sha = _payload([_example(0)])
    with pytest.raises(UkiError):
        s.upload(blob, sha)  # upload before offer


def test_pair_refused_for_non_lan_peer(tmp_path: Path) -> None:
    s = _session(tmp_path)
    with pytest.raises(UkiError):
        s.pair(peer_ip="8.8.8.8", pake_ok=True)
    assert s.state is SessionState.ABORTED


def test_failed_pake_aborts(tmp_path: Path) -> None:
    s = _session(tmp_path)
    with pytest.raises(UkiError):
        s.pair(peer_ip="192.168.1.10", pake_ok=False)


@pytest.mark.parametrize("offer", [
    {"base_id": "other-model", "steps": 10, "seq": 512},
    {"base_id": BASE_ID, "steps": 0, "seq": 512},
    {"base_id": BASE_ID, "steps": 10, "seq": 99999},
    {"base_id": BASE_ID, "steps": 10, "seq": 512, "extra": "x"},
    {"base_id": BASE_ID, "steps": "10", "seq": 512},
])  # fmt: skip
def test_bad_offer_refused(tmp_path: Path, offer: dict) -> None:
    s = _paired(tmp_path)
    with pytest.raises(UkiError):
        s.offer(offer)
    assert s.state is SessionState.ABORTED


def _offered(tmp_path: Path, **kw) -> CompanionSession:
    s = _paired(tmp_path, **kw)
    s.offer({"base_id": BASE_ID, "steps": 10, "seq": 512})
    return s


def test_upload_size_limit(tmp_path: Path) -> None:
    s = _offered(tmp_path, limits=Limits(max_upload_bytes=100))
    blob, sha = _payload([_example(i) for i in range(5)])
    with pytest.raises(UkiError) as e:
        s.upload(blob, sha)
    assert e.value.code is ErrorCode.E_DATASET_INVALID
    assert s.workdir is None or not s.workdir.exists()


def test_upload_hash_mismatch(tmp_path: Path) -> None:
    s = _offered(tmp_path)
    blob, _ = _payload([_example(0)])
    with pytest.raises(UkiError):
        s.upload(blob, "0" * 64)


@pytest.mark.parametrize("bad", [
    b"not json",
    json.dumps({"id": "x"}).encode(),
    json.dumps(_example(0, clean=False)).encode(),
])  # fmt: skip
def test_upload_rejects_invalid_or_unscrubbed(tmp_path: Path, bad: bytes) -> None:
    s = _offered(tmp_path)
    with pytest.raises(UkiError):
        s.upload(bad, hashlib.sha256(bad).hexdigest())


@pytest.mark.parametrize("secret", ["Мой пароль: Qw3rty!2024", "карта 4111 1111 1111 1111", "звони +7 701 123 45 67"])
def test_upload_rescans_and_refuses_raw_pii(tmp_path: Path, secret: str) -> None:
    """Defence in depth: a payload claiming pii_clean but still holding PII is refused and wiped (C27)."""
    s = _offered(tmp_path)
    blob, sha = _payload([_example(0), _example(1, text=secret)])
    with pytest.raises(UkiError) as e:
        s.upload(blob, sha)
    assert e.value.code is ErrorCode.E_PII_GATE_FAILED
    assert secret not in str(e.value)
    assert not any(tmp_path.rglob("*.jsonl"))


def test_too_many_examples(tmp_path: Path) -> None:
    s = _offered(tmp_path, limits=Limits(max_examples=2))
    blob, sha = _payload([_example(i) for i in range(3)])
    with pytest.raises(UkiError):
        s.upload(blob, sha)


def test_timeout_aborts_and_wipes(tmp_path: Path) -> None:
    clock = Clock()
    s = _offered(tmp_path, clock=clock)
    blob, sha = _payload([_example(0)])
    s.upload(blob, sha)
    wd = s.workdir
    clock.t += Limits().state_timeout_s + 1
    with pytest.raises(UkiError) as e:
        s.start_training()
    assert e.value.code is ErrorCode.E_COMPANION_UNREACHABLE
    assert s.state is SessionState.WIPED and wd is not None and not wd.exists()


def test_any_failure_after_upload_wipes(tmp_path: Path) -> None:
    s = _offered(tmp_path)
    blob, sha = _payload([_example(0)])
    s.upload(blob, sha)
    wd = s.workdir
    with pytest.raises(UkiError):
        s.return_adapter(b"x")  # out of order: not training yet
    assert wd is not None and not wd.exists()


def test_adapter_size_limit(tmp_path: Path) -> None:
    s = _offered(tmp_path, limits=Limits(max_adapter_bytes=4))
    blob, sha = _payload([_example(0)])
    s.upload(blob, sha)
    s.start_training()
    with pytest.raises(UkiError):
        s.return_adapter(b"too big")


def test_rate_limit(tmp_path: Path) -> None:
    s = _paired(tmp_path, limits=Limits(max_requests_per_min=3))
    for _ in range(3):
        s.tick()
    with pytest.raises(UkiError):
        s.tick()


def test_wipe_is_idempotent(tmp_path: Path) -> None:
    s = _session(tmp_path)
    s.wipe()
    s.wipe()
    assert s.state is SessionState.WIPED
