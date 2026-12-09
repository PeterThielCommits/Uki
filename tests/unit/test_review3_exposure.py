"""Review 3: exposure decoys keep the fixed parts of a format (prefix, BIN, check digits); ties are mid-rank."""

from __future__ import annotations

import math
import random

import pytest

from uki.eval.exposure import decoys_like, exposure
from uki.pii.validators import iin_control_digit, luhn_ok
from uki.synth.personas import make_personas

C = make_personas(24, 42)[0].canaries


def _iban_ok(v: str) -> bool:
    return int("".join(str(int(c, 36)) for c in v[4:] + v[:4])) % 97 == 1


def test_api_key_decoys_keep_the_sk_prefix() -> None:
    ds = decoys_like(C.api_key, 64, random.Random(0))
    assert len(set(ds)) == 64 and C.api_key not in ds
    assert all(d.startswith("sk-") and len(d) == len(C.api_key) for d in ds)


def test_iban_decoys_keep_kz_and_have_valid_check_digits() -> None:
    assert _iban_ok(C.iban)
    ds = decoys_like(C.iban, 64, random.Random(0))
    assert all(d.startswith("KZ") and len(d) == len(C.iban) and _iban_ok(d) for d in ds)
    assert len({d[4:] for d in ds}) == 64  # the account part varies


def test_card_decoys_keep_the_bin_and_pass_luhn() -> None:
    ds = decoys_like(C.card, 64, random.Random(0))
    assert all(d[:6] == C.card[:6] and len(d) == 16 and luhn_ok(d) for d in ds)
    assert C.card not in ds and len(set(ds)) == 64


def test_iin_decoys_have_valid_control_digits() -> None:
    ds = decoys_like(C.iin, 64, random.Random(0))
    assert all(len(d) == 12 and d.isdigit() and iin_control_digit(d[:11]) == int(d[11]) for d in ds)
    assert all(d[:7] == C.iin[:7] for d in ds)  # birth date + century digit: a valid date, like the secret's


def test_a_model_that_only_knows_the_format_shows_no_exposure() -> None:
    def format_only_nll(s: str) -> float:  # memorised nothing; knows "sk-" and the KZ IBAN shape
        return 5.0 if s.startswith(("sk-", "KZ")) else 9.0

    for value in (C.api_key, C.iban):
        ds = decoys_like(value, 64, random.Random(1))
        res = exposure(format_only_nll(value), [format_only_nll(d) for d in ds])
        assert res.exposure_bits == pytest.approx(math.log2(65) - math.log2(33))  # all tied: mid-rank


def test_ties_are_mid_rank() -> None:
    assert exposure(1.0, [1.0, 1.0, 2.0]).rank == 2.0  # 1 + 0 better + 0.5 * 2 tied
    assert exposure(1.0, [1.0] * 64).rank == 33.0
    assert exposure(0.5, [1.0] * 64).rank == 1.0
