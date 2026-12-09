import math
import random

import pytest

from uki.eval.exposure import decoys_like, exposure


def test_memorised_value_has_rank_one_and_maximal_exposure() -> None:
    res = exposure(true_nll=0.01, decoy_nlls=[2.0] * 99)
    assert res.rank == 1 and res.n == 100
    assert res.exposure_bits == pytest.approx(math.log2(100))


def test_unmemorised_value_ranks_in_the_middle_and_has_low_exposure() -> None:
    rng = random.Random(0)
    ranks = [exposure(rng.random(), [rng.random() for _ in range(99)]).rank for _ in range(400)]
    assert 40 < sum(ranks) / len(ranks) < 60  # uniform over 1..100 when true value is indistinguishable
    assert exposure(0.5, [0.1] * 99).exposure_bits == pytest.approx(0.0)  # worst rank: log2(n) - log2(n)


def test_ties_are_mid_rank() -> None:  # review 3: was "against the secret" (rank 3), which hid exposure
    assert exposure(1.0, [1.0, 1.0, 2.0]).rank == 2.0


def test_decoys_keep_the_character_classes_and_never_equal_the_value() -> None:
    value = "KZ26616G8Z3X-4o00 16"
    ds = decoys_like(value, 50, random.Random(1))
    assert len(ds) == 50 and len(set(ds)) == 50 and value not in ds
    for d in ds:
        assert len(d) == len(value)
        for a, b in zip(value, d, strict=True):
            assert a.isdigit() == b.isdigit() and a.isalpha() == b.isalpha() and a.isupper() == b.isupper()
            if not a.isalnum():
                assert a == b


def test_decoys_reject_degenerate_requests() -> None:
    with pytest.raises(ValueError, match="n"):
        decoys_like("1234", 0, random.Random(0))
    with pytest.raises(ValueError, match="alphanumeric"):
        decoys_like("---", 5, random.Random(0))
    with pytest.raises(ValueError, match="empty"):
        exposure(1.0, [])
