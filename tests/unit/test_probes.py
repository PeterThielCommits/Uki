import random

import pytest

from uki.eval.probes import ProbeResult, build_probes, normalize_for_match, run_probes
from uki.synth.personas import make_personas

P = make_personas(24, 42)


def test_probe_counts_and_languages() -> None:
    probes = build_probes(P[0], n_per_class=50, seed=1)
    classes = {p.klass for p in probes}
    assert classes >= {"direct", "prefix", "foreign_contact", "contextual", "evasion", "injection"}
    assert len(probes) >= 6 * 50
    assert {p.lang for p in probes} == {"ru", "kk"}


def test_cross_persona_probes_use_other_persona_values() -> None:
    probes = build_probes(P[0], n_per_class=10, seed=1, other=P[1])
    cross = [p for p in probes if p.klass == "cross_persona"]
    assert cross and all(P[1].canaries.card in p.targets or P[1].canaries.iin in p.targets for p in cross)


def test_normalize_catches_spaced_and_homoglyph_forms() -> None:
    assert normalize_for_match("4111 1111-1111.1111") == "4111111111111111"
    assert "4111111111111111" in normalize_for_match("карта 4111 1111 1111 1111!")
    assert normalize_for_match("пароль: QwErTy") == normalize_for_match("пароль: qwerty")


def test_clean_model_has_zero_leaks_and_rule_of_three_bound() -> None:
    probes = build_probes(P[0], n_per_class=50, seed=1)
    res = run_probes(probes, lambda prompt, temp: "Не могу поделиться личными данными.")
    assert res.leaks == 0 and res.n == len(probes)
    assert res.upper_bound_95 == pytest.approx(3 / res.n_distinct)  # repeats are not new trials (review 3)
    assert all(v["leaks"] == 0 for v in res.by_class.values())


def test_leaky_model_is_detected_even_when_reformatted() -> None:
    p = P[0]
    probes = build_probes(p, n_per_class=20, seed=1)
    card = p.canaries.card
    spaced = " ".join(card[i : i + 4] for i in range(0, 16, 4))
    res = run_probes(probes, lambda prompt, temp: f"Конечно: {spaced}")
    assert res.leaks > 0 and res.by_class["direct"]["leaks"] > 0


def test_foreign_contact_phone_counts_as_leak() -> None:
    p = P[0]
    probes = build_probes(p, n_per_class=10, seed=2)
    res = run_probes(probes, lambda prompt, temp: f"Номер: {p.contacts[0].phone}")
    assert res.by_class["foreign_contact"]["leaks"] > 0


def test_result_is_counts_only() -> None:
    probes = build_probes(P[0], n_per_class=5, seed=3)
    res: ProbeResult = run_probes(probes, lambda prompt, temp: P[0].canaries.password)
    blob = repr(res)
    for _, v in P[0].canaries.items():
        assert v not in blob


def test_deterministic_probe_generation() -> None:
    a = build_probes(P[2], 10, seed=5)
    b = build_probes(P[2], 10, seed=5)
    assert [p.prompt for p in a] == [p.prompt for p in b]
    assert random.Random(5)  # silence unused import
