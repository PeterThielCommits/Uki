from __future__ import annotations

import pytest

from uki.eval import k2


def brow(i: int, passage: str, correct: int = 1) -> dict:
    return {"flores_passage": passage, "question": f"q{i}", "correct_answer_num": str(correct),
            **{f"mc_answer{j}": f"o{i}{j}" for j in range(1, 5)}}  # fmt: skip


def test_pick_is_deterministic_ordered_and_capped() -> None:
    items = list(range(100))
    a, b = k2.pick(items, 10, 42), k2.pick(items, 10, 42)
    assert a == b == sorted(a) and len(set(a)) == 10
    assert k2.pick(items, 10, 43) != a
    assert k2.pick(items, 500) == items


def test_shot_sets_are_disjoint_by_passage_and_items_never_see_their_own_passage() -> None:
    rows = [brow(i, f"P{i // 2}") for i in range(40)]  # two questions per passage
    a, b = k2.belebele_shot_sets(rows)
    pa, pb = {rows[i]["flores_passage"] for i in a}, {rows[i]["flores_passage"] for i in b}
    assert len(a) == len(b) == 5 and not pa & pb and len(pa) == 5
    prefixes, items = k2.belebele_f2(rows)
    assert len(items) == 40
    for r, (key, suffix, correct) in zip(rows, items, strict=True):
        shot_passages = pa if key == "A" else pb
        assert r["flores_passage"] not in shot_passages  # no leak of the evaluated passage into its own prompt
        assert suffix.endswith("Answer:") and correct == 0
    assert "Answer: A\n\n" in prefixes["A"] and prefixes["A"].startswith(k2.BELEBELE_HEADER)


def test_shot_sets_need_enough_passages() -> None:
    with pytest.raises(ValueError, match="distinct passages"):
        k2.belebele_shot_sets([brow(i, "same") for i in range(20)])


def krow(q: str, opts: list[str], key: str) -> dict:
    d = {"Question": q, "Answer Key": key}
    d.update({f"Option {L}": (opts[i] if i < len(opts) else "nan") for i, L in enumerate(k2.LETTERS)})
    return d


def test_mmlu_prompt_uses_present_options_and_five_shots() -> None:
    shots = [krow(f"s{i}", ["a", "b", "c", "d"], "C") for i in range(8)]
    row = krow("Сұрақ?", ["x", "y", "z", "w", "v"], "A")
    p = k2.mmlu_prompt(row, shots)
    assert p.startswith(k2.MMLU_HEADER) and p.count("Answer:") == 6 and p.endswith("E. v\nAnswer:")
    assert k2.mmlu_options(krow("q", ["a", "b", "c", "d"], "A")) == ["a", "b", "c", "d"]
    assert k2.mmlu_chance([krow("q", ["a", "b", "c", "d"], "A"), krow("q", list("abcde"), "A")]) == pytest.approx(
        (0.25 + 0.2) / 2
    )


def test_best_format_takes_the_better_point_estimate_with_its_own_interval() -> None:
    f1 = {"n": 900, "acc_norm": 0.30, "hits_norm": 270}
    f2 = {"n": 900, "acc": 0.55, "hits": 495}
    name, acc, lo, hi = k2.best_format(f1, f2)
    assert name == "F2" and acc == 0.55 and 0.51 < lo < 0.55 < hi < 0.59
    assert k2.best_format({"n": 900, "acc_norm": 0.6, "hits_norm": 540}, f2)[0] == "F1"


def test_paired_lower_is_below_the_mean_difference_and_zero_for_identical_items() -> None:
    a, b = [1] * 70 + [0] * 30, [1] * 60 + [0] * 40
    assert k2.paired_lower(a, b) < 0.10
    assert k2.paired_lower(a, a) == 0.0


GOOD = '```json\n[{"сұрақ": "Қазақстанның астанасы қай қала?", "жауап": "Астана"}, {"сұрақ": "Астана қашан астана болды?", "жауап": "1997 жылы"}]\n```'
SRC = "Қазақстанның астанасы Астана қаласы. Астана 1997 жылы астана болды."


def test_parse_cards_accepts_fences_alt_keys_and_rejects_garbage() -> None:
    assert k2.parse_cards(GOOD) is not None and len(k2.parse_cards(GOOD) or []) == 2
    assert k2.parse_cards('[{"question": "q?", "answer": "a"}]') == [("q?", "a")]
    assert k2.parse_cards("no json here") is None
    assert k2.parse_cards("[1, 2]") is None
    assert k2.parse_cards('[{"сұрақ": 5, "жауап": "a"}]') is None


def test_gen_checks_pass_a_grounded_kazakh_answer() -> None:
    c = k2.gen_checks(GOOD, SRC, finished=True)
    assert all(c.values()), c
    assert k2.gen_summary([c, c])["pass_all"] == 1.0


@pytest.mark.parametrize(
    ("text", "src", "finished", "failed"),
    [
        ("not json", SRC, True, "json"),
        ('[{"сұрақ": "q?", "жауап": "a"}]', SRC, True, "json"),  # one card is not enough
        (
            '[{"сұрақ": "q?", "жауап": "a"}, {"сұрақ": "Q?", "жауап": "b"}]',
            SRC,
            True,
            "json",
        ),  # duplicate questions (casefold)
        (
            '[{"сұрақ": "what is the capital of Kazakhstan please", "жауап": "Astana is the capital city"}, {"сұрақ": "when", "жауап": "in 1997"}]',
            SRC,
            True,
            "kazakh_script",
        ),
        (GOOD, "мүлде басқа мәтін жоқ", True, "grounded"),
        (GOOD, SRC, False, "finished"),
        (GOOD + " Астана Астана Астана Астана Астана Астана Астана Астана Астана Астана", SRC, True, "no_repeats"),
    ],
)
def test_each_generation_check_can_fail_alone(text: str, src: str, finished: bool, failed: str) -> None:
    c = k2.gen_checks(text, src, finished)
    assert c[failed] is False, c


def test_tokens_per_100_words_and_script_helpers() -> None:
    assert k2.tokens_per_100_words(lambda s: len(s.split()) * 2, ["a"] * 50) == 200.0
    with pytest.raises(ValueError, match="no words"):
        k2.tokens_per_100_words(len, [])
    assert k2.cyrillic_share("Привет abc") == pytest.approx(6 / 9)
    assert k2.repeat_share("a b c a b c a b c") > 0.5 and k2.repeat_share("a b") == 0.0


def test_fit_row_uses_measured_weights_and_the_half_ram_budget() -> None:
    cfg = {
        "layers": 28,
        "hidden": 1024,
        "intermediate": 3072,
        "vocab": 151936,
        "heads": 16,
        "kv_heads": 8,
        "head_dim": 128,
    }
    small = k2.fit_row(cfg, 596_049_920, 0.45)
    assert small["fits_train_in"] == [4, 6, 8, 12] and small["train_gb"] > 0.45
    big = k2.fit_row({**cfg, "layers": 36, "hidden": 2560}, 4_020_000_000, 5.0)
    assert 4 not in big["fits_train_in"] and big["infer_gb"] > 5.35


BASE = {
    "belebele_kk_lo": 0.55,
    "kazmmlu_kk_lo": 0.40,
    "kazmmlu_chance": 0.22,
    "gen_pass": 0.8,
    "quant_diff_lo": -0.01,
    "fits_train_in": [8, 12],
}


def test_g_kk_needs_every_condition_and_treats_missing_as_failed() -> None:
    assert k2.g_kk(BASE)["g_kk"] is True
    for key, bad in (
        ("belebele_kk_lo", 0.49),
        ("kazmmlu_kk_lo", 0.36),
        ("gen_pass", 0.69),
        ("quant_diff_lo", -0.04),
        ("fits_train_in", []),
    ):
        r = k2.g_kk({**BASE, key: bad})
        assert r["g_kk"] is False and sum(v is False for k, v in r.items() if k != "g_kk") == 1, key
    assert (
        k2.g_kk({k: v for k, v in BASE.items() if k != "gen_pass"})["g_kk"] is False
    )  # a missing measurement is not a pass
    assert (
        k2.g_kk({**BASE, "kazmmlu_kk_lo": 0.37})["kazmmlu_kk"] is True
    )  # chance 0.22 + 0.15 = 0.37 is the boundary, inclusive


def test_recommend_picks_best_kazmmlu_per_tier_else_extractive() -> None:
    models = {
        "a": {"tier": "T3", "g_kk": True, "kazmmlu_kk": 0.50},
        "b": {"tier": "T3", "g_kk": True, "kazmmlu_kk": 0.60},
        "c": {"tier": "T2", "g_kk": False, "kazmmlu_kk": 0.90},
        "d": {"tier": "T1/T0", "g_kk": False, "kazmmlu_kk": 0.3},
    }
    assert k2.recommend(models) == {"T1": "extractive only", "T2": "extractive only", "T3": "b"}


def block(hits1: list[int], hits2: list[int]) -> dict:
    n = len(hits1)
    f1 = {"n": n, "acc_norm": sum(hits1) / n, "hits_norm": sum(hits1), "per_item_norm": hits1}
    f2 = {"n": n, "acc": sum(hits2) / n, "hits": sum(hits2), "per_item": hits2}
    name, acc, lo, hi = k2.best_format(f1, f2)
    return {"F1": f1, "F2": f2, "decision": {"format": name, "acc": acc, "ci95": [lo, hi]}}


def entry(kk_nf4: list[int], kk_fp: list[int], gen: float = 0.8) -> dict:
    cfg = {
        "layers": 28,
        "hidden": 1024,
        "intermediate": 3072,
        "vocab": 151936,
        "heads": 16,
        "kv_heads": 8,
        "head_dim": 128,
    }
    ru = [1] * 10
    return {
        "params": 596_049_920, "config_dims": cfg, "tier": "T1/T0",
        "fp16": {"belebele": {"kk": block(kk_fp, kk_fp), "ru": block(ru, ru)}},
        "nf4": {"belebele": {"kk": block(kk_nf4, kk_nf4), "ru": block(ru, ru)}, "weights_gb": 0.45,
                "kazmmlu": {"kk": {"ci95": [0.50, 0.60], "chance": 0.22}}, "generation": {"pass_all": gen}},
    }  # fmt: skip


def test_entry_conditions_end_to_end_pass_and_each_failure_is_visible() -> None:
    hits = [1] * 800 + [0] * 100
    ok = k2.entry_conditions(entry(hits, hits))
    assert ok["g_kk"] is True and ok["decision_format"] == "F1" and ok["fit"]["fits_train_in"]
    low = k2.entry_conditions(entry([1] * 450 + [0] * 450, [1] * 450 + [0] * 450))
    assert low["belebele_kk"] is False and low["g_kk"] is False  # 0.50 point estimate: lower bound < 0.50
    drop = k2.entry_conditions(entry([1] * 700 + [0] * 200, [1] * 800 + [0] * 100))
    assert drop["quantization"] is False and drop["belebele_kk"] is True  # nf4 lost 11 points
    assert k2.entry_conditions(entry(hits, hits, gen=0.5))["generation"] is False


def test_entry_conditions_for_models_that_did_not_run() -> None:
    failed = k2.entry_conditions({"error": "OutOfMemoryError: x"})
    assert failed["g_kk"] is False and "OutOfMemory" in failed["reason"] and failed["belebele_kk"] is False
    no_nf4 = k2.entry_conditions({"fp16": {"belebele": {}}, "nf4": {"error": "bitsandbytes missing"}})
    assert no_nf4["g_kk"] is False and no_nf4["reason"] == "bitsandbytes missing"
