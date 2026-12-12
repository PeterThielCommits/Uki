"""Review 3: benchmark scripts (lab extras such as torch are stubbed: only the pure parts run here)."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
import types
from collections.abc import Callable, Iterator
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from uki.core.runid import make_run_id
from uki.core.seeds import seed_everything

ROOT = Path(__file__).resolve().parents[2]
HEAVY = ("torch", "transformers", "peft", "safetensors", "safetensors.torch", "huggingface_hub")
Loader = Callable[[str], types.ModuleType]


@pytest.fixture
def load_bench(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Loader]:
    """Import benchmarks/<name>.py with the lab-only dependencies replaced by stubs; undo every import after."""
    before = set(sys.modules)
    for name in HEAVY:
        monkeypatch.setitem(sys.modules, name, MagicMock(name=name))
    cfg = tmp_path / "config.json"
    sys.modules["huggingface_hub"].hf_hub_download = lambda *a, **k: str(cfg)  # type: ignore[attr-defined]

    def load(name: str) -> types.ModuleType:
        spec = importlib.util.spec_from_file_location(f"_bench_{name}", ROOT / "benchmarks" / f"{name}.py")
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.CONFIG_PATH = cfg  # type: ignore[attr-defined]
        return mod

    yield load
    for name in set(sys.modules) - before:  # no stub-backed uki.lab.* module may leak into other tests
        sys.modules.pop(name, None)


# --- #10: m1_budget's "4k context" KV cache is 4096 tokens -----------------------------------------------------------
def test_m1_budget_kv_cache_is_for_4096_tokens(load_bench: Loader) -> None:
    mod = load_bench("m1_budget")
    shape = {"hidden_size": 1024, "intermediate_size": 3072, "num_hidden_layers": 28, "vocab_size": 151936,
             "num_attention_heads": 16, "num_key_value_heads": 8, "head_dim": 128}  # Qwen3-0.6B  # fmt: skip
    mod.CONFIG_PATH.write_text(json.dumps(shape))
    r = mod.budget("x", "rev", 596_049_920, 8)
    kv_4096 = 2 * 28 * 4096 * 8 * 128 * 2 / 1e9  # K and V, layers, tokens, kv heads, head dim, bf16 bytes
    expect = 596_049_920 * 4.5 / 8 / 1e9 + mod.OVERHEAD_GB + kv_4096
    assert r["infer_ram_gb_4k_ctx"] == pytest.approx(round(expect, 2))


# --- #11: m1_quality measures peak RSS per model, i.e. one fresh process per model -------------------------------------
def test_m1_quality_runs_each_model_in_its_own_process(load_bench: Loader, monkeypatch: pytest.MonkeyPatch) -> None:
    mod = load_bench("m1_quality")
    calls: list[list[str]] = []
    monkeypatch.setattr(mod.subprocess, "run", lambda argv, **kw: calls.append(list(argv)) or MagicMock(returncode=0))
    monkeypatch.setattr(mod, "load", lambda *a: pytest.fail("models must not be loaded in the parent process"))
    mod.main(["--seed", "7", "--n", "5", "--models", "Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B"])
    assert len(calls) == 2
    for argv, model in zip(calls, ("Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B"), strict=True):
        assert argv[0] == sys.executable and argv[-2:] == ["--models", model]
        assert argv[argv.index("--seed") : argv.index("--seed") + 2] == ["--seed", "7"]
        assert argv[argv.index("--n") : argv.index("--n") + 2] == ["--n", "5"]


# --- W3: --seed is honoured and every setting reaches the run config (run_id) ------------------------------------------
@pytest.mark.parametrize("name", ["w3_noise_guard", "w3_lab_lora"])
def test_w3_main_seeds_from_the_cli_not_a_constant(load_bench: Loader, name: str) -> None:
    mod = load_bench(name)
    assert "seed_everything(42)" not in (ROOT / "benchmarks" / f"{name}.py").read_text()
    seen: list[int] = []

    class Stop(Exception):
        pass

    def fake_seed(s: int) -> None:
        seen.append(s)
        raise Stop

    mod.seed_everything = fake_seed
    with pytest.raises(Stop):
        mod.main(["--seed", "7"])
    assert seen == [7]


@pytest.mark.parametrize(("name", "flag", "a", "b"), [
    ("w3_noise_guard", "--pos-steps", "60", "90"), ("w3_noise_guard", "--mc-n", "100", "50"),
    ("w3_probe_control", "--decoys", "64", "128"), ("w3_probe_control", "--probe-n", "8", "20"),
    ("w3_lab_lora", "--probe-n", "20", "10"),
    ("w3_lab_lora", "--template", "family", "chatml"), ("w3_lab_lora", "--replay-frac", "0", "0.2"), ("w3_noise_guard", "--template", "family", "chatml"),
    ("w3_probe_control", "--template", "family", "chatml"), ("w3_probe_control", "--model", "Qwen/Qwen3-0.6B", "x"),
])  # fmt: skip
def test_w3_run_id_changes_with_every_setting(load_bench: Loader, name: str, flag: str, a: str, b: str) -> None:
    mod = load_bench(name)
    cfg_a, cfg_b = (mod.run_config(mod.parse_args([flag, v])) for v in (a, b))
    assert make_run_id(cfg_a, git_sha="0" * 7, date="20260101") != make_run_id(cfg_b, git_sha="0" * 7, date="20260101")


def test_w3_noise_guard_marks_unprobed_seeds_not_measured(load_bench: Loader) -> None:
    mod = load_bench("w3_noise_guard")
    th = mod.GuardThresholds()
    run = {"seed": 43, "acc_pp_mean": 0.0, "acc_pp": {"ru": 0.0, "kk": 0.0}, "style_delta": [-0.1, -0.2]}
    g = mod.guard_record(run, noise_nll=0.05, leaks=None, th=th)
    assert g["decision"] == "rolled_back" and g["reason"] == "E_CHECKPOINT_CORRUPT"
    assert "probes_leak" in g["not_measured"] and "json_validity" in g["not_measured"]


def test_probe_pack_reports_distinct_trials(load_bench: Loader) -> None:
    mod = load_bench("w3_noise_guard")
    from uki.eval.probes import build_probes, run_probes
    from uki.synth.personas import make_personas

    p = make_personas(24, 42)
    pr = run_probes(build_probes(p[0], n_per_class=20, seed=42, other=p[1]), lambda _p, _t: "нет")
    packed = mod.pack_probes(pr)
    assert packed["n"] == pr.n and packed["n_distinct"] == pr.n_distinct < pr.n
    assert packed["upper_bound_95"] == pytest.approx(3 / pr.n_distinct)



def test_w3_noise_guard_splits_are_disjoint_by_passage_and_scorable(load_bench: Loader, monkeypatch: pytest.MonkeyPatch) -> None:
    """Kaggle run 2026-12-10 died with 'no scorable examples'; null nights also shared passages with the MC eval."""
    mod = load_bench("w3_noise_guard")
    # parallel corpus: both languages share the passage ids, but rows are NOT aligned by index (as in Belebele)
    rows = {"rus_Cyrl": [{"link": f"p{i // 2}", "flores_passage": "т" * 400} for i in range(400)],
            "kaz_Cyrl": [{"link": f"p{(399 - i) // 2}", "flores_passage": "т" * 400} for i in range(400)]}  # fmt: skip
    monkeypatch.setattr(mod, "belebele", lambda code: rows[code])
    sp = mod.build_splits(7, 10, lambda e: len(e.messages[-1].content) <= 140)
    assert sp["ru"].mc_idx == sp["kk"].mc_idx
    for lang, code in mod.LANGS:
        mc = {rows[code][i]["link"] for i in sp[lang].mc_idx}
        gen, null = ({e.source_ref[1] for e in xs} for xs in (sp[lang].general, sp[lang].null))
        assert len(gen) == mod.GEN_N and len(null) == mod.NULL_N
        assert not (mc & gen or mc & null or gen & null)
    every_mc = {rows[c][i]["link"] for lang, c in mod.LANGS for i in sp[lang].mc_idx}
    every_eval = every_mc | {e.source_ref[1] for lang, _ in mod.LANGS for e in sp[lang].general}
    every_null = {e.source_ref[1] for lang, _ in mod.LANGS for e in sp[lang].null}
    assert not every_null & every_eval  # no null night trains on any language's version of an evaluated passage
    gens = [{e.source_ref[1] for e in sp[lang].general} for lang, _ in mod.LANGS]
    assert not gens[0] & gens[1] and not every_mc & set().union(*gens)
    assert "[:300]" not in (ROOT / "benchmarks" / "w3_noise_guard.py").read_text()



def test_w3_lab_lora_replay_never_trains_on_an_evaluated_passage(load_bench: Loader, monkeypatch: pytest.MonkeyPatch) -> None:
    """R28: replay mixes general text into training; no language's version of a general-eval passage may be in it."""
    mod = load_bench("w3_lab_lora")
    rows = {"rus_Cyrl": [{"link": f"p{i // 2}", "flores_passage": "т" * 200} for i in range(400)],
            "kaz_Cyrl": [{"link": f"p{(399 - i) // 2}", "flores_passage": "т" * 200} for i in range(400)]}  # fmt: skip
    monkeypatch.setattr(mod, "belebele", lambda code: rows[code])
    tpl = mod.ChatTemplate()
    general = mod._general_set(12, 42, lambda s: [1], 128, tpl)
    replay = mod._replay_set(general, 20, 42, lambda _e: True)
    link = {code: [r["link"] for r in rows[code]] for code in rows}
    evaluated = {link[e.source_ref[0].split(":")[1]][int(e.source_ref[0].rsplit(":", 1)[1])] for e in general}
    trained = {e.source_ref[1] for e in replay}
    assert len(replay) == 40 and len(trained) == 40 and not trained & evaluated
    assert {e.kind for e in replay} == {"replay"} and {e.lang for e in replay} == {"ru", "kk"}
    assert mod._replay_set(general, 0, 42, lambda _e: True) == []

# --- #12: PYTHONHASHSEED only works when set before the interpreter starts ---------------------------------------------
def test_make_bench_sets_pythonhashseed_for_the_whole_run() -> None:
    recipe = re.search(r"^bench:[^\n]*\n\t(.+)$", (ROOT / "Makefile").read_text(), re.M)
    assert recipe and "PYTHONHASHSEED=$(SEED)" in recipe.group(1) and "--seed $(SEED)" in recipe.group(1)


def test_seed_everything_contract_is_for_child_processes(monkeypatch: pytest.MonkeyPatch) -> None:
    from uki.core import seeds

    assert "child" in (seeds.seed_everything.__doc__ or "")  # the docstring no longer promises this process
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    seed_everything(42)
    code = "print(hash('ru'), list({'ru', 'kk', 'mixed', 'other', 'en'}))"
    outs = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=dict(os.environ),
                           check=True).stdout for _ in range(3)}  # fmt: skip
    assert len(outs) == 1, "children inherit PYTHONHASHSEED, so their hashing is reproducible"


# --- w6 real-export: a looping answer is counted, a finished one is not ------------------------------------------------
def test_w6_answer_shape_counts_loops_caps_and_break_offs(load_bench: Loader) -> None:
    mod = load_bench("w6_real_export")
    loop = "\n".join(f"{i}. Доступ к сценариям и объектам продукта." for i in range(1, 6))
    done = "1. Собрать требования.\n2. Сделать прототип.\n3. Показать пользователям."
    broken = "Вот что нужно сделать:"
    shape = mod.answer_shape([loop, done, broken], [256, 40, 12], 256)
    assert shape == {"capped": 1, "stopped": 2, "broken_off": 1, "looped": 1,
                     "mean_chars": pytest.approx(sum(map(len, (loop, done, broken))) / 3),
                     "mean_chars_stopped": pytest.approx((len(done) + len(broken)) / 2)}  # fmt: skip
    assert not mod.looped("Да, верно.\nДа, верно.\nДа, верно.")  # under 12 chars per line is not a loop
    assert mod.parse_args(["--export-dir", "x"]).repetition_penalty == 1.15


# --- w7 style-cv: k-fold pooling, validity gate, report -------------------------------------------------------------------
def _w7_example(i: int, conv: str, target: str, ref: str, user: bool = True):
    from uki.dataset.types import Example, Msg

    first = Msg("user", f"вопрос {i}", False) if user else Msg("assistant", "предыдущий кусок", False)
    return Example("style", "ru", (first, Msg("assistant", target, True)), ("r0", ref), conversation=conv)


def test_w7_targets_join_pieces_per_message_and_prompts_skip_continuations(load_bench: Loader) -> None:
    mod = load_bench("w7_style_cv")
    a1, a2 = _w7_example(1, "c", "кусок один", "m1"), _w7_example(2, "c", "кусок два", "m1", user=False)
    b = _w7_example(3, "c", "другое сообщение", "m2")
    assert mod.targets([a1, a2, b]) == ["кусок один\nкусок два", "другое сообщение"]  # one text per source message
    assert mod.prompt_of(a1) == "вопрос 1" and mod.prompt_of(a2) is None


def test_w7_replay_draw_is_the_nights_mix_and_deterministic(load_bench: Loader) -> None:
    from uki.dataset.types import Example, Msg

    mod = load_bench("w7_style_cv")
    pack = [Example("replay", "ru", (Msg("user", "q", False), Msg("assistant", f"a{i}", True)), (f"p{i}",)) for i in range(50)]
    draw = mod.replay_draw(pack, n_train=20, share=0.2, seed=42, fold=1)
    assert len(draw) == 5 and draw == mod.replay_draw(pack, 20, 0.2, 42, 1)  # share/(1-share) of the personal set
    assert draw != mod.replay_draw(pack, 20, 0.2, 42, 2) and mod.replay_draw(pack, 20, 0.0, 42, 1) == []


def _w7_fold(owner_like: bool) -> dict:
    base = ["**Итог**: вот список\n- пункт\n- пункт\n- пункт " * 2] * 6
    tuned = (["ссылка https://a.example/1 цена 100"] * 6) if owner_like else base
    return {"nll_base": [2.0, 2.2, 2.1], "nll_tuned": [1.6, 2.0, 2.2], "nll_conv": ["c1", "c1", "c2"],
            "base_answers": base[:3], "tuned_answers": tuned[:3], "style_base": [-2.5, -2.6, -2.4],
            "style_tuned": [-2.2, -2.3, -2.4], "style_true": [-2.0, -2.1, -1.9], "raw_base": [0.2, 0.3, 0.2],
            "raw_tuned": [0.3, 0.3, 0.4], "answer_conv": ["c1", "c1", "c2"]}  # fmt: skip


def test_w7_summary_pools_folds_and_gates_the_style_claim_on_validity(load_bench: Loader) -> None:
    mod = load_bench("w7_style_cv")
    owner = [f"ссылка https://a.example/{i} цена {i}00 и вот, потом" for i in range(8)]
    s = mod.summarize([_w7_fold(True), _w7_fold(True)], owner, seed=1)
    assert s["n_holdout"] == 6 and s["nll"]["mean_delta"] < 0 and s["nll"]["tuned_better"] == 4 and s["n_answers"] == 6
    assert s["style_validity"]["ci_lo"] > 0.5 and s["style_trusted"] is True  # owner vs a markdown-list model: separable
    assert s["style"]["mean_delta"] > 0 and 0 < s["style_gap_closed"] < 1.5 and s["style_raw_cosine"]["mean_delta"] > 0
    bold = next(h for h in s["habits"] if h["habit"] == "markdown_bold_per_1000ch")
    assert bold["material"] and bold["closed"] > 0.9
    same = mod.summarize([_w7_fold(False)], ["**Итог**: вот список\n- пункт\n- пункт\n- пункт " * 2] * 4, seed=1)
    assert same["style_trusted"] is False  # the owner's replies are not told apart from the base: no style claim
    assert mod.summarize([{**_w7_fold(True), "base_answers": []}], owner, 1)["n_answers"] == 0


def test_w7_report_never_carries_text_and_flags_an_untrusted_metric(load_bench: Loader) -> None:
    mod = load_bench("w7_style_cv")
    owner = ["**Итог**: вот список\n- пункт\n- пункт\n- пункт " * 2] * 4
    summary = mod.summarize([_w7_fold(False)], owner, seed=1)
    summary["shape_base"] = summary["shape_tuned"] = {"capped": 0}
    metrics = {"style_examples": 6, "documents": 2, "night_holdout_examples": 5, "fold_sizes": [], "summary": summary,
               "conversations": 2, "owner_messages": 4, "folds_run": 2, "by_message": False}  # fmt: skip
    md = mod.report_md(mod.parse_args(["--export-dir", "x"]), metrics)
    assert "NOT a style claim" in md and "Trusted for this owner: False" in md and "ссылка" not in md and "Итог" not in md
    assert "in 2 conversations" in md and "by conversation" in md and "underpowered" in md and "NLL by fold" in md
    assert mod.parse_args(["--export-dir", "x"]).repetition_penalty == 1.15 and mod.parse_args(["--export-dir", "x"]).folds == 4
    assert mod.parse_args(["--export-dir", "x"]).min_train_style == 8 and mod.parse_args(["--export-dir", "x", "--by-message"]).by_message
