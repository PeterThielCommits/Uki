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
