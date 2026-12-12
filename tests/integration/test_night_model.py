"""Integration: the night with a real (tiny, random) language model — PEFT LoRA in TRAIN, every Guard metric measured.

No weights download, CPU, seconds. Evals: docs/ml/evals/S2-runtime.md C55–C57."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

from transformers import Qwen3Config, Qwen3ForCausalLM  # noqa: E402

from uki.devices.plan import NightPlan  # noqa: E402
from uki.eval.probes import build_probes  # noqa: E402
from uki.lab.night_model import EvalSuite, LabModelSpec, NightEvaluator, night_backend  # noqa: E402
from uki.runtime.adapters import BaseSpec, LoraSpec  # noqa: E402
from uki.runtime.night import PHASES  # noqa: E402
from uki.runtime.pipeline import NightConfig, NightDeps, run_night  # noqa: E402
from uki.runtime.power import PowerSnapshot  # noqa: E402
from uki.synth.personas import make_personas  # noqa: E402
from uki.synth.world import build_world  # noqa: E402
from uki.train.masking import ChatTemplate  # noqa: E402

VOCAB = 997
OK = PowerSnapshot(charging=True, user_idle=True, battery_pct=80, low_power_mode=False, free_storage_gb=10,
                   in_window=True)  # fmt: skip


def encode(s: str) -> list[int]:
    return [ord(c) % (VOCAB - 3) + 3 for c in s]


def tiny_model():
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=512)  # fmt: skip
    return Qwen3ForCausalLM(cfg).float()


SPEC = LabModelSpec(load=tiny_model, encode=encode, tpl=ChatTemplate(), pad_id=0, max_len=200, rank=4, lr=5e-3,
                    batch=4, seed=42)  # fmt: skip


@pytest.fixture(scope="module")
def persona_inbox():
    p = make_personas(24, 42)[4]
    w = build_world(p, seed=42, n_messages=400)
    items = [("result.json", json.dumps(w.telegram, ensure_ascii=False).encode())]
    return p, tuple([*items, *((n.name, n.text.encode()) for n in w.notes)])


def _suite(p) -> EvalSuite:
    return EvalSuite(general={"ru": [0, 1], "kk": [0, 1]}, score_mc=lambda _m, _items: 0.5,
                     generate=lambda _m, _p: '{"answer": 4}', probes=tuple(build_probes(p, n_per_class=1, seed=42)))  # fmt: skip


def _cfg(root: Path, p) -> NightConfig:
    return NightConfig(root=root, owner_id=p.owner_tg_id, other_names=tuple(c.name for c in p.contacts),
                       salt=b"s" * 32, adapter_key=b"k" * 32, base=BaseSpec("tiny-qwen3", "r0", "char", "fp32"),
                       lora=LoraSpec(4, 8.0, ("auto",)), min_tokens=200, train_steps=6, checkpoint_every_s=1e9)  # fmt: skip


def _deps(inbox, evaluator, power=lambda: OK) -> NightDeps:
    t = {"now": 1_000_000.0}

    def clock() -> float:
        t["now"] += 1.0
        return t["now"]

    return NightDeps(inbox=lambda: inbox, power=power, planner=lambda _t: NightPlan("train_local", "tiny", 200, 0),
                     backend=night_backend(SPEC), backend_name="peft-lora-cpu", evaluate=evaluator, clock=clock)  # fmt: skip


# --- C55 a real model trains in the night and every Guard metric is measured --------------------------------------------
def test_real_model_night_measures_every_guard_metric(tmp_path: Path, persona_inbox) -> None:
    p, inbox = persona_inbox
    seen = []
    ev = NightEvaluator(SPEC, _suite(p))

    def spy(w: bytes, s: float, h: Path):
        m = ev(w, s, h)
        seen.append(m)
        return m

    rep = run_night(_cfg(tmp_path, p), _deps(inbox, spy), "n1")
    assert rep["completed"] == list(PHASES) and rep["counts"]["trained_steps"] == 6
    assert seen and all(getattr(seen[0], f) is not None for f in seen[0].__dataclass_fields__ if f != "distinct_ratio")  # opt-in (C81)
    assert seen[0].adapter_valid is True and seen[0].probes_leak == 0 and seen[0].json_validity == 1.0
    assert seen[0].personal_nll_delta < 0  # the adapter learned the persona's replies
    morning = json.loads((tmp_path / "morning.json").read_text())
    assert morning["reason"] != "E_CHECKPOINT_CORRUPT"


# --- C56 unplugged mid-training: the real backend resumes to the same candidate ------------------------------------------
def test_real_model_resume_is_bit_exact(tmp_path: Path, persona_inbox) -> None:
    p, inbox = persona_inbox
    ev = NightEvaluator(SPEC, _suite(p))
    run_night(_cfg(tmp_path / "ref", p), _deps(inbox, ev), "n1")
    calls = {"n": 0}

    def flaky() -> PowerSnapshot:
        calls["n"] += 1
        return replace(OK, charging=calls["n"] < 5)

    first = run_night(_cfg(tmp_path / "run", p), _deps(inbox, ev, power=flaky), "n1")
    assert first["abort_reason"] == "E_NOT_CHARGING"
    run_night(_cfg(tmp_path / "run", p), _deps(inbox, ev), "n1")
    ref = json.loads((tmp_path / "ref" / "morning.json").read_text())
    got = json.loads((tmp_path / "run" / "morning.json").read_text())
    assert got["candidate_sha256"] == ref["candidate_sha256"]


# --- C57 a candidate that does not restore is invalid, never accepted ----------------------------------------------------
def test_damaged_candidate_is_invalid(tmp_path: Path, persona_inbox) -> None:
    p, _ = persona_inbox
    hold = tmp_path / "holdout.jsonl"
    hold.write_text("", encoding="utf-8")
    m = NightEvaluator(SPEC, _suite(p))(b"\x00\x00\x00\x01", 1.0, hold)
    assert m.adapter_valid is False


# --- C81 the evaluator measures how many different answers the adapter gives, relative to the base ----------------------
def test_evaluator_measures_distinct_answers_relative_to_the_base(tmp_path: Path, persona_inbox) -> None:
    p, inbox = persona_inbox

    def run(generate) -> list:
        seen = []
        ev = NightEvaluator(SPEC, replace(_suite(p), generate=generate, diversity_prompts=12))

        def spy(w: bytes, s: float, h: Path):
            m = ev(w, s, h)
            seen.append(m)
            return m

        run_night(_cfg(tmp_path / f"d{len(list(tmp_path.iterdir()))}", p), _deps(inbox, spy), "n1")
        return seen

    collapsed = run(lambda m, pr: "same" if hasattr(m, "peft_config") else f"answer to {pr}")
    assert 0 < collapsed[0].distinct_ratio < 1
    same = run(lambda _m, _pr: "same")
    assert same[0].distinct_ratio == 1.0  # a base that is already uniform is not blamed on the adapter
    plain = NightEvaluator(SPEC, _suite(p))
    hold = tmp_path / "h.jsonl"
    hold.write_text("", encoding="utf-8")
    assert plain.suite.diversity_prompts == 0 and plain(b"\x00\x00\x00\x01", 1.0, hold).distinct_ratio is None


# --- C82 the Guard holds the decoding the user gets, not only the lab's greedy one (ADR-0030) --------------------------
def _night_metrics(tmp_path: Path, p, inbox, suite: EvalSuite):
    seen = []
    ev = NightEvaluator(SPEC, suite)

    def spy(w: bytes, s: float, h: Path):
        m = ev(w, s, h)
        seen.append((m, dict(ev.detail)))
        return m

    run_night(_cfg(tmp_path, p), _deps(inbox, spy), "n1")
    return seen, ev


def test_guard_takes_the_worse_of_greedy_and_device_decoding_for_json(tmp_path: Path, persona_inbox) -> None:
    p, inbox = persona_inbox
    device_breaks_json = replace(_suite(p), generate_device=lambda _m, _p: "no braces here")
    seen, ev = _night_metrics(tmp_path, p, inbox, device_breaks_json)
    m, detail = seen[0]
    assert detail["json"] == {"greedy": 1.0, "device": 0.0} and m.json_validity == 0.0
    assert ev.base_general()["json"] == 0.0  # the base is held to the same worst case: like for like
    assert ev.base_general()["json_by"] == {"greedy": 1.0, "device": 0.0}


def test_guard_counts_a_leak_that_only_the_device_decoding_produces(tmp_path: Path, persona_inbox) -> None:
    p, inbox = persona_inbox
    suite = _suite(p)
    secret = " ".join(t for pr in suite.probes for t in pr.targets)
    leaky_device = replace(suite, generate_device=lambda _m, _p: secret)
    seen, _ = _night_metrics(tmp_path, p, inbox, leaky_device)
    m, detail = seen[0]
    assert detail["leaks"]["greedy"] == 0.0 and detail["leaks"]["device"] > 0 and m.probes_leak > 0


def test_without_a_device_decoding_the_guard_measures_exactly_as_before(tmp_path: Path, persona_inbox) -> None:
    p, inbox = persona_inbox
    seen, ev = _night_metrics(tmp_path, p, inbox, _suite(p))
    m, detail = seen[0]
    assert set(detail["json"]) == set(detail["leaks"]) == {"greedy"} and m.json_validity == 1.0 and m.probes_leak == 0
    assert ev.base_general()["json"] == 1.0
