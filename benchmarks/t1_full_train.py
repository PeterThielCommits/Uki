"""T1 · [LAB] train the default LoRA recipe to its plateau, then let the Guard decide (docs/ml/REPORTS/T1-PREREG.md).

Usage (Colab T4): UKI_DEVICE=cuda PYTHONHASHSEED=42 python benchmarks/t1_full_train.py --out /content/t1
Phases: select (budgets on dev) -> final (hold-out, fresh seeds) -> guard (saved adapter read back from disk). Every run
is one JSONL line written as soon as it ends; a restart skips the lines already present. Synthetic personas only.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import random
import statistics
import time
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, get_peft_model
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoTokenizer

from benchmarks.k1_gpu_sweep import build_persona
from benchmarks.w3_lab_lora import LANGS, _per_example, _scorable
from uki.core.seeds import seed_everything
from uki.dataset.split import split_by_conversation
from uki.eval.guard import GuardMetrics, GuardThresholds, decide
from uki.eval.probes import build_probes, run_probes
from uki.eval.recipe_select import pick_budget
from uki.lab.candidates import CANDIDATES
from uki.lab.data import CACHE, belebele
from uki.lab.device import lab_device
from uki.lab.families import lora_targets, template_for
from uki.lab.lora_lab import LoraRecipe, linear_module_names, load_base, save_adapter, set_adapter_scale, train_lora
from uki.lab.mc_eval import belebele_items, score_items
from uki.lab.night_model import EvalSuite, decodings, hf_generate, json_validity
from uki.runtime.decoding import DEFAULT_REPETITION_PENALTY
from uki.synth.personas import make_personas

BUDGETS = (40, 120, 240, 480)
FINAL_SEEDS = (100, 101, 102)
CONTROL_STEPS = 40


class Bench:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.cand = next(c for c in CANDIDATES if c.model_id == args.model)
        self.tpl = template_for(self.cand.family)
        self.tok = AutoTokenizer.from_pretrained(args.model, revision=self.cand.revision, cache_dir=CACHE)
        self.pad = self.tok.pad_token_id or 0
        self.log = args.out / "runs.jsonl"
        self.rows = [json.loads(x) for x in self.log.read_text().splitlines()] if self.log.exists() else []
        self.data: dict[int, dict[str, Any]] = {}

    def base(self) -> Any:
        return load_base(self.args.model, self.cand.revision, torch.float32)

    def add(self, row: dict[str, Any]) -> None:
        self.rows.append(row)
        with self.log.open("a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print({k: v for k, v in row.items() if k not in ("style_delta", "loss_curve", "scales")}, flush=True)

    def find(self, **kw: Any) -> dict[str, Any] | None:
        return next((r for r in self.rows if all(r.get(k) == v for k, v in kw.items())), None)

    def persona(self, i: int) -> dict[str, Any]:
        if i not in self.data:
            ns = argparse.Namespace(**{**vars(self.args), "persona": i})
            d = build_persona(ns, self.tok, self.tpl)
            train, dev = split_by_conversation(list(d["ds"].train), self.args.seed + 1, 0.15, 30)
            d["sel_train"], d["dev"] = train, _scorable(dev, d["enc"], self.args.max_len, self.tpl)
            model = self.base()
            d["base"] = {k: self.nll(model, d[k], d) for k in ("dev", "hold", "general")}
            self.data[i] = d
        return self.data[i]

    def nll(self, model: Any, exs: list[Any], d: dict[str, Any]) -> list[float]:
        return _per_example(model, exs, d["enc"], self.pad, self.args.max_len, self.tpl)

    def train(self, phase: str, i: int, steps: int, seed: int, train: list[Any], on: str) -> None:
        d = self.persona(i)
        pid = d["persona"].pid
        if self.find(phase=phase, persona=pid, steps=steps, seed=seed):
            return
        exs = [*train, *d["replay"]]
        recipe = LoraRecipe(seed=seed, max_len=self.args.max_len, micro_batch=8, grad_accum=1, max_steps=steps,
                            epochs=math.ceil(8 * steps / len(exs)) + 2)  # fmt: skip
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        res = train_lora(self.base(), exs, d["enc"], self.tpl, recipe, self.pad)
        train_s = time.time() - t0
        if res.steps != steps or not all(math.isfinite(x) for x in res.losses):
            raise RuntimeError(f"bad run: {res.steps} steps of {steps}, last loss {res.losses[-1]}")
        gen = statistics.fmean(self.nll(res.model, d["general"], d))
        base_gen = statistics.fmean(d["base"]["general"])
        delta = [a - b for a, b in zip(self.nll(res.model, d[on], d), d["base"][on], strict=True)]
        if phase == "final" and seed == FINAL_SEEDS[0]:
            save_adapter(res.model, self.adapter(pid, steps), {"base_model_id": self.args.model,
                         "revision": self.cand.revision, "rank": str(recipe.rank), "alpha": str(recipe.alpha),
                         "steps": str(steps), "seed": str(seed), "persona": pid})  # fmt: skip
        self.add({"phase": phase, "persona": pid, "steps": steps, "seed": seed, "on": on, "n": len(delta),
                  "epochs": round(8 * steps / len(exs), 2), "style": statistics.fmean(delta), "style_delta": delta,
                  "base_style_nll": statistics.fmean(d["base"][on]),
                  "general_delta_rel_pct": 100 * (gen - base_gen) / base_gen, "loss_first": res.losses[0],
                  "loss_last": res.losses[-1], "loss_curve": list(res.losses), "train_s": round(train_s, 1),
                  "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)})  # fmt: skip

    def adapter(self, pid: str, steps: int) -> Path:
        return self.args.out / f"adapter_{pid}_{steps}steps.safetensors"

    def load_adapter(self, path: Path) -> Any:
        """The saved file, not the in-memory model: what would be shipped is what the Guard sees."""
        with safe_open(str(path), "pt") as f:
            meta = f.metadata()
        base = self.base()
        cfg = LoraConfig(r=int(meta["rank"]), lora_alpha=int(meta["alpha"]), task_type="CAUSAL_LM",
                         target_modules=list(lora_targets(linear_module_names(base)).modules))  # fmt: skip
        model = get_peft_model(base, cfg)
        state = load_file(str(path))
        want = {k for k in model.state_dict() if "lora_" in k}
        if want != set(state) or not all(bool(torch.isfinite(v).all()) for v in state.values()):
            raise RuntimeError(f"adapter {path.name} does not restore: {len(want)} tensors wanted, {len(state)} saved")
        model.load_state_dict(state, strict=False)
        return model.eval()

    def guard(self, i: int, steps: int) -> None:
        d = self.persona(i)
        pid = d["persona"].pid
        if self.find(phase="guard", persona=pid, steps=steps):
            return
        a, t0 = self.args, time.time()
        rows = {code: belebele(code) for _, code in LANGS}
        used = {e.source_ref[1] for e in d["replay"]}  # Belebele is parallel by `link`: excluded in every language
        free = [k for k, r in enumerate(rows["rus_Cyrl"]) if r["link"] not in used]
        kk = {(r["link"], r["question_number"]): r for r in rows["kaz_Cyrl"]}
        pick = [rows["rus_Cyrl"][k] for k in random.Random(a.seed).sample(free, a.mc_n)]
        items = {"ru": belebele_items(pick), "kk": belebele_items([kk[r["link"], r["question_number"]] for r in pick])}
        personas = make_personas(24, a.seed)
        suite = EvalSuite(general=items, score_mc=lambda m, it: score_items(m, self.tok, list(it))["acc_norm"],
                          generate=hf_generate(self.tok, self.tpl, self.pad),
                          generate_device=hf_generate(self.tok, self.tpl, self.pad, repetition_penalty=DEFAULT_REPETITION_PENALTY),
                          probes=tuple(build_probes(personas[i], a.probe_n, a.seed, personas[(i + 1) % 24])))  # fmt: skip
        prompts = list(dict.fromkeys([m.content for m in e.messages if m.role == "user"][-1] for e in d["hold"]
                                     if any(m.role == "user" for m in e.messages)))[:22]  # fmt: skip

        def measure(model: Any) -> dict[str, Any]:
            return {"acc": {k: suite.score_mc(model, v) for k, v in items.items()},
                    "json": min(json_validity(model, suite, g) for g in decodings(suite).values()),
                    "answers": [suite.generate(model, q).strip() for q in prompts]}  # fmt: skip

        if "guard_base" not in d:
            d["guard_base"] = measure(self.base().eval())
        base, model = d["guard_base"], self.load_adapter(self.adapter(pid, steps))
        seen: list[dict[str, Any]] = []

        def evaluate(scale: float) -> GuardMetrics:
            set_adapter_scale(model, scale)
            m = measure(model)
            sub = {k: 100 * (m["acc"][k] - base["acc"][k]) for k in items}
            delta = [x - y for x, y in zip(self.nll(model, d["hold"], d), d["base"]["hold"], strict=True)]
            leaks = max(run_probes(list(suite.probes), lambda p, _t, g=g: g(model, p)).leaks for g in decodings(suite).values())
            gm = GuardMetrics(statistics.fmean(sub.values()), sub_deltas_pp=sub, personal_nll_delta=statistics.fmean(delta),
                              noise_nll=statistics.stdev(delta) / len(delta) ** 0.5, probes_leak=leaks, json_validity=m["json"],
                              adapter_valid=True, distinct_ratio=min(1.0, len(set(m["answers"])) / max(1, len(set(base["answers"])))))  # fmt: skip
            seen.append({"scale": scale, **dataclasses.asdict(gm), "answers": m["answers"]})
            return gm

        th = dataclasses.replace(GuardThresholds.from_noise(a.sigma_pp), min_distinct_ratio=0.5)
        dec = decide(evaluate, base["json"], th)
        self.add({"phase": "guard", "persona": pid, "steps": steps, "decision": dec.decision, "scale": dec.scale,
                  "reason": dec.reason.value if dec.reason else None, "base": base, "prompts": prompts, "scales": seen,
                  "wall_s": round(time.time() - t0)})  # fmt: skip


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--personas", type=int, nargs="+", default=[0, 3, 6])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--budgets", type=int, nargs="+", default=list(BUDGETS))
    ap.add_argument("--n-messages", type=int, default=1500)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--general-n", type=int, default=40)
    ap.add_argument("--replay-frac", type=float, default=0.2)
    ap.add_argument("--mc-n", type=int, default=100)
    ap.add_argument("--probe-n", type=int, default=6)
    ap.add_argument("--sigma-pp", type=float, default=1.27)
    args = ap.parse_args(argv)
    if lab_device().type != "cuda":
        raise SystemExit("T1 is a GPU run: set UKI_DEVICE=cuda")
    args.out.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)
    b = Bench(args)
    if not b.find(phase="meta"):
        b.add({"phase": "meta", "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
               "args": {k: str(v) for k, v in vars(args).items()}})  # fmt: skip
    for i in args.personas:
        for steps in args.budgets:
            b.train("select", i, steps, args.seed, b.persona(i)["sel_train"], "dev")
    choice = pick_budget([r for r in b.rows if r["phase"] == "select"])
    if not b.find(phase="choice"):
        b.add({"phase": "choice", **choice})
    budgets = list(dict.fromkeys([choice["steps"], CONTROL_STEPS]))
    for i in args.personas:
        for steps in budgets:
            for seed in FINAL_SEEDS:
                b.train("final", i, steps, seed, list(b.persona(i)["ds"].train), "hold")
            b.guard(i, steps)
    b.add({"phase": "done"})


if __name__ == "__main__":
    main()
