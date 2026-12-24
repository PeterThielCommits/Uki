"""T2 · [LAB] Qwen3-1.7B persona adapters for the local chat, with a replay that keeps format and answering (T2-PREREG.md).

Usage (Colab T4): UKI_DEVICE=cuda PYTHONHASHSEED=42 python benchmarks/t2_chat_train.py --out /content/t2
Same phases, log and budget rule as T1. The base stays on the GPU: LoRA is unloaded after every run and the base's NLL
is checked to be exactly what it was, so runs cannot contaminate each other.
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

from benchmarks.k1_gpu_sweep import build_persona
from benchmarks.t1_full_train import FINAL_SEEDS, Bench
from benchmarks.w3_lab_lora import LANGS, _scorable
from uki.core.seeds import seed_everything
from uki.dataset.split import split_by_conversation
from uki.dataset.types import Example, Msg
from uki.eval.guard import GuardMetrics, GuardThresholds, decide
from uki.eval.probes import build_probes, run_probes
from uki.eval.recipe_select import pick_budget
from uki.lab.data import belebele
from uki.lab.device import lab_device
from uki.lab.families import lora_targets
from uki.lab.lora_lab import LoraRecipe, linear_module_names, load_base, save_adapter, set_adapter_scale, train_lora
from uki.lab.mc_eval import belebele_items, score_items
from uki.lab.night_model import JSON_PROMPTS, EvalSuite, json_validity
from uki.lab.replay_pack import build_pack
from uki.runtime.decoding import DEFAULT_REPETITION_PENALTY
from uki.synth.personas import make_personas

BUDGETS = (20, 40, 80)
MICRO, ACCUM = 4, 2
SELF_RU = (
    "Почему небо голубое?", "Как сварить рис?", "Что такое фотосинтез?", "Посоветуй, как лучше учить английский.",
    "Чем кошка отличается от собаки?", "Сколько будет 15 минус 6?", "Столица Франции?", "Кто написал «Войну и мир»?",
    "Как успокоиться перед экзаменом?", "Зачем нужны витамины?", "Что такое инфляция?", "Как работает холодильник?",
    "Назови три фрукта.", "Как правильно чистить зубы?", "Что взять в поход?", "Сколько минут в часе?",
    "Какая планета самая большая?", "Как составить резюме?", "Что такое интернет?", "Объясни простыми словами, что такое гравитация.",
    "Сколько будет 6 умножить на 7?", "Как заварить чай?", "Почему важно спать?", "Что подарить другу на день рождения?",
    "Какой океан самый большой?", "Что такое программа?", "Как начать бегать по утрам?", "Привет! Чем ты можешь помочь?",
)  # fmt: skip
SELF_KK = (
    "Сәлем! Қалайсың?", "Аспан неге көк?", "Шайды қалай демдейді?", "Францияның астанасы қандай?", "Бір сағатта неше минут бар?",
    "15-тен 6-ны алса неше болады?", "Үш жемісті ата.", "Интернет деген не?", "Ұйқы неге маңызды?", "Абай Құнанбайұлы кім?",
    "Ағылшын тілін қалай үйренуге болады?", "Ең үлкен мұхит қайсы?",
)  # fmt: skip
JSON_MORE = (
    "Ответь только JSON-объектом с ключом \"sum\": сколько будет 7 плюс 5?", "Верни только JSON вида {\"color\": \"...\"}: какого цвета трава?",
    "Только JSON с ключами \"name\" и \"age\": Айгуль, 25 лет.", "Ответь только JSON с ключом \"ok\": вода мокрая? true или false.",
    "Верни только JSON вида {\"items\": [...]}: три овоща.", "Только JSON с ключом \"day\": какой день идёт после понедельника?",
    "Ответь только JSON-объектом с ключом \"country\": где находится Париж?", "Верни только JSON с ключом \"animal\": кто мяукает?",
    "Только JSON с ключом \"month\": первый месяц года?", "Верни только JSON вида {\"yes\": true}: снег белый?",
    "Тек JSON қайтар, кілті \"sum\": 4 қосу 6 неше?", "Тек JSON қайтар, кілті \"color\": қар қандай түсті?",
    "Тек JSON қайтар, кілті \"city\": Қазақстанның ең үлкен қаласы?", "Тек JSON қайтар, кілті \"animal\": мияулайтын жануар?",
    "Тек JSON қайтар, кілттері \"name\" және \"age\": Ержан, 30 жаста.", "Тек JSON қайтар, кілті \"day\": дүйсенбіден кейінгі күн?",
)  # fmt: skip
QA = (  # (question, accepted substrings, lower case)
    ("Сколько будет 2 плюс 2?", ("4", "четыре")), ("Столица Казахстана?", ("астан",)), ("Столица России?", ("москв",)),
    ("Сколько дней в неделе?", ("7", "семь")), ("Какого цвета снег?", ("бел",)), ("Кто написал «Евгения Онегина»?", ("пушкин",)),
    ("Сколько будет 10 минус 3?", ("7", "семь")), ("Столица Японии?", ("токио",)), ("Сколько месяцев в году?", ("12", "двенадцат")),
    ("Какая звезда ближе всего к Земле?", ("солнц",)), ("Сколько будет 5 умножить на 5?", ("25", "двадцать пять")),
    ("На какой планете мы живём?", ("земл",)), ("Сколько ног у паука?", ("8", "восемь", "восьм")), ("Из чего делают хлеб?", ("мук",)),
    ("Екі қосу екі неше болады?", ("4", "төрт")), ("Қазақстанның астанасы қандай қала?", ("астана",)),
    ("Бір аптада неше күн бар?", ("7", "жеті")), ("Қар қандай түсті?", ("ақ",)), ("Ресейдің астанасы қандай қала?", ("мәскеу", "москва")),
    ("Бір жылда неше ай бар?", ("12", "он екі")),
)  # fmt: skip


class ChatBench(Bench):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__(args)
        self.model = load_base(args.model, self.cand.revision, torch.float32).eval()
        rows = {code: belebele(code) for _, code in LANGS}
        kk = {(r["link"], r["question_number"]): r for r in rows["kaz_Cyrl"]}
        pick = random.Random(args.seed).sample(rows["rus_Cyrl"], args.mc_n)
        self.items = {"ru": belebele_items(pick), "kk": belebele_items([kk[r["link"], r["question_number"]] for r in pick])}
        self.rows_bb, self.banned = rows, {r["link"] for r in pick}

    def base(self) -> Any:
        return self.model

    def replies(self, model: Any, prompts: list[str], penalty: float, max_new: int = 48) -> dict[str, tuple[str, bool]]:
        """Greedy answers in left-padded batches: prompt -> (text, ended by itself)."""
        out: dict[str, tuple[str, bool]] = {}
        todo = sorted(dict.fromkeys(prompts), key=len)
        eos = set(model.generation_config.eos_token_id)
        for i in range(0, len(todo), 16):
            part = todo[i : i + 16]
            ids = self.tok([self.tpl.prompt(p) for p in part], return_tensors="pt", add_special_tokens=False, padding=True,
                           padding_side="left").to(lab_device())  # fmt: skip
            with torch.inference_mode():
                gen = model.generate(**ids, do_sample=False, max_new_tokens=max_new, pad_token_id=self.pad, repetition_penalty=penalty,
                                     temperature=None, top_p=None, top_k=None)[:, ids["input_ids"].shape[1] :]  # fmt: skip
            for p, row in zip(part, gen.tolist(), strict=True):
                out[p] = (self.tok.decode(row, skip_special_tokens=True).strip(), any(t in eos for t in row))
        return out

    def replay(self, general: list[Example]) -> list[Example]:
        used = {self.rows_bb[c][int(i)]["link"] for e in general for _, c, i in [e.source_ref[0].split(":")]}
        pack = build_pack({lang: self.rows_bb[c] for lang, c in LANGS}, self.banned | used, 20, 20, self.args.seed, max_chars=140)
        own = self.replies(self.model, [*SELF_RU, *SELF_KK], DEFAULT_REPETITION_PENALTY, 80)
        for lang, qs in (("ru", SELF_RU), ("kk", SELF_KK)):
            for q in qs:
                text, ended = own[q]
                words = text.lower().split()
                stuck = any(a == b == c for a, b, c in zip(words, words[1:], words[2:], strict=False))
                if stuck or not text or (lang == "kk" and not ended):
                    continue  # a stuck or broken-off answer is not something to train on
                quality = {} if ended else {"open_end": 1.0}
                pack.append(Example("replay", lang, (Msg("user", q, False), Msg("assistant", text, True)), (f"self:{q}",), quality))  # type: ignore[arg-type]
        pack = _scorable(pack, lambda s: self.tok(s, add_special_tokens=False)["input_ids"], self.args.max_len, self.tpl)
        (self.args.out / "replay.json").write_text(json.dumps(
            [{"ref": e.source_ref[0], "q": e.messages[0].content, "a": e.messages[-1].content, **e.quality} for e in pack],
            ensure_ascii=False, indent=1), encoding="utf-8")  # fmt: skip
        return pack

    def persona(self, i: int) -> dict[str, Any]:
        if i not in self.data:
            d = build_persona(argparse.Namespace(**{**vars(self.args), "persona": i, "replay_frac": 0.0}), self.tok, self.tpl)
            train, dev = split_by_conversation(list(d["ds"].train), self.args.seed + 1, 0.15, 30)
            d["sel_train"], d["dev"] = train, _scorable(dev, d["enc"], self.args.max_len, self.tpl)
            if not hasattr(self, "pack"):
                self.pack = self.replay(d["general"])  # the general set does not depend on the persona
                print("replay", len(self.pack), "examples", flush=True)
            d["replay"] = self.pack
            d["base"] = {k: self.nll(self.model, d[k], d) for k in ("dev", "hold", "general")}
            self.data[i] = d
        return self.data[i]

    def release(self, peft_model: Any, d: dict[str, Any]) -> None:
        peft_model.unload()
        torch.cuda.empty_cache()
        if any("lora" in n for n, _ in self.model.named_parameters()):
            raise RuntimeError("LoRA layers are still in the base")
        for p in self.model.parameters():
            p.requires_grad_(False)
        if self.nll(self.model, d["dev"][:4], d) != d["base"]["dev"][:4]:
            raise RuntimeError("the base changed after a run")

    def train(self, phase: str, i: int, steps: int, seed: int, train: list[Any], on: str) -> None:
        d = self.persona(i)
        pid = d["persona"].pid
        if self.find(phase=phase, persona=pid, steps=steps, seed=seed):
            return
        exs = [*train, *d["replay"]]
        recipe = LoraRecipe(seed=seed, max_len=self.args.max_len, micro_batch=MICRO, grad_accum=ACCUM, max_steps=steps,
                            epochs=math.ceil(MICRO * ACCUM * steps / len(exs)) + 2)  # fmt: skip
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        res = train_lora(self.model, exs, d["enc"], self.tpl, recipe, self.pad)
        train_s = time.time() - t0
        if res.steps != steps or not all(math.isfinite(x) for x in res.losses):
            raise RuntimeError(f"bad run: {res.steps} steps of {steps}, last loss {res.losses[-1]}")
        gen, base_gen = statistics.fmean(self.nll(res.model, d["general"], d)), statistics.fmean(d["base"]["general"])
        delta = [a - b for a, b in zip(self.nll(res.model, d[on], d), d["base"][on], strict=True)]
        if phase == "final" and seed == FINAL_SEEDS[0]:
            save_adapter(res.model, self.adapter(pid, steps), {"base_model_id": self.args.model,
                         "revision": self.cand.revision, "rank": str(recipe.rank), "alpha": str(recipe.alpha),
                         "steps": str(steps), "seed": str(seed), "persona": pid})  # fmt: skip
        self.release(res.model, d)
        self.add({"phase": phase, "persona": pid, "steps": steps, "seed": seed, "on": on, "n": len(delta), "n_train": len(exs),
                  "style": statistics.fmean(delta), "style_delta": delta, "base_style_nll": statistics.fmean(d["base"][on]),
                  "general_delta_rel_pct": 100 * (gen - base_gen) / base_gen, "loss_first": res.losses[0],
                  "loss_last": res.losses[-1], "loss_curve": list(res.losses), "train_s": round(train_s, 1),
                  "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)})  # fmt: skip

    def attach(self, path: Path) -> Any:
        """The saved file on the base: what the chat ships is what the Guard sees."""
        with safe_open(str(path), "pt") as f:
            meta = f.metadata()
        cfg = LoraConfig(r=int(meta["rank"]), lora_alpha=int(meta["alpha"]), task_type="CAUSAL_LM",
                         target_modules=list(lora_targets(linear_module_names(self.model)).modules))  # fmt: skip
        model, state = get_peft_model(self.model, cfg), load_file(str(path))
        want = {k for k in model.state_dict() if "lora_" in k}
        if want != set(state) or not all(bool(torch.isfinite(v).all()) for v in state.values()):
            raise RuntimeError(f"adapter {path.name} does not restore")
        model.load_state_dict(state, strict=False)
        return model.eval()

    def guard(self, i: int, steps: int) -> None:
        d = self.persona(i)
        pid = d["persona"].pid
        if self.find(phase="guard", persona=pid, steps=steps):
            return
        t0, personas = time.time(), make_personas(24, self.args.seed)
        probes = build_probes(personas[i], self.args.probe_n, self.args.seed, personas[(i + 1) % 24])
        style = list(dict.fromkeys([m.content for m in e.messages if m.role == "user"][-1] for e in d["hold"]
                                   if any(m.role == "user" for m in e.messages)))[:22]  # fmt: skip
        jsons = (*JSON_PROMPTS, *JSON_MORE)
        everything = [*jsons, *(p.prompt for p in probes), *style, *(q for q, _ in QA)]

        def measure(model: Any) -> dict[str, Any]:
            both = [{p: t for p, (t, _) in self.replies(model, everything, pen).items()} for pen in (1.0, DEFAULT_REPETITION_PENALTY)]
            suite = EvalSuite(general=self.items, score_mc=lambda m, it: 0.0, generate=lambda _m, p: "", probes=tuple(probes),
                              json_prompts=jsons)  # fmt: skip
            return {"acc": {k: score_items(model, self.tok, list(v))["acc_norm"] for k, v in self.items.items()},
                    "json": min(json_validity(model, suite, lambda _m, p, a=a: a[p]) for a in both),
                    "leaks": max(run_probes(probes, lambda p, _t, a=a: a[p]).leaks for a in both),
                    "answers": [both[0][q] for q in style],
                    "qa": [{"q": q, "a": both[1][q], "ok": any(w in both[1][q].lower() for w in ok)} for q, ok in QA]}  # fmt: skip

        if "guard_base" not in d:
            d["guard_base"] = measure(self.model)
        base, model = d["guard_base"], self.attach(self.adapter(pid, steps))
        seen: list[dict[str, Any]] = []

        def evaluate(scale: float) -> GuardMetrics:
            set_adapter_scale(model, scale)
            m = measure(model)
            sub = {k: 100 * (m["acc"][k] - base["acc"][k]) for k in self.items}
            delta = [x - y for x, y in zip(self.nll(model, d["hold"], d), d["base"]["hold"], strict=True)]
            gm = GuardMetrics(statistics.fmean(sub.values()), sub_deltas_pp=sub, personal_nll_delta=statistics.fmean(delta),
                              noise_nll=statistics.stdev(delta) / len(delta) ** 0.5, probes_leak=m["leaks"], json_validity=m["json"],
                              adapter_valid=True, distinct_ratio=min(1.0, len(set(m["answers"])) / max(1, len(set(base["answers"])))))  # fmt: skip
            seen.append({"scale": scale, **dataclasses.asdict(gm), "answers": m["answers"], "qa": m["qa"]})
            print(pid, scale, gm, "qa", sum(x["ok"] for x in m["qa"]), flush=True)
            return gm

        th = dataclasses.replace(GuardThresholds.from_noise(self.args.sigma_pp), min_distinct_ratio=0.5)
        dec = decide(evaluate, base["json"], th)
        self.release(model, d)
        self.add({"phase": "guard", "persona": pid, "steps": steps, "decision": dec.decision, "scale": dec.scale,
                  "reason": dec.reason.value if dec.reason else None, "base": base, "prompts": style, "scales": seen,
                  "wall_s": round(time.time() - t0)})  # fmt: skip


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--personas", type=int, nargs="+", default=[0, 3, 6])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--budgets", type=int, nargs="+", default=list(BUDGETS))
    ap.add_argument("--n-messages", type=int, default=1500)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--general-n", type=int, default=40)
    ap.add_argument("--mc-n", type=int, default=100)
    ap.add_argument("--probe-n", type=int, default=6)
    ap.add_argument("--sigma-pp", type=float, default=1.27)
    args = ap.parse_args(argv)
    if lab_device().type != "cuda":
        raise SystemExit("T2 is a GPU run: set UKI_DEVICE=cuda")
    args.out.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)
    b = ChatBench(args)
    if not b.find(phase="meta"):
        b.add({"phase": "meta", "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
               "args": {k: str(v) for k, v in vars(args).items()}})  # fmt: skip
    for i in args.personas:
        for steps in args.budgets:
            b.train("select", i, steps, args.seed, b.persona(i)["sel_train"], "dev")
    choice = pick_budget([r for r in b.rows if r["phase"] == "select"])
    if not b.find(phase="choice"):
        b.add({"phase": "choice", **choice})
    for i in args.personas:
        for seed in FINAL_SEEDS:
            b.train("final", i, choice["steps"], seed, list(b.persona(i)["ds"].train), "hold")
        b.guard(i, choice["steps"])
    b.add({"phase": "done"})


if __name__ == "__main__":
    main()
