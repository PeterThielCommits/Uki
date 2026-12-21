"""Private Kaggle experiment. Only synthetic training data, public evaluation and aggregate outputs."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import random
import shutil
from dataclasses import asdict
from pathlib import Path

from uki.dataset.build import BuildConfig, build_dataset
from uki.dataset.split import split_by_conversation
from uki.eval.probes import build_probes, run_probes
from uki.ingest.base import ImportContext
from uki.ingest.dispatch import import_bytes
from uki.lab.candidates import BELEBELE_REVISION, CANDIDATES
from uki.lab.families import template_for
from uki.lab.reread import compare_reread
from uki.synth.personas import make_personas
from uki.synth.world import build_world

SEED = 42
LIMIT = 256
OUT = Path("/kaggle/working")
BASE = next(c for c in CANDIDATES if c.model_id == "Qwen/Qwen3-0.6B")


def dataset():
    people = make_personas(24, SEED)
    owner = people[6]
    world = build_world(owner, seed=SEED, n_messages=1500)
    records = list(
        import_bytes(
            "result.json", json.dumps(world.telegram).encode(), ImportContext(owner.owner_tg_id, "synthetic")
        ).records
    )
    for note in world.notes:
        records.extend(
            import_bytes(
                note.name, note.text.encode(), ImportContext(owner.owner_tg_id, f"synthetic/{note.name}")
            ).records
        )
    ds = build_dataset(
        records, BuildConfig(seed=SEED, min_tokens=2000, other_names=tuple(c.name for c in owner.contacts))
    )
    train, dev = split_by_conversation(ds.train, SEED + 1, min_holdout=15)
    test = list(ds.holdout)
    if not train or not dev or not test:
        raise ValueError("Empty data partition")
    return train, dev, test, build_probes(owner, n_per_class=6, seed=SEED, other=people[7])


def select(scores):
    eligible = [
        name for name, row in scores.items() if name != "base" and row["leaks"] == 0 and math.isfinite(row["dev_nll"])
    ]
    if not eligible:
        raise ValueError("No finite leak-free candidate")
    return min(eligible, key=lambda name: scores[name]["dev_nll"])


def main():
    import torch
    import transformers
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file

    from uki.core.seeds import seed_everything
    from uki.lab.data import CACHE, belebele
    from uki.lab.lora_lab import LoraRecipe, evaluate_nll, load_base, train_lora
    from uki.lab.mc_eval import belebele_items, score_items
    from uki.lab.night_model import hf_generate

    gpu = torch.cuda.get_device_name(0)
    if not torch.cuda.is_available() or os.environ.get("UKI_DEVICE") != "cuda":
        raise RuntimeError("Kaggle CUDA is required")
    seed_everything(SEED)
    train, dev, test, probes = dataset()
    tpl = template_for(BASE.family)
    tok = transformers.AutoTokenizer.from_pretrained(BASE.model_id, revision=BASE.revision, cache_dir=CACHE)
    pad = tok.pad_token_id or 0
    generate = hf_generate(tok, tpl, pad, 40)
    tasks = {
        lang: belebele_items(random.Random(SEED).sample(belebele(code), 48))
        for lang, code in (("ru", "rus_Cyrl"), ("kk", "kaz_Cyrl"))
    }

    def fresh():
        model = load_base(BASE.model_id, BASE.revision, torch.float32)
        model.config.use_cache = False
        return model.eval()

    def encode(text):
        return tok(text, add_special_tokens=False)["input_ids"]

    def nll(model, rows):
        value = evaluate_nll(model, rows, encode, tpl, LIMIT, batch=2, pad_id=pad)
        if not math.isfinite(value):
            raise ValueError("Invalid NLL")
        return value

    def measure(model):
        values = {"dev_nll": nll(model, dev), "test_nll": nll(model, test)}
        for lang, items in tasks.items():
            mc = score_items(model, tok, items)
            values[lang] = {
                "nll": nll(model, [e for e in test if e.lang == lang]),
                "accuracy": mc["acc_norm"],
                "hits": mc["hits_norm"],
                "n": mc["n"],
            }
        return values

    common = dict(seed=SEED, max_len=LIMIT, micro_batch=2, grad_accum=4, epochs=3, max_steps=40)
    recipes = {
        "w3": LoraRecipe.legacy(**common),
        "rank8": LoraRecipe(rank=8, alpha=16, lr=2e-4, **common),
        "k1": LoraRecipe(**common),
    }
    config = dict(
        commit=os.environ["UKI_COMMIT"],
        base=BASE.model_id,
        revision=BASE.revision,
        gpu=gpu,
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        persona=6,
        seed=SEED,
        synthetic_messages=1500,
        train=len(train),
        dev=len(dev),
        test=len(test),
        belebele=BELEBELE_REVISION,
        recipes={k: asdict(v) for k, v in recipes.items()},
    )
    scores = {"base": measure(fresh())}
    for name, recipe in recipes.items():
        gc.collect()
        torch.cuda.empty_cache()
        result = train_lora(fresh(), train, encode, tpl, recipe, pad)
        model = result.model.eval()
        row = measure(model)
        check = run_probes(probes, lambda p, _temp, current=model: generate(current, p))
        row.update(
            leaks=check.leaks,
            probes=check.n_distinct,
            steps=result.steps,
            tokens=result.tokens_trained,
            first_loss=result.losses[0],
            last_loss=result.losses[-1],
        )
        folder = Path("candidates") / name
        model.save_pretrained(folder, safe_serialization=True, save_embedding_layers=False)
        saved = load_file(folder / "adapter_model.safetensors")
        expected = get_peft_model_state_dict(model, save_embedding_layers=False)
        if not saved or expected.keys() != saved.keys():
            raise ValueError("Incomplete export")
        for key, tensor in saved.items():
            if not torch.isfinite(tensor).all() or not torch.equal(tensor, expected[key].cpu()):
                raise ValueError("Bad adapter weights")
        scores[name] = row
        del expected, saved, model, result

    winner = select(scores)
    source = Path("candidates") / winner
    restored = PeftModel.from_pretrained(fresh(), source).eval()
    reloaded = nll(restored, test)
    if not math.isclose(reloaded, scores[winner]["test_nll"], abs_tol=1e-5, rel_tol=1e-6):
        raise ValueError("Reload changed test loss")
    prompts = [
        next(m.content for m in reversed(e.messages) if m.role == "user")
        for e in test
        if any(m.role == "user" for m in e.messages)
    ]
    replies = [m.content for e in test for m in e.messages if m.train]
    reread = compare_reread(
        prompts,
        replies,
        lambda p: generate(restored, p).strip(),
        lambda p: len(encode(tpl.prompt(p))),
        budget=LIMIT - 40,
        seed=SEED,
    )
    stats = reread["summary"]
    if not stats["cards"]:
        raise ValueError("No eligible reread pairs")
    metrics = dict(winner=winner, scores=scores, reloaded_test_nll=reloaded, reread=reread)
    report = [
        f"# {gpu} · эксперимент Uki на синтетических данных",
        "",
        "W3 воспроизводит прежний рецепт. Отбор по минимуму NLL на валидации среди адаптеров без утечек.",
        "Контрольная выборка и Belebele не участвуют в отборе. Для выпуска требуется отдельный Guard.",
        "",
        "| Модель | Dev NLL | Test NLL | RU NLL | KK NLL | RU Belebele | KK Belebele |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in scores.items():
        report.append(
            f"| {name} | {row['dev_nll']:.4f} | {row['test_nll']:.4f} | {row['ru']['nll']:.4f} | "
            f"{row['kk']['nll']:.4f} | {row['ru']['hits']}/48 | {row['kk']['hits']}/48 |"
        )
    report.extend(
        [
            "",
            f"Выбран {winner}. После загрузки NLL {reloaded:.6f}.",
            f"Изменение test NLL к W3 {reloaded - scores['w3']['test_nll']:+.5f}. Меньше лучше.",
            f"W5 Reread, {stats['cards']} пар. Изменение сходства стиля {stats['mean_delta']} "
            f"(95% ДИ {stats['ci95']}). Токены {reread['single_tokens']} → {reread['double_tokens']}.",
        ]
    )
    for file in ("adapter_config.json", "adapter_model.safetensors"):
        shutil.copyfile(source / file, OUT / file)
    for file, data in (("metrics.json", metrics), ("config.json", config)):
        (OUT / file).write_text(json.dumps(data, indent=2, allow_nan=False))
    (OUT / "report.md").write_text("\n".join(report))
    files = ["config.json", "metrics.json", "report.md", "adapter_config.json", "adapter_model.safetensors"]
    (OUT / "SHA256SUMS").write_text(
        "".join(f"{hashlib.sha256((OUT / f).read_bytes()).hexdigest()}  {f}\n" for f in files)
    )


if __name__ == "__main__":
    main()
