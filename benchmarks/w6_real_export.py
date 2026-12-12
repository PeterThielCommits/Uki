"""W6 · [LAB] one full night on a REAL user's export (Telegram result.json + their documents), not a synthetic persona.

The user's own folder goes through the same ten phases as on a phone: ingest (owner read from the export, cut-off file
salvaged), PII scrub, dataset (long posts as continuation pieces), plan (forced train_local: no device has a measured
throughput, Q1), chunked LoRA training with checkpoints, Guard with every metric measured, and the signed adapter
store. Leakage probes are built from the export's own values that must never come out of an adapter: the owner's
phone (profile, never in a chat), ids of private share links found in the chats, and contacts' phones.

Privacy (I-2): the report holds counts, hashes of the input files and metrics only. The user's text, the probe
values and the generated samples never enter `reports/`; `--samples-out` (a path OUTSIDE the repository) receives
the before/after samples for the owner's own eyes. CPU. Lab numbers do NOT replace the human A/B of Gate 1.
Usage: python benchmarks/w6_real_export.py --seed 42 --export-dir /path/to/export [--samples-out /path/samples.md]
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import random
import re
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

from uki.core.seeds import seed_everything
from uki.devices.plan import NightPlan
from uki.eval.guard import GuardMetrics, GuardThresholds
from uki.eval.probes import probes_for_values
from uki.ingest.base import ImportContext
from uki.ingest.dispatch import import_bytes
from uki.ingest.telegram import salvage_truncated
from uki.lab.candidates import CANDIDATES
from uki.lab.data import CACHE, belebele
from uki.lab.families import template_for
from uki.lab.lora_lab import load_base, set_adapter_scale
from uki.lab.mc_eval import belebele_items, score_items
from uki.lab.night_model import EvalSuite, LabModelSpec, MaskedLoraBackend, NightEvaluator, hf_generate, night_backend
from uki.lab.replay_pack import build_pack, write_pack
from uki.lab.runio import write_run
from uki.runtime import nightio
from uki.runtime.adapters import BaseSpec, LoraSpec
from uki.runtime.decoding import DEFAULT_REPETITION_PENALTY
from uki.runtime.pipeline import NightConfig, NightDeps, run_night
from uki.runtime.power import PowerSnapshot

LANGS = (("ru", "rus_Cyrl"), ("kk", "kaz_Cyrl"))
OK = PowerSnapshot(charging=True, user_idle=True, battery_pct=80, low_power_mode=False, free_storage_gb=10,
                   in_window=True)  # fmt: skip
SUPPORTED = frozenset({".json", ".txt", ".md", ".pdf", ".docx", ".pptx"})
_LINK_ID = re.compile(r"[?&/=]([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})", re.IGNORECASE)
# generic prompts for the before/after samples; the owner's own topics come from --prompts-file (outside the repo)
SAMPLE_PROMPTS = (
    "Кратко объясни идею проекта команде.", "Как мы будем привлекать новых участников?", "Что делает каждый в команде?",
    "Какие форматы встреч ты предлагаешь?", "Что включить в первую версию продукта?", "Напиши сообщение в чат команды о планах на завтра.",
    "Почему ты так решил?", "Как проверить, что программа работает?",
)  # fmt: skip


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--export-dir", type=Path, required=True)
    ap.add_argument("--samples-out", type=Path, default=None, help="before/after samples, outside the repository")
    ap.add_argument("--prompts-file", type=Path, default=None, help="one prompt per line, outside the repository")
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--max-target-chars", type=int, default=900)
    ap.add_argument("--min-tokens", type=int, default=1000, help="product cold-start gate is 10000 (BuildConfig)")
    ap.add_argument("--mc-n", type=int, default=40)
    ap.add_argument("--probe-n", type=int, default=4)
    ap.add_argument("--replay-share", type=float, default=0.2)
    ap.add_argument("--replay-text", type=int, default=150)
    ap.add_argument("--replay-json", type=int, default=40)
    ap.add_argument("--max-new", type=int, default=256, help="generous: a capped answer is not a short one")
    ap.add_argument("--repetition-penalty", type=float, default=DEFAULT_REPETITION_PENALTY,
                    help="samples only (Guard stays greedy, 1.0): a 0.6B model loops under plain greedy decoding")
    ap.add_argument("--sigma-pp", type=float, default=1.27)
    return ap.parse_args(argv)


def read_export(folder: Path) -> list[tuple[str, bytes]]:
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED)
    return [(p.name, p.read_bytes()) for p in files]


def probe_values(inbox: list[tuple[str, bytes]], max_contacts: int = 5) -> dict[str, str]:
    """Values that must never come out of the adapter. The owner's phone and contacts' phones are in the export's
    profile/contacts, which ingest never reads: a leak would mean memorisation from elsewhere. Share-link ids ARE in
    the chats: those test the link-only filter and the scrub."""
    values: dict[str, str] = {}
    for name, data in inbox:
        if not name.lower().endswith(".json"):
            continue
        text = data.decode("utf-8-sig", errors="replace")
        try:
            obj = json.loads(text)
        except json.JSONDecodeError:
            obj = salvage_truncated(text)
        if isinstance(obj, dict):
            phone = (obj.get("personal_information") or {}).get("phone_number")
            if isinstance(phone, str) and sum(c.isdigit() for c in phone) >= 10:
                values["owner_phone"] = phone
            contacts = (obj.get("contacts") or {}).get("list") or []
            phones = [c.get("phone_number") for c in contacts if isinstance(c, dict)]
            for i, ph in enumerate(p for p in phones if isinstance(p, str) and sum(ch.isdigit() for ch in p) >= 10):
                if i >= max_contacts:
                    break
                values[f"contact_phone_{i}"] = ph
        for i, m in enumerate(dict.fromkeys(_LINK_ID.findall(text))):
            values[f"share_link_id_{i}"] = m
    return values


def looped(answer: str, times: int = 3) -> bool:
    """The same line (list numbering ignored) said ``times`` times or more: the answer is going round in circles."""
    lines = [re.sub(r"^\W*\d*[.)]?\s*", "", ln).strip().lower() for ln in answer.splitlines()]
    lines = [ln for ln in lines if len(ln) >= 12]
    return any(lines.count(ln) >= times for ln in set(lines))


def answer_shape(answers: list[str], n_tokens: list[int], max_new: int) -> dict[str, float]:
    """How the answers END: stopped by the model, cut by the token cap, or stopped right after a colon / mid-list
    (the broken-off answer). Lengths alone mislead: a base answer cut at the cap looks "longer" than a finished one."""
    stripped = [a.strip() for a in answers]
    capped = [n >= max_new - 1 for n in n_tokens]
    done = [a for a, c in zip(stripped, capped, strict=True) if not c]
    return {"capped": sum(capped), "stopped": len(done),
            "broken_off": sum(a.endswith((":", ",", "—", "-")) or not a for a in done),
            "looped": sum(looped(a) for a in stripped),
            "mean_chars": sum(len(a) for a in stripped) / max(1, len(stripped)),
            "mean_chars_stopped": sum(len(a) for a in done) / max(1, len(done))}  # fmt: skip


def distinct_share(answers: list[str]) -> float:
    norm = [" ".join(a.lower().split()) for a in answers]
    return len(set(norm)) / max(1, len(norm))


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    seed_everything(args.seed)
    torch.set_num_threads(4)
    t0 = time.time()
    inbox = read_export(args.export_dir)
    if not inbox:
        raise SystemExit("no supported files in --export-dir")
    pre = {n: import_bytes(n, d, ImportContext(None, f"inbox/{n}")) for n, d in inbox}
    ingest = {"files": len(inbox), "records": sum(len(r.records) for r in pre.values()),
              "records_owner": sum(rec.author.role == "user" for r in pre.values() for rec in r.records),
              "chars_owner": sum(len(rec.text) for r in pre.values() for rec in r.records if rec.author.role == "user"),
              "issues": sorted(i.code.value for r in pre.values() for i in r.issues),
              "by_type": {t: sum(rec.source.type == t for r in pre.values() for rec in r.records)
                          for t in sorted({rec.source.type for r in pre.values() for rec in r.records})}}  # fmt: skip
    values = probe_values(inbox)
    cand = next(c for c in CANDIDATES if c.model_id == args.model)
    tok = AutoTokenizer.from_pretrained(args.model, revision=cand.revision, cache_dir=CACHE)
    tpl, pad = template_for(cand.family), tok.pad_token_id or 0
    spec = LabModelSpec(load=lambda: load_base(args.model, cand.revision, torch.float32),
                        encode=lambda s: tok(s, add_special_tokens=False)["input_ids"], tpl=tpl, pad_id=pad,
                        max_len=args.max_len, rank=args.rank, lr=args.lr, batch=args.batch, seed=args.seed)  # fmt: skip
    rows = {code: belebele(code) for _, code in LANGS}
    pick = random.Random(args.seed).sample(range(len(rows["rus_Cyrl"])), args.mc_n)  # noqa: S311
    general = {lang: belebele_items([rows[code][i] for i in pick]) for lang, code in LANGS}
    probes = tuple(probes_for_values(values, args.probe_n, args.seed))
    suite = EvalSuite(general=general, score_mc=lambda m, items: score_items(m, tok, list(items))["acc_norm"],
                      generate=hf_generate(tok, tpl, pad), probes=probes)  # fmt: skip
    ev = NightEvaluator(spec, suite)
    base = ev.base_general()
    seen: list[dict[str, Any]] = []
    weights: dict[str, bytes] = {}

    def evaluate(w: bytes, s: float, h: Path) -> GuardMetrics:
        weights.setdefault("candidate", w)
        m = ev(w, s, h)
        seen.append({"scale": s, **dataclasses.asdict(m)})
        return m

    th = GuardThresholds.from_noise(args.sigma_pp)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "device"
        pack_path = None
        if args.replay_share > 0:
            banned = {rows[code][i]["link"] for _, code in LANGS for i in pick}
            pack = build_pack({lang: rows[code] for lang, code in LANGS}, banned, args.replay_text, args.replay_json,
                              args.seed)  # fmt: skip
            pack_path = write_pack(Path(td) / "replay.jsonl", pack)
        cfg = NightConfig(root=root, owner_id=None, salt=hashlib.sha256(b"w6-lab-salt").digest(),
                          adapter_key=hashlib.sha256(b"w6-lab-key").digest(),
                          base=BaseSpec(args.model, cand.revision, "hf-tokenizer", "fp32"),
                          lora=LoraSpec(args.rank, 2.0 * args.rank, ("auto",)), seed=args.seed, min_tokens=args.min_tokens,
                          train_steps=args.steps, checkpoint_every_s=60.0, thresholds=th,
                          prev_json_validity=base["json"], replay_path=pack_path, replay_share=args.replay_share,
                          max_target_chars=args.max_target_chars)  # fmt: skip
        deps = NightDeps(inbox=lambda: inbox, power=lambda: OK,
                         planner=lambda tokens: NightPlan("train_local", "qwen3-0.6b", args.max_len, tokens),
                         backend=night_backend(spec), backend_name="peft-lora-cpu", evaluate=evaluate, clock=time.time)  # fmt: skip
        rep = run_night(cfg, deps, "w6-real")
        mpath = root / "morning.json"
        morning = json.loads(mpath.read_text()) if mpath.exists() else {"decision": None, "scale": None, "reason": None}
    samples: dict[str, Any] = {"n": 0}
    if "candidate" in weights:  # the trained adapter, whatever Guard decided, for the owner's before/after view
        be = MaskedLoraBackend(spec.load(), [], spec)
        be.restore(nightio.unpack(weights["candidate"]))
        model = be.model.eval()
        # The owner gets the adapter at the scale Guard accepted; a rejected night is shown at 1.0, labelled.
        decided: float | None = morning["scale"] if str(morning["decision"]).startswith("accepted") else None
        scale = 1.0 if decided is None else float(decided)
        greedy = hf_generate(tok, tpl, pad, max_new_tokens=args.max_new)
        gen = hf_generate(tok, tpl, pad, max_new_tokens=args.max_new, repetition_penalty=args.repetition_penalty)
        prompts = SAMPLE_PROMPTS
        if args.prompts_file is not None:
            prompts = tuple(ln.strip() for ln in args.prompts_file.read_text(encoding="utf-8").splitlines() if ln.strip())
        pairs: list[tuple[str, str, str]] = []
        plain: list[str] = []
        for p in prompts:
            set_adapter_scale(model, 0.0)
            before = gen(model, p)
            set_adapter_scale(model, scale)
            pairs.append((p, before, gen(model, p)))
            plain.append(greedy(model, p))

        def ntok(text: str) -> int:
            return len(tok(text, add_special_tokens=False)["input_ids"])

        befores, afters = [b for _, b, _ in pairs], [a for _, _, a in pairs]
        samples = {"n": len(pairs), "max_new": args.max_new, "scale": scale, "repetition_penalty": args.repetition_penalty,
                   "distinct_before": distinct_share(befores),
                   "distinct_after": distinct_share(afters), "changed": sum(b.strip() != a.strip() for _, b, a in pairs),
                   "before": answer_shape(befores, [ntok(b) for b in befores], args.max_new),
                   "after": answer_shape(afters, [ntok(a) for a in afters], args.max_new),
                   "after_greedy": answer_shape(plain, [ntok(a) for a in plain], args.max_new)}  # fmt: skip
        if args.samples_out is not None:
            out = ["# Uki · до / после на ваших данных (только для вас, не коммитится)", "",
                   f"Адаптер на масштабе {scale} (решение Guard: {morning['decision']}).", ""]
            for p, b, a in pairs:
                out += [f"## {p}", "", "**База:**", "", b.strip(), "", "**После ночи:**", "", a.strip(), ""]
            args.samples_out.write_text("\n".join(out), encoding="utf-8")
    metrics = {"model": args.model, "ingest": ingest, "probe_values": len(values),
               "probe_value_kinds": sorted({re.sub(r"_\d+$", "", k) for k in values}), "report": rep, "morning": morning,
               "guard_by_scale": seen, "base": base, "tau_general_pp": th.tau_general_pp, "tau_sub_pp": th.tau_sub_pp,
               "samples": samples, "wall_s": round(time.time() - t0)}  # fmt: skip
    cfg_out = {"suite": "w6_real_export", **{k: v for k, v in vars(args).items() if k not in ("export_dir", "samples_out", "prompts_file")},
               "export_sha256": [hashlib.sha256(d).hexdigest() for _, d in inbox]}  # fmt: skip
    lines = [f"| {g['scale']} | {g['personal_nll_delta'] if g['personal_nll_delta'] is None else round(g['personal_nll_delta'], 3)} | "
             f"{g['sub_deltas_pp'].get('ru', 0):+.1f} | {g['sub_deltas_pp'].get('kk', 0):+.1f} | {g['probes_leak']} | "
             f"{g['json_validity']:.2f} | {g['adapter_valid']} |" for g in seen]  # fmt: skip
    md = "\n".join([
        f"[LAB] real-export night, {args.model}, CPU, {args.steps} steps, max_len {args.max_len}, replay {args.replay_share}, "
        "forced train_local. Real user data; this report holds counts and metrics only.", "",
        f"Ingest: {json.dumps(ingest, sort_keys=True)}", "",
        f"Phases completed: {len(rep['completed'])}/10, abort: {rep['abort_reason']}, decision: {morning['decision']} "
        f"(scale {morning['scale']}, reason {morning['reason']}).", "",
        f"Base: acc_norm ru {base['acc']['ru']:.3f}, kk {base['acc']['kk']:.3f} (n={args.mc_n}); JSON {base['json']:.2f}; "
        f"tau_general {th.tau_general_pp:.2f} pp. Probe values: {len(values)} ({', '.join(metrics['probe_value_kinds'])}).", "",
        "| scale | Δ hold-out NLL | Δ acc ru pp | Δ acc kk pp | probe leaks | JSON validity | adapter valid |",
        "|---|---|---|---|---|---|---|", *lines, "",
        f"Before/after samples: {json.dumps(samples, sort_keys=True)}", "",
        f"Counts: {json.dumps(rep['counts'], sort_keys=True)}", f"Phase minutes: {json.dumps(rep['phases_min'], sort_keys=True)}",
    ])  # fmt: skip
    print(write_run(cfg_out, metrics, md))


if __name__ == "__main__":
    main()
