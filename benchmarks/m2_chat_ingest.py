"""M2 · messenger chat import: Telegram and WhatsApp exports of the same synthetic conversations, side by side.

For every persona the Telegram export (uki.synth.world) is also rendered as a WhatsApp export in four phone formats
(uki.synth.whatsapp). Measured per format, against the generator's ground truth:
  text_exact   share of kept messages whose text comes back byte-identical (after storage normalization)
  role_acc     share whose author role (owner / other) is right
  ts_exact     share whose timestamp is exactly what the export format can carry (Android: minutes, iOS: seconds)
  noise_drop   share of system / media / deleted lines that did NOT become records
  parity_tg    share of personas whose (text, role) sequence equals the Telegram import's
  msgs_per_s   parse throughput on this machine (wall clock, median of 3)
plus the style-example yield of each messenger and the cost of the one ambiguity WhatsApp cannot resolve: two
participants shown under the same name (`--collisions`: personas whose contacts share a name with the owner or each
other, rendered with the raw names). Chat profiles (uki.dataset.chat_stats) are aggregates only.
Usage: python benchmarks/m2_chat_ingest.py --seed 42 --personas 24 --n-messages 600
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from typing import Any

from uki.dataset.chat_stats import profiles
from uki.dataset.style import style_examples
from uki.eval.stats import wilson
from uki.ingest.base import ImportContext
from uki.ingest.dispatch import import_bytes
from uki.ingest.limits import Limits
from uki.ingest.whatsapp import parse_whatsapp_text
from uki.lab.runio import write_run
from uki.lang.normalize import normalize_text
from uki.synth.personas import make_personas
from uki.synth.whatsapp import FORMATS, render
from uki.synth.world import build_world


def _ratio(ok: int, n: int) -> dict[str, Any]:
    return {"ok": ok, "n": n, "rate": ok / n if n else None, "ci95": list(wilson(ok, n)) if n else None}


def _timed(fn: Any, reps: int = 3) -> tuple[Any, float]:
    times, out = [], None
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)
    return out, statistics.median(times)


def main(argv: list[str] | None = None) -> None:  # noqa: PLR0915
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--personas", type=int, default=24)
    ap.add_argument("--n-messages", type=int, default=600)
    args = ap.parse_args(argv)
    personas = make_personas(n=args.personas, seed=args.seed)
    acc: dict[str, dict[str, int]] = {f: dict.fromkeys(("n", "text", "role", "ts", "noise", "noise_n", "parity", "persons", "msgs"), 0) for f in FORMATS}  # fmt: skip
    speed: dict[str, list[float]] = {f: [] for f in (*FORMATS, "telegram")}
    style_yield: dict[str, int] = {"telegram": 0, **dict.fromkeys(FORMATS, 0)}
    collisions = {"personas": 0, "messages": 0, "role_errors": 0, "owner_msgs_inflated": 0}
    all_records: list[Any] = []
    lim = Limits()
    for p in personas:
        w = build_world(p, seed=args.seed, n_messages=args.n_messages)
        blob = json.dumps(w.telegram, ensure_ascii=False).encode()
        tg_res, tg_t = _timed(
            lambda blob=blob, p=p: import_bytes("result.json", blob, ImportContext(p.owner_tg_id, "tg"))
        )
        tg = list(tg_res.records)
        speed["telegram"].append(len(tg) / tg_t)
        style_yield["telegram"] += len(style_examples(tg))
        all_records += tg
        tg_seq = [(r.text, r.author.role) for r in tg]
        ctx = ImportContext(None, "wa", (p.owner_name,))
        for fmt in FORMATS:
            ex = render(w.telegram, p, fmt, seed=args.seed)
            (res, st), t = _timed(lambda ex=ex, ctx=ctx: parse_whatsapp_text(ex.text, ctx, lim))
            recs = list(res.records)
            exp = ex.expected
            a = acc[fmt]
            a["persons"] += 1
            a["msgs"] += len(recs)
            a["n"] += len(exp)
            if len(recs) == len(exp):
                a["text"] += sum(r.text == normalize_text(e.text) for r, e in zip(recs, exp, strict=True))
                a["role"] += sum((r.author.role == "user") == e.owner for r, e in zip(recs, exp, strict=True))
                a["ts"] += sum(r.ts == e.ts for r, e in zip(recs, exp, strict=True))
            a["noise_n"] += ex.noise_lines
            a["noise"] += st.system + st.media + st.deleted
            a["parity"] += [(r.text, r.author.role) for r in recs] == tg_seq
            speed[fmt].append(len(recs) / t)
            style_yield[fmt] += len(style_examples(recs))
            if fmt == "android_ru":
                all_records += recs
        names = [c.name for c in p.contacts]
        if p.owner_name in names or len(set(names)) < len(names):
            ex = render(w.telegram, p, "android_ru", seed=args.seed, raw_names=True)
            res, _ = parse_whatsapp_text(ex.text, ctx, lim)
            collisions["personas"] += 1
            collisions["messages"] += len(ex.expected)
            collisions["role_errors"] += sum(
                (r.author.role == "user") != e.owner for r, e in zip(res.records, ex.expected, strict=True)
            )
            collisions["owner_msgs_inflated"] += sum(r.author.role == "user" for r in res.records) - sum(
                e.owner for e in ex.expected
            )
    per_format = {
        f: {"personas": a["persons"], "messages": a["n"], "text_exact": _ratio(a["text"], a["n"]), "role_acc": _ratio(a["role"], a["n"]),
            "ts_exact": _ratio(a["ts"], a["n"]), "noise_drop": _ratio(a["noise"], a["noise_n"]), "parity_tg": _ratio(a["parity"], a["persons"]),
            "msgs_per_s_median": statistics.median(speed[f]), "style_examples": style_yield[f]}
        for f, a in acc.items()
    }  # fmt: skip
    prof = {k: v.to_dict() for k, v in profiles(all_records).items()}
    metrics = {
        "personas": len(personas), "n_messages_per_persona": args.n_messages, "per_format": per_format,
        "telegram": {"messages": sum(1 for r in all_records if r.source.type == "telegram"), "msgs_per_s_median": statistics.median(speed["telegram"]),
                     "style_examples": style_yield["telegram"]},
        "name_collisions": {**collisions, "role_error_rate": collisions["role_errors"] / collisions["messages"] if collisions["messages"] else None},
        "profiles": prof,
    }  # fmt: skip
    rows = [
        "| format | messages | text exact | role acc | ts exact | noise dropped | parity with TG | msgs/s | style ex. |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for f, m in per_format.items():
        rows.append(f"| {f} | {m['messages']} | {m['text_exact']['rate']:.4f} | {m['role_acc']['rate']:.4f} | {m['ts_exact']['rate']:.4f} | "
                    f"{m['noise_drop']['rate']:.4f} | {m['parity_tg']['ok']}/{m['parity_tg']['n']} | {m['msgs_per_s_median']:.0f} | {m['style_examples']} |")  # fmt: skip
    t = metrics["telegram"]
    rows.append(
        f"| telegram (reference) | {t['messages']} | — | — | — | — | — | {t['msgs_per_s_median']:.0f} | {t['style_examples']} |"
    )
    nc = metrics["name_collisions"]
    rows += ["", f"- name collisions (raw names, android_ru): {nc['personas']} personas, {nc['messages']} messages, role errors {nc['role_errors']} "
             f"(rate {nc['role_error_rate']:.4f}), owner messages inflated by {nc['owner_msgs_inflated']}" if nc["messages"] else "- name collisions: none in this sample"]  # fmt: skip
    print(write_run({"suite": "m2/chat_ingest", **vars(args)}, metrics, "\n".join(rows)))  # noqa: T201


if __name__ == "__main__":
    main()
