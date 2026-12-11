"""WhatsApp group-chat export -> anonymised analysis report + private fine-tuning datasets.

Public outputs (safe for git: aggregates only, speakers are S01.., no names, numbers or message text):
  docs/ml/REPORTS/WA-chat-analysis.md, docs/ml/REPORTS/WA-chat-analysis/aggregates.json, docs/img/wa_chat.png
Private outputs (data/private/wa/, git-ignored, never committed): style/corpus datasets in the repo's
training_example.v1 format and a ChatML copy for TRL / axolotl / Unsloth.

Usage:
  python benchmarks/wa_chat_analysis.py --export chat.zip --owner "<display name as exported>" [--contacts DIR]
The owner is never guessed: without --owner only the analysis and the all-speakers corpus are produced.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import statistics
import sys
import zipfile
from collections import Counter
from dataclasses import replace
from pathlib import Path, PurePosixPath
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from uki.core.errors import UkiError  # noqa: E402
from uki.core.types import Record  # noqa: E402
from uki.dataset.build import BuildConfig, approx_tokens, build_dataset  # noqa: E402
from uki.ingest.base import ImportContext, short_hash  # noqa: E402
from uki.ingest.text import decode  # noqa: E402
from uki.ingest.whatsapp import parse_whatsapp, scan  # noqa: E402
from uki.pii.scrub import ScrubContext, scrub  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, AQUA, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"
_PHONE_NAME = re.compile(r"^\+?[\d\s\-()]{7,}$")
_TITLE_WORDS = {"апай", "апайым", "ағай", "мұғалім", "мугалим", "сынып", "сыныбы", "англ", "нов", "ном", "химия",
                "медбике", "учитель", "teacher", "you"}  # fmt: skip
_TITLED = re.compile(r"\b([А-ЯӘҒҚҢӨҰҮІҺA-Z][а-яәғқңөұүһіa-z]{2,20})\s+(?:апай|ағай|мұғалім|апайым)\b")
_WORD = re.compile(r"[^\W\d_]{3,}")
_NAME_CAP_RATIO = 0.8
_EMOJI = re.compile("[\U0001f300-\U0001faff☀-➿⬀-⯿]")
_URL = re.compile(r"https?://\S+")
_DIGITS = re.compile(r"(?<![\w.])\+?\d[\d\s\-()]{7,}\d(?![\w])")
_MAX_ZIP_ENTRY = 64 * 1024 * 1024


def read_export(path: Path) -> tuple[str, list[str]]:
    """Chat text plus the display names found in bundled .vcf cards (names only; numbers are dropped)."""
    if path.suffix.lower() != ".zip":
        return decode(path.read_bytes()), []
    text, names = "", []
    with zipfile.ZipFile(path) as z:
        for info in z.infolist():
            name = PurePosixPath(info.filename)
            if info.is_dir() or ".." in name.parts or info.file_size > _MAX_ZIP_ENTRY:
                continue
            data = z.read(info)
            if name.suffix.lower() == ".txt" and not text:
                text = decode(data)
            elif name.suffix.lower() == ".vcf":
                names += [m.strip() for m in re.findall(r"^FN:(.+)$", decode(data), re.M)]
    return text, names


def _name_tokens(names: list[str]) -> list[str]:
    out: set[str] = set()
    for n in names:
        if _PHONE_NAME.match(n.strip()) or not re.fullmatch(r"[^\W\d_]+(?:[ .\-][^\W\d_]+)*[\d\s]*", n.strip()):
            continue  # a number or a nickname with symbols: nothing to hide as a *name*
        words = re.findall(r"[^\W\d_]{3,}", n)
        out.update(w for w in words if w.casefold() not in _TITLE_WORDS)
        if len(words) > 1:
            out.add(" ".join(w for w in words if w.casefold() not in _TITLE_WORDS))
    return sorted(x for x in out if x)


def known_names(authors: list[str], contacts: list[str], texts: list[str]) -> tuple[list[str], dict[str, int]]:
    """Display names + saved contacts + `<Name> апай/ағай` mined from the text itself (people nobody saved).
    A mined word counts as a name only when it is almost always written with a capital: "Жақсы апай" / "Рахмет апай"
    are greetings and thanks (their lowercase form is everywhere), "Айымторы апай" is a person."""
    words = Counter(w.casefold() for t in texts for w in _WORD.findall(t))
    capped = Counter(w.casefold() for t in texts for w in _WORD.findall(t) if w[0].isupper())
    mined = Counter(m.group(1) for t in texts for m in _TITLED.finditer(t))
    people = {w for w in mined if capped[w.casefold()] / max(1, words[w.casefold()]) >= _NAME_CAP_RATIO}
    names = {*_name_tokens(authors), *_name_tokens(contacts), *people}
    return sorted(names), {"from_authors": len(_name_tokens(authors)), "from_contacts": len(_name_tokens(contacts)),
                           "mined_candidates": len(mined), "mined_kept": len(people)}  # fmt: skip


def sweep_numbers(text: str) -> str:
    """Safety net on top of the PII detector: a bare 9+ digit run (a phone typed without "+7"/"8") becomes [PHONE]."""
    return _DIGITS.sub(lambda m: "[PHONE]" if sum(c.isdigit() for c in m.group()) >= 9 else m.group(), text)


def gini(xs: list[int]) -> float:
    xs = sorted(xs)
    n, tot = len(xs), sum(xs)
    return 0.0 if not n or not tot else (2 * sum((i + 1) * x for i, x in enumerate(xs)) / (n * tot)) - (n + 1) / n


def pct(xs: list[float], q: float) -> float:
    s = sorted(xs)
    return float(s[min(len(s) - 1, int(q * len(s)))]) if s else 0.0


def _ts(r: Record) -> dt.datetime:
    return dt.datetime.fromisoformat(r.ts)


def analyse(recs: list[Record], census: dict[str, int], names: list[str]) -> dict[str, Any]:
    ts = [_ts(r) for r in recs]
    days = {t.date() for t in ts}
    span = (max(ts) - min(ts)).days + 1
    by_author = Counter(r.author.id_hash for r in recs)
    ranked = [c for _, c in by_author.most_common()]
    total = len(recs)
    words = [len(r.text.split()) for r in recs]
    chars = [len(r.text) for r in recs]
    lang = Counter(r.lang.primary for r in recs)
    script = Counter(r.lang.script for r in recs)
    by_year_lang: dict[str, Counter[str]] = {}
    for r, t in zip(recs, ts, strict=True):
        by_year_lang.setdefault(str(t.year), Counter())[r.lang.primary] += 1
    norm = Counter(re.sub(r"\W+", " ", r.text.casefold()).strip() for r in recs)
    dup_msgs = sum(c for c in norm.values() if c > 1)
    # sessions: same rule as dataset/style.py (gap > 6 h), bursts: gap > 15 min
    order = sorted(range(total), key=lambda i: ts[i])
    sessions, bursts, lat = [], [], []
    s_len = b_len = 0
    for k, i in enumerate(order):
        gap = (ts[i] - ts[order[k - 1]]).total_seconds() if k else 1e9
        if gap > 6 * 3600:
            sessions.append(s_len)
            s_len = 0
        if gap > 900:
            bursts.append(b_len)
            b_len = 0
        s_len += 1
        b_len += 1
        if k and gap <= 3600 and recs[i].author.id_hash != recs[order[k - 1]].author.id_hash:
            lat.append(gap)
    sessions, bursts = [x for x in sessions + [s_len] if x], [x for x in bursts + [b_len] if x]
    pii: Counter[str] = Counter()
    msgs_with_pii = 0
    ctx = ScrubContext("other", known_other_names=tuple(names), salt=b"analysis-only")
    for r in recs:
        res = scrub(r.text, ctx)
        pii.update(res.counts)
        msgs_with_pii += int(bool(res.counts))
    return {
        "census": census,
        "messages": total,
        "days_span": span,
        "active_days": len(days),
        "first": min(ts).date().isoformat(),
        "last": max(ts).date().isoformat(),
        "msgs_per_active_day": round(total / len(days), 1),
        "authors": {
            "count": len(by_author),
            "ge50": sum(c >= 50 for c in ranked),
            "ge10": sum(c >= 10 for c in ranked),
            "top1_share": round(ranked[0] / total, 3),
            "top5_share": round(sum(ranked[:5]) / total, 3),
            "top10_share": round(sum(ranked[:10]) / total, 3),
            "gini": round(gini(ranked), 3),
            "ranked_counts": ranked,
        },
        "hour": [sum(t.hour == h for t in ts) for h in range(24)],
        "weekday": [sum(t.weekday() == d for t in ts) for d in range(7)],
        "month": dict(sorted(Counter(t.strftime("%Y-%m") for t in ts).items())),
        "lang": dict(lang),
        "script": dict(script),
        "lang_by_year": {y: dict(c) for y, c in sorted(by_year_lang.items())},
        "length": {
            "words_median": statistics.median(words),
            "words_p90": pct(words, 0.9),
            "words_p99": pct(words, 0.99),
            "chars_median": statistics.median(chars),
            "chars_p90": pct(chars, 0.9),
            "chars_max": max(chars),
            "le2_words": round(sum(w <= 2 for w in words) / total, 3),
            "ge20_words": round(sum(w >= 20 for w in words) / total, 3),
            "ge20_top1_share": round(
                sum(
                    1
                    for r, w in zip(recs, words, strict=True)
                    if w >= 20 and r.author.id_hash == by_author.most_common(1)[0][0]
                )
                / max(1, sum(w >= 20 for w in words)),
                3,
            ),
            "ge50_words": round(sum(w >= 50 for w in words) / total, 3),
            "multiline": round(sum("\n" in r.text for r in recs) / total, 3),
            "emoji": round(sum(bool(_EMOJI.search(r.text)) for r in recs) / total, 3),
            "question": round(sum("?" in r.text for r in recs) / total, 3),
            "link": round(sum(bool(_URL.search(r.text)) for r in recs) / total, 3),
        },
        "structure": {
            "sessions_6h": len(sessions),
            "session_median": statistics.median(sessions),
            "session_p90": pct(sessions, 0.9),
            "bursts_15m": len(bursts),
            "burst_median": statistics.median(bursts),
            "burst_p90": pct(bursts, 0.9),
            "reply_latency_median_s": statistics.median(lat) if lat else 0,
            "reply_latency_p90_s": pct(lat, 0.9),
        },
        "duplicates": {
            "messages_in_repeated_text": dup_msgs,
            "share": round(dup_msgs / total, 3),
            "distinct": len(norm),
        },
        "pii": {"by_type": dict(pii), "messages_with_pii": msgs_with_pii, "share": round(msgs_with_pii / total, 3)},
        "known_names": len(names),
    }


def figure(a: dict[str, Any], out: Path) -> None:
    plt.rcParams.update({"axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.grid": True, "grid.color": GRID,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 11})  # fmt: skip
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.4))
    months = list(a["month"])
    ax[0].bar(range(len(months)), list(a["month"].values()), color=BLUE, width=0.7)
    ax[0].set_xticks(range(0, len(months), 3), [m[2:] for m in months[::3]], rotation=60, fontsize=7)
    ax[0].set_title("Сообщений по месяцам")
    ax[1].bar(range(24), a["hour"], color=BLUE, width=0.7)
    ax[1].set_title("По часам суток")
    ax[1].set_xticks(range(0, 24, 3))
    lg = a["lang"]
    tot = sum(lg.values())
    labels = [
        ("kk", "казахский", BLUE),
        ("ru", "русский", ORANGE),
        ("mixed", "смешанный", AQUA),
        ("other", "прочее", "#9c9c9c"),
    ]
    left = 0.0
    for k, name, col in labels:
        w = lg.get(k, 0) / tot
        ax[2].barh([0], [w], left=left, color=col, edgecolor="white", linewidth=2, label=f"{name} {w:.0%}")
        left += w
    ax[2].set_yticks([])
    ax[2].set_xlim(0, 1)
    ax[2].set_title("Язык сообщений")
    ax[2].legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=8)
    rc = a["authors"]["ranked_counts"]
    ax[3].bar(range(min(30, len(rc))), rc[:30], color=BLUE, width=0.7)
    ax[3].set_title("Вклад авторов (S01–S30)")
    ax[3].set_xticks([0, 9, 19, 29], ["S01", "S10", "S20", "S30"])
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)


def to_chatml(ex: dict[str, Any]) -> dict[str, Any]:
    """Alternating roles (consecutive same-role turns merged), loss on the last assistant turn only."""
    turns: list[dict[str, str]] = []
    for m in ex["messages"]:
        if turns and turns[-1]["role"] == m["role"]:
            turns[-1]["content"] += "\n" + m["content"]
        else:
            turns.append({"role": m["role"], "content": m["content"]})
    return {"messages": turns}


def build(recs: list[Record], owner_hash: str | None, names: list[str], min_tokens: int, seed: int) -> dict[str, Any]:
    from uki.core.types import Author

    if owner_hash is None:
        return {}
    rerole = [
        replace(r, author=Author("user" if r.author.id_hash == owner_hash else "other", r.author.id_hash)) for r in recs
    ]
    cfg = BuildConfig(seed=seed, min_tokens=min_tokens, other_names=tuple(names))
    try:
        res = build_dataset(rerole, cfg)
    except UkiError as e:
        return {"error": e.code.value, "detail": dict(e.details) if hasattr(e, "details") else {}}
    return {"result": res}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", type=Path, required=True)
    ap.add_argument("--owner", default=None, help="display name of the dataset owner, exactly as exported")
    ap.add_argument("--source-label", default="school group chat")
    ap.add_argument(
        "--corpus-min-msgs",
        type=int,
        default=100,
        help="speakers with at least this many messages join the group corpus",
    )
    ap.add_argument("--min-tokens", type=int, default=0, help="N_min gate; 0 = build below the gate and report it")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--private-dir", type=Path, default=ROOT / "data" / "private" / "wa")
    ap.add_argument("--report", type=Path, default=ROOT / "docs" / "ml" / "REPORTS" / "WA-chat-analysis.md")
    ap.add_argument("--no-report", action="store_true")
    args = ap.parse_args()

    text, contacts = read_export(args.export)
    msgs, census = scan(text)
    uri = f"whatsapp:{short_hash('src', text[:2000])}"
    res = parse_whatsapp(text, ImportContext(owner_id=args.owner, source_uri=uri))
    recs = [replace(r, text=sweep_numbers(r.text)) for r in res.records]
    authors = sorted({m.author for m in msgs})
    names, name_src = known_names(authors, contacts, [r.text for r in recs])
    a = analyse(recs, {**census, "records": len(recs)}, names)
    a["name_sources"] = name_src

    # authors ranked S01.. by volume; hash -> label is kept in memory only
    ranked = [h for h, _ in Counter(r.author.id_hash for r in recs).most_common()]
    label = {h: f"S{i + 1:02d}" for i, h in enumerate(ranked)}
    owner_hash = None
    if args.owner:
        owner_hash = next((r.author.id_hash for r in recs if r.author.role == "user"), None)
        if owner_hash is None:
            print("owner not found among authors", file=sys.stderr)
            return 2
        a["owner"] = {"label": label[owner_hash], "messages": sum(r.author.id_hash == owner_hash for r in recs)}

    args.private_dir.mkdir(parents=True, exist_ok=True)
    built: dict[str, Any] = {"style": build(recs, owner_hash, names, args.min_tokens, args.seed)}
    # group corpus: every sufficiently active speaker becomes the target in turn (register / code-switching coverage)
    corpus: dict[str, Any] = {}
    speakers = [h for h in ranked if a["authors"]["ranked_counts"][ranked.index(h)] >= args.corpus_min_msgs]
    pool_train: dict[str, Any] = {}
    pool_hold: dict[str, Any] = {}
    funnel_total: Counter[str] = Counter()
    for h in speakers:
        b = build(recs, h, names, 0, args.seed)
        if "result" not in b:
            continue
        r = b["result"]
        funnel_total.update({k: v for k, v in r.manifest["funnel"].items() if k != "input_records"})
        pool_train.update({e.id: e for e in r.train})
        pool_hold.update({e.id: e for e in r.holdout})
    hold_ids = set(pool_hold)
    corpus_train = [e for i, e in pool_train.items() if i not in hold_ids]  # an example never sits on both sides
    corpus_hold = list(pool_hold.values())
    corpus = {"speakers": len(speakers), "train": len(corpus_train), "holdout": len(corpus_hold),
              "target_tokens": sum(approx_tokens(m.content) for e in corpus_train for m in e.messages if m.train),
              "funnel": dict(funnel_total)}  # fmt: skip

    def dump(name: str, exs: list[Any]) -> None:
        with (args.private_dir / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for e in exs:
                f.write(json.dumps(e.to_dict(), ensure_ascii=False) + "\n")
        with (args.private_dir / f"{name}.chatml.jsonl").open("w", encoding="utf-8") as f:
            for e in exs:
                f.write(json.dumps(to_chatml(e.to_dict()), ensure_ascii=False) + "\n")

    if "result" in built["style"]:
        r = built["style"]["result"]
        dump("style_train", list(r.train))
        dump("style_holdout", list(r.holdout))
        a["style"] = {"train": len(r.train), "holdout": len(r.holdout), "target_tokens": r.manifest["train_target_tokens"],
                      "by_lang": r.manifest["train_by_lang"], "funnel": r.manifest["funnel"],
                      "pii_removed": dict(r.pii.by_type), "dropped_dense_secrets": r.pii.dropped_examples,
                      "train_sha256": r.manifest["train_sha256"]}  # fmt: skip
    elif built["style"]:
        a["style"] = built["style"]
    dump("corpus_train", corpus_train)
    dump("corpus_holdout", corpus_hold)
    a["corpus"] = corpus
    (args.private_dir / "manifest.json").write_text(json.dumps({"seed": args.seed, "style": a.get("style"), "corpus": corpus},
                                                               ensure_ascii=False, indent=1), encoding="utf-8")  # fmt: skip

    if not args.no_report:
        figure(a, ROOT / "docs" / "img" / "wa_chat.png")
        agg = args.report.with_suffix("") / "aggregates.json"
        agg.parent.mkdir(parents=True, exist_ok=True)
        agg.write_text(json.dumps(a, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        args.report.write_text(render(a, args.source_label), encoding="utf-8")
    print(json.dumps({k: a.get(k) for k in ("messages", "style", "corpus")}, ensure_ascii=False, default=str)[:1500])
    return 0


def render(a: dict[str, Any], label: str) -> str:
    from wa_report import render_report  # noqa: PLC0415  (sibling module, text only)

    return render_report(a, label)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.exit(main())
