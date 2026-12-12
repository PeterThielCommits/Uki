"""M2c · [REAL DATA] language of a real Kazakh class chat (WhatsApp export) — counts only, never text (ADR-0033).

The export goes through the production WhatsApp importer. No owner is named: the bench measures language, not style,
so every message is "other" and the importer reports E_OWNER_UNKNOWN by design (ADR-0027: the owner is never guessed).

Measured:
1. langid over every message (primary and script), the share of messages with Kazakh letters;
2. how the chat types Kazakh і without Kazakh letters: ы or и, on a fixed list of common і-words;
3. accuracy on hand-labelled samples (R39): messages that the M2 detector called Russian although they carry no Kazakh
   letters. Labels live OUTSIDE the repository as `sha256(text) <TAB> k|r|o` (k — has a Kazakh word, r — Russian
   only, o — no language: names, mentions, links), one file per sample; this bench only reads them.
4. PII detector hits by type (counts).

Privacy (I-2): the report holds counts and file hashes only — no message, name, phone or label text.
Usage: python benchmarks/m2_real_chat.py --seed 42 --export /path/chat.zip --labels /path/frozen_seed1.tsv [...]
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import re
import statistics
from pathlib import Path
from typing import Any

from uki.eval.stats import wilson
from uki.ingest.base import ImportContext
from uki.ingest.dispatch import import_bytes
from uki.lab.runio import write_run
from uki.lang.langid import detect_one
from uki.pii.detect import SECRET_TYPES, detect_spans

KK_LETTERS = frozenset("әғқңөұүһіӘҒҚҢӨҰҮҺІ")
_FOLD = str.maketrans("әғқңөұүһ", "агкноуух")
I_WORDS = ("сенің", "енді", "бітті", "біз", "кім", "бір", "келдім", "жібер", "бүгін", "менің", "сіз", "білмеймін",
           "кеттім", "кейін", "ертеңгі", "бірге", "кірдім", "сізге")  # fmt: skip
_NO_OWNER = "\x00no-owner\x00"  # matches no display name or phone: nobody is the owner


def i_forms(texts: list[str]) -> dict[str, int]:
    """Occurrences of the і-words typed without Kazakh letters, with і as ы and as и."""
    plain = collections.Counter(w for t in texts if not KK_LETTERS & set(t) for w in re.findall(r"[а-яё]+", t.lower()))
    y = sum(plain[w.translate(_FOLD).replace("і", "ы")] for w in I_WORDS)
    i = sum(plain[w.translate(_FOLD).replace("і", "и")] for w in I_WORDS)
    return {"as_y": y, "as_i": i}


def labelled(texts: list[str], path: Path) -> dict[str, Any]:
    by_hash = {hashlib.sha256(t.encode()).hexdigest(): t for t in texts}
    rows = [line.split("\t") for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    missing = sum(h not in by_hash for h, _ in rows)
    got: dict[str, collections.Counter[str]] = {
        "k": collections.Counter(),
        "r": collections.Counter(),
        "o": collections.Counter(),
    }
    for h, lab in rows:
        if h in by_hash:
            got[lab.strip()][detect_one(by_hash[h]).primary] += 1
    nk, nr = sum(got["k"].values()), sum(got["r"].values())
    kk_hit, ru_kept = got["k"]["kk"], got["r"]["ru"]
    return {"n": len(rows), "missing": missing, "labels": {k: sum(v.values()) for k, v in got.items()},
            "detected_by_label": {k: dict(v) for k, v in got.items()},
            "kk_recall": round(kk_hit / nk, 4) if nk else None, "kk_recall_ci95": list(wilson(kk_hit, nk)) if nk else None,
            "ru_kept": f"{ru_kept}/{nr}"}  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42, help="unused: the bench is deterministic; kept for `uki bench`")
    ap.add_argument("--export", type=Path, required=True, help="WhatsApp export .zip or .txt, outside the repository")
    ap.add_argument("--labels", type=Path, action="append", default=[], help="frozen sample: sha256 <TAB> k|r|o")
    args = ap.parse_args()
    data = args.export.read_bytes()
    res = import_bytes(args.export.name, data, ImportContext(None, "wa:real-chat", owner_names=(_NO_OWNER,)))
    texts = [r.text for r in res.records]
    if not texts:
        raise SystemExit(f"no messages imported: {[i.code.name for i in res.issues]}")
    det = [detect_one(t) for t in texts]
    lens = sorted(len(t) for t in texts)
    pii = collections.Counter(s.type for t in texts for s in detect_spans(t))
    forms = i_forms(texts)
    metrics: dict[str, Any] = {
        "export_sha256": hashlib.sha256(data).hexdigest(), "messages": len(texts),
        "authors": len({r.author for r in res.records}), "issues": sorted({i.code.name for i in res.issues}),
        "len_median": statistics.median(lens), "len_p90": lens[int(0.9 * len(lens))],
        "with_kk_letters": round(sum(bool(KK_LETTERS & set(t)) for t in texts) / len(texts), 4),
        "primary": dict(collections.Counter(d.primary for d in det)), "script": dict(collections.Counter(d.script for d in det)),
        "i_typed": forms | {"share_y": round(forms["as_y"] / max(1, forms["as_y"] + forms["as_i"]), 4)},
        "pii_spans": dict(pii), "pii_secret_class": sum(v for k, v in pii.items() if k in SECRET_TYPES),
        "samples": {p.name: labelled(texts, p) | {"file_sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in args.labels},
    }  # fmt: skip
    md = [f"[REAL DATA] WhatsApp class chat, {metrics['messages']} messages, {metrics['authors']} authors; counts only.", "",
          f"- langid primary: {metrics['primary']}; script: {metrics['script']}",
          f"- messages with Kazakh letters: {metrics['with_kk_letters']:.3f}",
          f"- Kazakh і typed without Kazakh letters: ы {forms['as_y']}, и {forms['as_i']} (share ы {metrics['i_typed']['share_y']:.3f})",
          f"- PII spans: {metrics['pii_spans']} (secret-class {metrics['pii_secret_class']})", ""]  # fmt: skip
    for name, s in metrics["samples"].items():
        md.append(f"- sample {name}: n={s['n']} labels={s['labels']}, Kazakh detected as kk {s['kk_recall']} "
                  f"[{s['kk_recall_ci95'][0]:.3f}; {s['kk_recall_ci95'][1]:.3f}], Russian kept {s['ru_kept']}, "
                  f"detected by label {s['detected_by_label']}")  # fmt: skip
    cfg = {"suite": "m2_real_chat", "export_sha256": metrics["export_sha256"],
           "labels": sorted(s["file_sha256"] for s in metrics["samples"].values())}  # fmt: skip
    print(write_run(cfg, metrics, "\n".join(md)))  # noqa: T201


if __name__ == "__main__":
    main()
