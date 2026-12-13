"""K1 · build the open-licence Kazakh corpus for continued LoRA pre-training (ADR-0037). Needs network, no torch.

Reads only sources whose licence and provenance are on record (docs/ml/SOURCES.md S-38..S-43), keeps usable Kazakh
prose (`uki.lab.kk_corpus`), and writes jsonl files to `.cache/kk/` (git-ignored: ODC-BY / CC-BY-SA text is not
redistributed from this repository). The run report holds counts, hashes and the reject histogram, never the texts.

Usage: python benchmarks/k1_kk_corpus.py --seed 42 --kk-chars 1500000
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem, hf_hub_download

from uki.lab.data import CACHE, belebele, kaz_rag
from uki.lab.kk_corpus import Quality, ShingleIndex, abai_split, clean_text, doc_hash, passages, reject_reason
from uki.lab.runio import write_run

FINEWEB = ("HuggingFaceFW/fineweb-2", "af9c13333eb981300149d5ca60a8e9d659b276b9")  # ODC-BY
WIKI = ("wikimedia/wikipedia", "b04c8d1ceb2f5cd4588862100d08de323dccfbaa")  # CC-BY-SA-3.0 + GFDL, eval only
ABAI = ("yeshpanovrustem/abai", "82071293cf6955329e2c7b8d886b37ce6900ff64")  # the author died in 1904: public domain
OUT = Path(".cache/kk")
KK_SHARDS = ("data/kaz_Cyrl/train/000_00000.parquet", "data/kaz_Cyrl/train/001_00000.parquet")
RU_SHARDS = ("data/rus_Cyrl/train/000_00000.parquet",)
EVAL_GROUPS = {KK_SHARDS[0]: range(2000, 2060), RU_SHARDS[0]: range(900, 960)}  # never read for training
EVAL_CHARS = 600  # one eval passage, about 250 Qwen3 tokens of Kazakh
DOC_CAP = 8000


def _rows(fs: HfFileSystem, repo: str, rev: str, path: str, groups: range, cols: list[str]) -> Any:
    with fs.open(f"datasets/{repo}@{rev}/{path}", "rb") as f:
        pf = pq.ParquetFile(f)
        for g in groups:
            if g >= pf.metadata.num_row_groups:
                return
            yield from pf.read_row_group(g, columns=cols).to_pylist()


def _doc(text: str) -> str:
    text = clean_text(text)
    if len(text) <= DOC_CAP:
        return text
    return passages(text, DOC_CAP, min_chars=1)[0]  # the first whole-sentence chunk of a long page


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _write(name: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / name
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    chars = sum(len(r["text"]) for r in rows)
    return {"file": name, "rows": len(rows), "chars": chars, "sha256": _sha(p)}


def _native_eval_texts() -> list[str]:
    """ENT, Constitution, Dastur, KazMMLU-kk (ADR-0038): a corpus for training must not contain them either."""
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    from k3_kk_native_eval import load_all

    from uki.lab.kk_eval import texts_for_barrier

    sets, _ = load_all()
    return [t for items in sets.values() for t in texts_for_barrier(items)]


def _eval_passages(fs: HfFileSystem, repo: tuple[str, str], path: str, groups: range, n: int, q: Quality,
                   seen: set[str], index: ShingleIndex) -> list[dict[str, Any]]:  # fmt: skip
    out: list[dict[str, Any]] = []
    for r in _rows(fs, *repo, path, groups, ["text", "id"]):
        doc = _doc(r["text"])
        if reject_reason(doc, q) or doc_hash(doc) in seen:
            continue
        ps = passages(doc, EVAL_CHARS, min_chars=300)
        if not ps:
            continue
        seen.add(doc_hash(doc))
        out.append({"text": ps[0], "src": f"{repo[0]}:{r['id']}"})
        index.add(ps[0])
        if len(out) == n:
            break
    return out


def main() -> None:
    global OUT  # noqa: PLW0603 - one output folder per process, set once from --out
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--kk-chars", type=int, default=1_500_000)
    ap.add_argument("--ru-chars", type=int, default=300_000)
    ap.add_argument("--eval-n", type=int, default=150)
    ap.add_argument("--out", default=str(OUT), help="output folder; a large corpus belongs in its own (.cache/kk_v2)")
    ap.add_argument("--no-native-barrier", action="store_true",
                    help="leave ENT/KazMMLU/Constitution/Dastur out of the leak barrier: only to rebuild corpus v1")  # fmt: skip
    args = ap.parse_args()
    OUT = Path(args.out)
    fs = HfFileSystem()
    q_kk = Quality()
    q_ru = Quality(min_kk_special=0.0)
    reject: Counter[str] = Counter()
    files: dict[str, Any] = {}

    # 1. everything the evaluation reads goes into the leak barrier first
    index = ShingleIndex()
    for code in ("kaz_Cyrl", "rus_Cyrl"):
        for r in belebele(code):
            index.add(r["flores_passage"])
            index.add(r["question"])
    corpus, queries, _ = kaz_rag()
    for c in corpus:
        index.add(c.get("text", ""))
    for qy in queries:
        index.add(qy.get("text", ""))
    native = 0
    if not args.no_native_barrier:
        for t in _native_eval_texts():
            index.add(t)
            native += 1
    base_shingles = len(index)

    # 2. Abai (public domain, original Kazakh only: the Russian translations have their own translators)
    csv_path = hf_hub_download(ABAI[0], "abai_verses.csv", repo_type="dataset", revision=ABAI[1], cache_dir=CACHE)
    with open(csv_path, encoding="utf-8", newline="") as f:
        # the file lists a poem once per Russian translation (359 rows, 176 poems) and spells line breaks as a literal \n
        by_hash = {doc_hash(t): t for t in (clean_text(r["kk_text"].replace("\\n", "\n")) for r in csv.DictReader(f))}
    poems = sorted(t for t in by_hash.values() if len(t) >= 120)
    abai_train, abai_test = abai_split(poems, args.seed)
    for p in abai_test:
        index.add(p)
    files["eval_abai"] = _write("eval_abai.jsonl", [{"text": p, "src": "abai"} for p in abai_test])
    files["train_abai"] = _write("train_abai.jsonl", [{"text": p, "src": "abai"} for p in abai_train])

    # 3. held-out evaluation text (never trained on): Kazakh Wikipedia, Kazakh web, Russian web
    seen: set[str] = set()
    wiki = _eval_passages(fs, WIKI, "20231101.kk/train-00000-of-00001.parquet", range(120, 239), args.eval_n, q_kk, seen, index)  # fmt: skip
    web_path = "data/kaz_Cyrl/train/000_00000.parquet"
    web = _eval_passages(fs, FINEWEB, web_path, range(2000, 2060), args.eval_n, q_kk, seen, index)
    ru = _eval_passages(fs, FINEWEB, "data/rus_Cyrl/train/000_00000.parquet", range(900, 960), args.eval_n, q_ru, seen, index)  # fmt: skip
    files["eval_wiki_kk"] = _write("eval_wiki_kk.jsonl", wiki)
    files["eval_web_kk"] = _write("eval_web_kk.jsonl", web)
    files["eval_web_ru"] = _write("eval_web_ru.jsonl", ru)

    # 4. training text: FineWeb-2 (ODC-BY), documents disjoint from every eval document and 6-gram; written as read,
    #    so a corpus of billions of tokens never sits in memory; the eval row groups are never read for training
    def stream(shards: tuple[str, ...]) -> Any:
        cols = ["text", "id", "language_score", "minhash_cluster_size"]
        for path in shards:
            skip = EVAL_GROUPS.get(path, range(0))
            for start, stop in ((0, skip.start or 0), (skip.stop, 10**7)) if skip else ((0, 10**7),):
                yield from _rows(fs, *FINEWEB, path, range(start, stop), cols)

    def collect(name: str, shards: tuple[str, ...], q: Quality, target: int, kk: bool) -> dict[str, Any]:
        OUT.mkdir(parents=True, exist_ok=True)
        p = OUT / name
        rows = total = 0
        with p.open("w", encoding="utf-8") as f:
            for r in stream(shards):
                if total >= target:
                    break
                if r["language_score"] < 0.95 or (r["minhash_cluster_size"] or 1) > 3:
                    reject["fineweb_filter"] += 1
                    continue
                doc = _doc(r["text"])
                why = reject_reason(doc, q)
                if why is None and not kk and sum(c in "әғқңөұүһӘҒҚҢӨҰҮҺ" for c in doc) / max(len(doc), 1) > 0.002:
                    why = "kazakh_in_ru"
                if why is None and doc_hash(doc) in seen:
                    why = "dup"
                if why is None and index.hits(doc):
                    why = "eval_overlap"
                if why:
                    reject[f"{'kk' if kk else 'ru'}:{why}"] += 1
                    continue
                seen.add(doc_hash(doc))
                f.write(json.dumps({"text": doc, "src": f"fineweb-2:{r['id']}"}, ensure_ascii=False) + "\n")
                rows += 1
                total += len(doc)
        if total < target:
            print(f"warning: {name} has {total} of {target} chars: the shards ran out", flush=True)  # noqa: T201
        return {"file": name, "rows": rows, "chars": total, "sha256": _sha(p)}

    files["train_kk"] = collect("train_kk.jsonl", KK_SHARDS, q_kk, args.kk_chars, True)
    files["train_ru"] = collect("train_ru.jsonl", RU_SHARDS, q_ru, args.ru_chars, False)

    sources = {
        "train_kk": {"id": FINEWEB[0], "rev": FINEWEB[1], "config": "kaz_Cyrl", "license": "ODC-BY"},
        "train_ru": {"id": FINEWEB[0], "rev": FINEWEB[1], "config": "rus_Cyrl", "license": "ODC-BY"},
        "train_abai": {"id": ABAI[0], "rev": ABAI[1], "license": "public domain (author d. 1904)"},
        "eval_wiki_kk": {"id": WIKI[0], "rev": WIKI[1], "config": "20231101.kk", "license": "CC-BY-SA-3.0 + GFDL, eval only"},
        "eval_web_kk": {"id": FINEWEB[0], "rev": FINEWEB[1], "license": "ODC-BY"},
        "eval_abai": {"id": ABAI[0], "rev": ABAI[1], "license": "public domain (author d. 1904)"},
    }  # fmt: skip
    cfg = {"seed": args.seed, "kk_chars": args.kk_chars, "ru_chars": args.ru_chars, "eval_n": args.eval_n,
           "quality": q_kk.__dict__, "shingle_n": 6, "eval_chars": EVAL_CHARS,
           "native_barrier": not args.no_native_barrier, "out": str(OUT)}  # fmt: skip
    metrics = {"files": files, "sources": sources, "reject": dict(sorted(reject.items())),
               "native_eval_texts_in_barrier": native, "leak_index_shingles_before_eval_text": base_shingles, "leak_index_shingles": len(index),
               "abai_poems": {"train": len(abai_train), "test": len(abai_test)}}  # fmt: skip
    lines = ["| file | rows | chars | sha256 |", "|---|---:|---:|---|"]
    lines += [f"| {v['file']} | {v['rows']} | {v['chars']} | `{v['sha256'][:16]}` |" for v in files.values()]
    lines += ["", "Rejected (count by reason):", ""] + [f"- {k}: {v}" for k, v in sorted(reject.items())]
    run = write_run(cfg, metrics, "\n".join(lines) + "\n")
    (OUT / "manifest.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"corpus written to {OUT}; report {run}")  # noqa: T201


if __name__ == "__main__":
    main()
