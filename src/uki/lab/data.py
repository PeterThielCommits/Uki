"""Public eval data (lab-only, network allowed here; never shipped to devices)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

from uki.lab.candidates import BELEBELE_REVISION

CACHE = Path(".cache/hf")


def belebele(lang: str) -> list[dict[str, Any]]:
    path = hf_hub_download(
        "facebook/belebele", f"data/{lang}.jsonl", repo_type="dataset", revision=BELEBELE_REVISION, cache_dir=CACHE
    )
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


KAZRAG = (
    "Tim2190/kaz-rag-search-benchmark",
    "4d39ef3bae3f330efa56eea6b4ec70df835544bf",
)  # CC-BY-SA-4.0, eval only (ADR-0031)


def kaz_rag() -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, str]]:
    """Kaz-RAG-Search-Benchmark (BEIR): 8 370 Kazakh Wikipedia passages, 300 native Kazakh questions in three
    categories (natural / inflected / vocabulary-gap), one relevant passage per question. Eval only, never trained on."""

    def get(name: str) -> Path:
        return Path(hf_hub_download(KAZRAG[0], name, repo_type="dataset", revision=KAZRAG[1], cache_dir=CACHE))

    corpus = [json.loads(x) for x in get("corpus.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    queries = [json.loads(x) for x in get("queries.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    qrels = {}
    for line in get("qrels/test.tsv").read_text(encoding="utf-8").splitlines()[1:]:
        qid, cid, score = line.split("\t")
        if int(score) > 0:
            qrels[qid] = cid
    return corpus, queries, qrels


KAZMMLU = ("MBZUAI/KazMMLU", "567b9e3fea223afc7d7ea98f7255c4c5b140f91a")  # CC-BY-NC-4.0: evaluation only, never trained on


def kazmmlu(lang: str) -> tuple[list[dict[str, str]], dict[str, list[dict[str, str]]]]:
    """KazMMLU exam questions of one language: (test rows, dev rows by subset). `kk` = subsets "(... in kaz)", `ru` = "(... in rus)".
    Every test row carries its `Subset` so the few-shot examples come from the same subject's dev file (K2-PREREG, 3B)."""
    import csv

    from huggingface_hub import HfApi

    marker = {"kk": "in kaz)", "ru": "in rus)"}[lang]
    files = HfApi().list_repo_files(KAZMMLU[0], repo_type="dataset", revision=KAZMMLU[1])
    test: list[dict[str, str]] = []
    dev: dict[str, list[dict[str, str]]] = {}
    for f in sorted(files):
        if marker not in f or not f.endswith((".csv",)):
            continue
        subset, split = f.rsplit("/", 1)[0], f.rsplit("/", 1)[1].removesuffix(".csv")
        path = hf_hub_download(KAZMMLU[0], f, repo_type="dataset", revision=KAZMMLU[1], cache_dir=CACHE)
        rows = list(csv.DictReader(Path(path).read_text(encoding="utf-8-sig").splitlines()))
        if split == "test":
            test += [{**r, "Subset": subset} for r in rows]
        elif split == "dev":
            dev[subset] = [{**r, "Subset": subset} for r in rows]
    if not test:
        raise ValueError(f"no KazMMLU test rows for {lang!r}")
    return test, dev
