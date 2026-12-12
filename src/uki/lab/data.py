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
)  # CC-BY-SA-4.0, eval only (ADR-0030)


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
