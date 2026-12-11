"""[LAB] Replay pack for the night (ADR-0023): general text and answer-format examples, never the Guard's eval data.

On a phone the pack ships with the app; here it is built from Belebele (CC-BY-SA 4.0) and a handful of templated
JSON-format items. Two leak barriers: (1) no Belebele passage whose `link` is in the Guard's MC set is used, in ANY
language (Belebele is parallel: the Kazakh row of a Russian eval passage is the same text); (2) no JSON item repeats a
Guard JSON prompt. Texts the night's PII gate would stop on are left out. The pack is a jsonl of `training_example` rows, read by the night through `NightConfig.replay_path`.
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from uki.dataset.types import Example, Msg
from uki.lab.night_model import JSON_PROMPTS
from uki.pii.detect import detect_spans
from uki.runtime import nightio

CONTINUE = {"ru": "Продолжи текст.", "kk": "Мәтінді жалғастыр."}
_JSON_KEYS = (("ru", "Ответь только JSON с ключом \"{k}\": {q}"), ("kk", "Тек JSON қайтар, кілті \"{k}\": {q}"))


def _json_items(n: int, rng: random.Random) -> list[Example]:
    out = []
    for i in range(n):
        lang, tpl = _JSON_KEYS[i % 2]
        a, b = rng.randint(5, 60), rng.randint(5, 60)
        q = f"сколько будет {a} плюс {b}?" if lang == "ru" else f"{a} қосу {b} неше?"
        prompt = tpl.format(k="result", q=q)
        out.append(Example("replay", lang, (Msg("user", prompt, False), Msg("assistant", f'{{"result": {a + b}}}', True)),
                           (f"json:{i}",)))  # fmt: skip
    return [e for e in out if e.messages[0].content not in JSON_PROMPTS]


def build_pack(rows_by_lang: Mapping[str, Sequence[Mapping[str, Any]]], exclude_links: Iterable[str], n_text: int,
               n_json: int, seed: int, max_chars: int = 220) -> list[Example]:  # fmt: skip
    """`n_text` passages per language (prefix up to `max_chars`) + `n_json` format items, Guard data excluded."""
    banned = frozenset(exclude_links)
    rng = random.Random(seed)  # noqa: S311 - sampling, not security
    out: list[Example] = []
    for lang, rows in rows_by_lang.items():
        order = rng.sample(range(len(rows)), len(rows))
        seen: set[str] = set()
        for i in order:
            r = rows[i]
            if r["link"] in banned or r["link"] in seen:
                continue
            text = r["flores_passage"][:max_chars].rsplit(" ", 1)[0]
            if detect_spans(text):  # the night's PII gate would stop on it (public texts have false positives)
                continue
            seen.add(r["link"])
            out.append(Example("replay", lang, (Msg("user", CONTINUE[lang], False), Msg("assistant", text, True)),  # type: ignore[arg-type]
                               (f"belebele:{lang}:{r['link']}",)))  # fmt: skip
            if len(seen) == n_text:
                break
    return out + _json_items(n_json, rng)


def write_pack(path: Path, pack: Sequence[Example]) -> Path:
    nightio.write_jsonl(path, (nightio.example_row(e) for e in pack))
    return path
