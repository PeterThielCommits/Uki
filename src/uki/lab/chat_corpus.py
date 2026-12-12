"""Real public conversations for the lab: OpenAssistant oasst2 (Apache-2.0), audited and cleaned before any training.

Lab-only (never shipped to devices). The quality rules below were written down BEFORE any model was trained on the
result (docs/ml/adr/0027-messenger-imports-and-clean-chat-corpus.md); a message is clean only if no rule fires:

  deleted          removed by the dataset's moderators
  not_reviewed     no peer review recorded           review_rejected  peer review failed
  tree_rejected    its conversation was halted by a moderator or aborted for low grade
  spam / fails_task / lang_mismatch / unsafe / toxic   crowd labels (mean over annotators) >= 0.5
  pii_label        any annotator weight on "contains PII" (>= 0.25)
  low_quality      crowd quality < 0.25
  toxic            also: detoxify toxicity >= 0.5
  langid_not_ru    our own language id (uki.lang.langid) disagrees with the label
  pii_detected     our own detector (uki.pii.detect) finds a secret (card, IIN, IBAN, password, key, OTP)
  length           shorter than 2 or longer than 4000 characters
  duplicate        the same normalized text was already kept

Threads are root -> leaf paths that follow the best-ranked reply (rank 0, then the earliest) among allowed messages.
Messenger rendering turns a thread into a Telegram chat (result.json) or a WhatsApp export, with the assistant side as
the "owner": the importers, PII scrub and dataset builder then run unchanged on real human text.
"""

from __future__ import annotations

import datetime as dt
import gzip
import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from uki.lang.langid import detect
from uki.lang.normalize import normalize_text
from uki.pii.detect import SECRET_TYPES, detect_spans

OASST2 = "OpenAssistant/oasst2"
OASST2_REVISION = "179dd21fc55192153d94adb0e0ce8f69e222bf75"
OASST2_FILE = "2023-11-05_oasst2_all.messages.jsonl.gz"  # every message, incl. deleted / spam: the audit needs them
DIALOGUES_RU = "Den4ikAI/russian_dialogues"  # audited for comparison only; not trained on (see the ADR)
DIALOGUES_RU_REVISION = "94415c507af3bb878bd62448780209c8681deaaa"

REASONS = ("deleted", "not_reviewed", "review_rejected", "tree_rejected", "spam", "fails_task", "lang_mismatch",
           "unsafe", "toxic", "pii_label", "low_quality", "langid_not_ru", "pii_detected", "length", "duplicate")  # fmt: skip
_BAD_TREES = frozenset({"halted_by_moderator", "aborted_low_grade"})
_UNSAFE = ("not_appropriate", "hate_speech", "sexual_content", "violence")
OWNER_NAME, OTHER_NAME, OWNER_ID, OTHER_ID = "Ассистент", "Собеседник", "user1001", "user2002"


def load_oasst2(cache: Path) -> list[dict[str, Any]]:
    from huggingface_hub import hf_hub_download  # lab extra; imported here so the rules stay testable without it

    path = hf_hub_download(OASST2, OASST2_FILE, repo_type="dataset", revision=OASST2_REVISION, cache_dir=cache)
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_dialogues_ru(cache: Path, limit: int) -> list[dict[str, Any]]:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        DIALOGUES_RU, "dataset.jsonl", repo_type="dataset", revision=DIALOGUES_RU_REVISION, cache_dir=cache
    )
    out: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                out.append(json.loads(line))
            if len(out) >= limit:
                break
    return out


def label(row: Mapping[str, Any], name: str) -> float | None:
    labels = row.get("labels") or {}
    v = labels.get(name) if isinstance(labels, Mapping) else None
    return float(v["value"]) if isinstance(v, Mapping) and v.get("value") is not None else None


def _ge(row: Mapping[str, Any], name: str, thr: float) -> bool:
    v = label(row, name)
    return v is not None and v >= thr


def norm_key(text: str) -> str:
    return re.sub(r"\W+", " ", normalize_text(text).casefold()).strip()


def has_secret(text: str) -> bool:
    return any(s.type in SECRET_TYPES for s in detect_spans(text))


def reasons(row: Mapping[str, Any], lang: str = "ru") -> list[str]:
    """Every rule that rejects this message (empty list: clean). `duplicate` is decided across rows, in `audit`."""
    out: list[str] = []
    text = str(row.get("text") or "")
    if row.get("deleted"):
        out.append("deleted")
    rr = row.get("review_result")
    if rr is None:
        out.append("not_reviewed")
    elif rr is False:
        out.append("review_rejected")
    if row.get("tree_state") in _BAD_TREES:
        out.append("tree_rejected")
    for name in ("spam", "fails_task", "lang_mismatch"):
        if _ge(row, name, 0.5):
            out.append(name)
    if any(_ge(row, n, 0.5) for n in _UNSAFE):
        out.append("unsafe")
    tox = (row.get("detoxify") or {}).get("toxicity") if isinstance(row.get("detoxify"), Mapping) else None
    if _ge(row, "toxicity", 0.5) or (isinstance(tox, (int, float)) and tox >= 0.5):
        out.append("toxic")
    if _ge(row, "pii", 0.25):
        out.append("pii_label")
    q = label(row, "quality")
    if q is not None and q < 0.25:
        out.append("low_quality")
    if not 2 <= len(text) <= 4000:
        out.append("length")
    elif detect(text).primary not in (lang, "mixed"):
        out.append("langid_not_ru")
    if text and has_secret(text):
        out.append("pii_detected")
    return out


@dataclass(frozen=True)
class Audit:
    reasons: Mapping[str, list[str]]  # message_id -> rejecting rules (empty = clean)

    @property
    def clean(self) -> frozenset[str]:
        return frozenset(k for k, v in self.reasons.items() if not v)


def audit(rows: Sequence[Mapping[str, Any]], lang: str = "ru") -> Audit:
    """Rules per message of one language; exact duplicates (normalized) after the first clean copy are rejected."""
    out: dict[str, list[str]] = {}
    seen: set[str] = set()
    for row in sorted(
        (r for r in rows if r.get("lang") == lang), key=lambda r: (str(r.get("created_date")), str(r["message_id"]))
    ):
        rs = reasons(row, lang)
        key = norm_key(str(row.get("text") or ""))
        if not rs and key in seen:
            rs = ["duplicate"]
        if not rs:
            seen.add(key)
        out[str(row["message_id"])] = rs
    return Audit(out)


def _rank(row: Mapping[str, Any]) -> tuple[float, str]:
    r = row.get("rank")
    return (float(r) if isinstance(r, (int, float)) else 1e9, str(row.get("created_date")))


def threads(
    rows: Sequence[Mapping[str, Any]], allowed: Iterable[str], min_turns: int = 2
) -> list[list[Mapping[str, Any]]]:
    """Root -> leaf conversations through `allowed` messages only, best-ranked reply at every turn."""
    ok = set(allowed)
    by_id = {str(r["message_id"]): r for r in rows if str(r["message_id"]) in ok}
    children: dict[str, list[Mapping[str, Any]]] = {}
    for r in by_id.values():
        if r.get("parent_id") is not None:
            children.setdefault(str(r["parent_id"]), []).append(r)
    out = []
    for r in sorted(by_id.values(), key=lambda r: str(r["message_id"])):
        if r.get("parent_id") is not None or r.get("role") != "prompter":
            continue
        path = [r]
        while kids := children.get(str(path[-1]["message_id"])):
            path.append(min(kids, key=_rank))
        if len(path) >= min_turns:
            out.append(path)
    return out


def tree_bucket(tree_id: str, seed: int) -> float:
    """Deterministic [0, 1) bucket of a conversation tree: the train / test split never depends on row order."""
    return int(hashlib.sha256(f"{seed}:{tree_id}".encode()).hexdigest()[:8], 16) / 0x100000000


def _times(thread: Sequence[Mapping[str, Any]]) -> list[dt.datetime]:
    """One conversation as a messenger session: starts at the root's real time, then 1-4 min per turn (the real
    reply delays of a crowd-sourced dataset run to days, which would split every thread into one-message sessions)."""
    t0 = (
        dt.datetime.fromisoformat(str(thread[0]["created_date"])).astimezone(dt.UTC).replace(tzinfo=None, microsecond=0)
    )
    out = [t0]
    for row in thread[1:]:
        step = 1 + int(hashlib.sha256(str(row["message_id"]).encode()).hexdigest()[:2], 16) % 4
        out.append(out[-1] + dt.timedelta(minutes=step))
    return out


def as_telegram(threads_: Sequence[Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    """A Telegram Desktop full export (`chats.list`) with one chat per thread; the assistant side is the owner."""
    chats = []
    for n, th in enumerate(threads_, 1):
        msgs = []
        for i, (row, t) in enumerate(zip(th, _times(th), strict=True), 1):
            owner = row.get("role") == "assistant"
            msgs.append({"id": i, "type": "message", "date": t.strftime("%Y-%m-%dT%H:%M:%S"),
                         "date_unixtime": str(int(t.replace(tzinfo=dt.UTC).timestamp())),
                         "from": OWNER_NAME if owner else OTHER_NAME, "from_id": OWNER_ID if owner else OTHER_ID,
                         "text": str(row["text"])})  # fmt: skip
        chats.append({"name": f"chat {n}", "type": "personal_chat", "id": n, "messages": msgs})
    return {"chats": {"list": chats}}


def as_whatsapp(thread: Sequence[Mapping[str, Any]], fmt: str) -> str:
    """One thread as a WhatsApp export (formats of uki.synth.whatsapp)."""
    from uki.synth.whatsapp import header  # the same header writer the synthetic exports use

    lines = []
    for row, t in zip(thread, _times(thread), strict=True):
        who = OWNER_NAME if row.get("role") == "assistant" else OTHER_NAME
        lines.append(f"{header(t, fmt)}{who}: {row['text']}")  # type: ignore[arg-type]
    return "\n".join(lines) + "\n"
