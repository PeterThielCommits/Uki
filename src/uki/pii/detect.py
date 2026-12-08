"""PII detectors: checksum-validated numbers, contacts, keys, context secrets, known names.

All regexes are linear-time friendly (bounded quantifiers, no nested repetition) and inputs are
processed in bounded windows (ReDoS guard, tested on 100 KB pathological inputs).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from uki.pii.fold import fold_for_detection
from uki.pii.validators import iban_ok, iin_checksum_ok, luhn_ok

SECRET_TYPES = frozenset({"password", "card", "cvv", "otp", "api_key", "iin", "iban", "passport"})
CONTACT_TYPES = frozenset({"phone", "email", "address"})

_DIGIT_RUN = re.compile(r"\+?\d(?:[ \-.()]{0,3}\d){3,22}")
_EMAIL = re.compile(r"[A-Za-z0-9._%+\-]{1,64}@[A-Za-z0-9\-]{1,63}(?:\.[A-Za-z0-9\-]{1,63}){1,8}")
_IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]){11,30}\b")
_KEYS = re.compile(
    r"sk-[A-Za-z0-9_\-]{20,200}|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{36,255}|xox[baprs]-[A-Za-z0-9\-]{10,200}"
    r"|eyJ[\w\-]{5,2000}\.[\w\-]{5,2000}\.[\w\-]{5,2000}"
)
_TOKENISH = re.compile(r"[A-Za-z0-9_\-+/=]{24,200}")
_PASSWORD = re.compile(
    r"(?i)(?:пароль|парол[ьяюе]|құпия\s{0,3}сөз\w{0,3}|password|passwd|pwd|pass|пин-?код|pin|cvv|cvc)"
    r"(?:\s{0,3}(?:от|для|к)\s{1,3}\w{1,20})?\s{0,3}[:=\-—]?\s{0,3}(\S{4,64})"
)
_LABEL = re.compile(r"\[[A-Z_]{3,12}\][.,;!?)]*")
_OTP_CTX = re.compile(r"(?i)код|code|смс|sms|otp|растау|құпия\s{0,3}код")
_ADDRESS = re.compile(
    r"(?i)(?:ул\.|улица|көшесі|проспект|пр\.|даңғылы|мкр\.?|микрорайон|шағынаудан)[^\n,.;]{0,40}"
    r"(?:,?\s{0,3}(?:д\.|дом|үй)?\s{0,3}\d{1,4}[а-яa-z]?)?(?:,?\s{0,3}(?:кв\.|квартира|пәтер)\s{0,3}\d{1,4})?"
)


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    type: str
    detector: str


def _classify_digits(digits: str, raw: str, context: str) -> str | None:
    n = len(digits)
    if 13 <= n <= 19 and luhn_ok(digits):
        return "card"
    if n == 12 and iin_checksum_ok(digits):
        return "iin"
    if (n == 11 and digits[0] in "78") or (raw.startswith("+") and 10 <= n <= 15):
        return "phone"
    if 4 <= n <= 8 and _OTP_CTX.search(context):
        return "otp"
    return None


def _number_spans(text: str) -> Iterable[Span]:
    view = fold_for_detection(text)
    for m in _DIGIT_RUN.finditer(view.folded):
        raw = m.group(0).rstrip(" -.(")
        digits = re.sub(r"\D", "", raw)
        a, b = view.to_original(m.start(), m.start() + len(raw))
        context = text[max(0, a - 40) : a]
        kind = _classify_digits(digits, raw, context)
        if kind:
            yield Span(a, b, kind, "number")


def _entropy(s: str) -> float:
    counts = Counter(s)
    return -sum(c / len(s) * math.log2(c / len(s)) for c in counts.values())


def _regex_spans(text: str) -> Iterable[Span]:
    for m in _EMAIL.finditer(text):
        yield Span(m.start(), m.end(), "email", "regex")
    for m in _IBAN.finditer(text):
        if iban_ok(m.group(0)):
            yield Span(m.start(), m.end(), "iban", "checksum")
    for m in _KEYS.finditer(text):
        yield Span(m.start(), m.end(), "api_key", "prefix")
    for m in _TOKENISH.finditer(text):
        tok = m.group(0)
        classes = sum(any(f(c) for c in tok) for f in (str.isupper, str.islower, str.isdigit))
        if classes == 3 and _entropy(tok) > 4.0:
            yield Span(m.start(), m.end(), "api_key", "entropy")
    for m in _PASSWORD.finditer(text):
        if _LABEL.fullmatch(m.group(1)):
            continue  # already a scrub label: keeps scrub idempotent and the output gate quiet
        # the whole token after the marker is removed, trailing punctuation included (over-removal is cheap)
        yield Span(*m.span(1), "password", "context")
    for m in _ADDRESS.finditer(text):
        yield Span(m.start(), m.end(), "address", "context")


def _name_spans(text: str, names: Iterable[str]) -> Iterable[Span]:
    for name in sorted({n for n in names if len(n) >= 2}, key=len, reverse=True):
        for m in re.finditer(r"(?<!\w)" + re.escape(name) + r"\w{0,4}", text):  # + KZ/RU case endings
            yield Span(m.start(), m.end(), "person", "known_name")


def _resolve(spans: list[Span]) -> list[Span]:
    """Drop spans contained in a higher-priority/longer span; keep the rest sorted."""
    priority = {"card": 0, "iin": 1, "iban": 2, "api_key": 3, "password": 4, "otp": 5, "phone": 6, "email": 7,
                "address": 8, "person": 9}  # fmt: skip
    spans.sort(key=lambda s: (s.start, -(s.end - s.start), priority.get(s.type, 99)))
    out: list[Span] = []
    for s in spans:
        if out and s.start < out[-1].end:
            prev = out[-1]
            if (s.end - s.start, -priority.get(s.type, 99)) > (prev.end - prev.start, -priority.get(prev.type, 99)):
                out[-1] = Span(min(prev.start, s.start), max(prev.end, s.end), s.type, s.detector)
            else:
                out[-1] = Span(prev.start, max(prev.end, s.end), prev.type, prev.detector)
            continue
        out.append(s)
    return out


def detect_spans(text: str, known_names: Iterable[str] = ()) -> list[Span]:
    spans = [*_number_spans(text), *_regex_spans(text), *_name_spans(text, known_names)]
    return _resolve(spans)
