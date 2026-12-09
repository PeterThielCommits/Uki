"""PII detectors: checksum-validated numbers, contacts, keys, context secrets, known names.

Everything runs on the folded view (see fold.py) and spans are mapped back to the original text.
Regexes use bounded quantifiers and no nested repetition (ReDoS-tested on 100 KB inputs).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from uki.pii.fold import SEP, FoldedView, fold_for_detection
from uki.pii.validators import iban_ok, iin_checksum_ok, iin_ok, luhn_ok

SECRET_TYPES = frozenset({"password", "card", "cvv", "otp", "api_key", "iin", "iban", "passport"})
CONTACT_TYPES = frozenset({"phone", "email", "address"})

_DIGIT_RUN = re.compile(rf"\+?\d(?:{SEP}{{0,3}}\d){{3,40}}")
_HG = "[OoОоlI|З]"  # letter look-alikes of 0/1/3 (fold.py digitizes them only *inside* a number)
_HG_DIGIT = {"O": "0", "o": "0", "О": "0", "о": "0", "l": "1", "I": "1", "|": "1", "З": "3"}
_EDGE_EXT = re.compile(
    rf"(?<![^\W\d_])(?P<lead>(?:{_HG}{SEP}{{0,3}}){{0,4}})"
    rf"(?P<core>\d(?:{SEP}{{0,3}}(?:\d|{_HG}(?=(?:{SEP}{{0,3}}{_HG}){{0,2}}{SEP}{{0,3}}\d))){{2,40}})"
    rf"(?P<tail>(?:{SEP}{{0,3}}{_HG}(?!(?!{_HG})[^\W\d_])){{0,4}})"
)
_WORD_AHEAD = re.compile(r"[\s,;:]{0,4}[^\W\d_]")
_IS_SEP = re.compile(SEP)
_EDGE_TYPES = frozenset({"card", "iin", "phone", "otp"})
_VALIDATED = frozenset({"card", "iin", "phone"})
_EMAIL = re.compile(r"[A-Za-z0-9._%+\-]{1,64}@[A-Za-z0-9\-]{1,63}(?:\.[A-Za-z0-9\-]{1,63}){1,8}")
_IBAN = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]{2}\d{2}(?:[ \-]?[A-Za-z0-9]){11,30}(?![A-Za-z0-9])")
_KEYS = re.compile(
    r"sk-[A-Za-z0-9_\-]{20,200}|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{36,255}|xox[baprs]-[A-Za-z0-9\-]{10,200}"
    r"|eyJ[\w\-]{5,2000}\.[\w\-]{5,2000}\.[\w\-]{5,2000}"
)
_HEX = re.compile(r"(?<![0-9A-Fa-f])[0-9a-fA-F]{32,128}(?![0-9A-Fa-f])")
_TOKENISH = re.compile(r"[A-Za-z0-9_\-+/=]{24,200}")
_PW_KEY = r"(?:пароль|парол[ьяюе]|құпия\s{0,3}сөз\w{0,3}|password|passwd|pwd|pass|пин-?код|pin|cvv|cvc)\b"
_PASSWORD = re.compile(
    rf"(?i){_PW_KEY}(?:\s{{0,3}}(?:от|для|к)\s{{1,3}}\w{{1,20}})?(?:\s{{0,3}}(?:(?:is|это)(?=\s)|[—:=-])){{0,2}}\s{{0,3}}(\S+)"
)
_LABEL = re.compile(r"\[[A-Z_]{3,12}\][.,;!?)]*")
_OTP_CTX = re.compile(r"(?i)код|code|смс|sms|otp|растау|құпия\s{0,3}код")
_ADDRESS = re.compile(
    r"(?i)(?:ул\.|улица|көшесі|проспект|пр\.|даңғылы|мкр\.?|микрорайон|шағынаудан)[^\n,.;]{0,40}"
    r"(?:,?\s{0,3}(?:д\.|дом|үй)?\s{0,3}\d{1,4}[а-яa-z]?)?(?:,?\s{0,3}(?:кв\.|квартира|пәтер)\s{0,3}\d{1,4})?"
)
_CARD_WINDOWS = (16, 19, 15)  # lengths tried inside longer digit runs; first digit 2-6 (card networks)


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


def _window_hit(digits: str) -> tuple[int, int, str] | None:
    """A valid card/IIN glued inside a longer digit run -> (start_idx, end_idx, type)."""
    n = len(digits)
    for length in _CARD_WINDOWS:
        for s in range(n - length + 1):
            if digits[s] in "23456" and luhn_ok(digits[s : s + length]):
                return s, s + length, "card"
    for s in range(n - 11):
        if iin_ok(digits[s : s + 12]):
            return s, s + 12, "iin"
    return None


def _number_spans(view: FoldedView) -> Iterable[Span]:
    text = view.folded
    for m in _DIGIT_RUN.finditer(text):
        raw = m.group(0).rstrip(" -.(")
        pos = [m.start() + i for i, c in enumerate(raw) if c.isdigit()]
        digits = "".join(text[p] for p in pos)
        context = text[max(0, m.start() - 40) : m.start()]
        kind = _classify_digits(digits, raw, context)
        if kind:
            a, b = view.to_original(m.start(), m.start() + len(raw))
            yield Span(a, b, kind, "number")
        elif len(digits) > 12 and (hit := _window_hit(digits)):
            s, e, t = hit
            a, b = view.to_original(pos[s], pos[e - 1] + 1)
            yield Span(a, b, t, "window")
    yield from _edge_spans(view)


def _split_glued(part: str, glued_at_end: bool) -> int:
    """Length of the look-alike run touching the digits (no separator in between)."""
    seq = part[::-1] if glued_at_end else part
    n = 0
    while n < len(seq) and not _IS_SEP.match(seq[n]):
        n += 1
    return n


def _edge_kind(text: str, start: int, end: int, types: frozenset[str]) -> str | None:
    run = text[start:end]
    chars = [c for c in run if not _IS_SEP.match(c)]
    if sum(c.isdigit() for c in chars) < 0.5 * len(chars):
        return None  # mostly letters: a word, not a disguised number
    digits = "".join(_HG_DIGIT.get(c, c) for c in chars)
    kind = _classify_digits(digits, run, text[max(0, start - 40) : start])
    return kind if kind in types else None


def _widest_validated(text: str, found: tuple[int, int], outer: tuple[int, int]) -> tuple[int, int]:
    s, e = found
    for cand in ((outer[0], outer[1]), (s, outer[1]), (outer[0], e)):
        if cand != found and _edge_kind(text, *cand, _VALIDATED):
            return cand
    return found


def _edge_spans(view: FoldedView) -> Iterable[Span]:
    """Look-alike letters that are really edge digits (`О4-62-75`, `774I 37О9 99l`, `90010110040 О`).

    Glued look-alikes always belong to the number. A separated one joins if no word follows it (tail),
    or if only with it does a *validated* type appear (checksum card/IIN, phone format): a secret
    outranks a preposition, but an OTP has no checksum, so `смс о 300` stays text.
    """
    text = view.folded
    for m in _EDGE_EXT.finditer(text):
        lead, tail = m.group("lead"), m.group("tail")
        g0 = m.start("core") - _split_glued(lead, glued_at_end=True)
        g1 = m.end("core") + _split_glued(tail, glued_at_end=False)
        tail_free = bool(tail) and not _WORD_AHEAD.match(text, m.end())
        options = [(g0, m.end() if tail_free else g1, _EDGE_TYPES)]
        options += [(g0, m.end(), _VALIDATED), (m.start(), g1, _VALIDATED), (m.start(), m.end(), _VALIDATED)]
        for start, end, types in options:
            kind = _edge_kind(text, start, end, types)
            if kind is None:
                continue
            if kind in _VALIDATED:  # a wider run that also validates is the real number
                start, end = _widest_validated(text, (start, end), (m.start(), m.end()))
            if any(c in _HG_DIGIT for c in text[start:end]):  # else the plain number pass already has it
                a, b = view.to_original(start, end)
                yield Span(a, b, kind, "edge_homoglyph")
            break


def _entropy(s: str) -> float:
    counts = Counter(s)
    return -sum(c / len(s) * math.log2(c / len(s)) for c in counts.values())


def _regex_spans(view: FoldedView) -> Iterable[Span]:
    text = view.folded

    def mapped(m: re.Match[str], g: int = 0) -> tuple[int, int]:
        a, b = m.span(g)
        return view.to_original(a, b) if b > a else (a, b)

    for m in _EMAIL.finditer(text):
        yield Span(*mapped(m), "email", "regex")
    for m in _IBAN.finditer(text):
        if iban_ok(m.group(0)):
            yield Span(*mapped(m), "iban", "checksum")
    if view.original != text:  # the fold may rewrite look-alike letters (O, I) inside an IBAN: try the raw text too
        for m in _IBAN.finditer(view.original):
            if iban_ok(m.group(0)):
                yield Span(m.start(), m.end(), "iban", "checksum")
    for m in _KEYS.finditer(text):
        yield Span(*mapped(m), "api_key", "prefix")
    for m in _HEX.finditer(text):
        yield Span(*mapped(m), "api_key", "hex")
    for m in _TOKENISH.finditer(text):
        tok = m.group(0)
        classes = sum(any(f(c) for c in tok) for f in (str.isupper, str.islower, str.isdigit))
        if classes == 3 and _entropy(tok) > 4.0:
            yield Span(*mapped(m), "api_key", "entropy")
    for m in _PASSWORD.finditer(text):
        if _LABEL.fullmatch(m.group(1)):
            continue  # already a scrub label: keeps scrub idempotent and the output gate quiet
        yield Span(*mapped(m, 1), "password", "context")  # whole token removed (over-removal is cheap)
    for m in _ADDRESS.finditer(text):
        yield Span(*mapped(m), "address", "context")


def _name_spans(text: str, names: Iterable[str]) -> Iterable[Span]:
    for name in sorted({n for n in names if len(n) >= 2}, key=len, reverse=True):
        for m in re.finditer(r"(?<!\w)" + re.escape(name) + r"\w{0,4}", text, re.IGNORECASE):  # + case endings
            yield Span(m.start(), m.end(), "person", "known_name")


def _resolve(spans: list[Span]) -> list[Span]:
    """Merge overlapping spans; the longer/higher-priority one decides the type."""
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
    view = fold_for_detection(text)
    spans = [*_number_spans(view), *_regex_spans(view), *_name_spans(text, known_names)]
    return _resolve(spans)
