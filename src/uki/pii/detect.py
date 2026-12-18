"""PII detectors: checksum-validated numbers, contacts, keys, context secrets, known names.

Everything runs on the folded view (see fold.py) and spans are mapped back to the original text.
Regexes use bounded quantifiers and no nested repetition (ReDoS-tested on 100 KB inputs).
"""

from __future__ import annotations

import functools
import math
import re
import unicodedata
from bisect import bisect_right
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from uki.pii.fold import SEP, FoldedView, fold_for_detection
from uki.pii.validators import iban_ok, iin_checksum_ok, iin_ok, luhn_ok

SECRET_TYPES = frozenset({"password", "card", "cvv", "otp", "api_key", "iin", "iban", "passport"})
CONTACT_TYPES = frozenset({"phone", "email", "address"})

_RUN_MAX_DIGITS = 41  # what one _DIGIT_RUN match can hold: 1 + the {3,40} repetitions
_DIGIT_RUN = re.compile(rf"\+?\d(?:{SEP}{{0,3}}\d){{3,{_RUN_MAX_DIGITS - 1}}}")
_RUN_OVERLAP = 19  # longest card: a number cut by the cap of one match lies wholly inside the next one
_HG = "[OoОоlI|З]"  # letter look-alikes of 0/1/3 (fold.py digitizes them only *inside* a number)
_HG_DIGIT = {"O": "0", "o": "0", "О": "0", "о": "0", "l": "1", "I": "1", "|": "1", "З": "3"}
_LOOKALIKE = re.compile(_HG)
_EDGE_EXT = re.compile(
    rf"(?<![^\W\d_])(?P<lead>(?:{_HG}{SEP}{{0,3}}){{0,4}})"
    rf"(?P<core>\d(?:{SEP}{{0,3}}(?:\d|{_HG}(?=(?:{SEP}{{0,3}}{_HG}){{0,2}}{SEP}{{0,3}}\d))){{2,40}})"
    rf"(?P<tail>(?:{SEP}{{0,3}}{_HG}(?!(?!{_HG})[^\W\d_])){{0,4}})"
)
_WORD_AHEAD = re.compile(r"[\s,;:]{0,4}[^\W\d_]")
_IS_SEP = re.compile(SEP)
_EDGE_TYPES = frozenset({"card", "iin", "phone", "otp"})
_VALIDATED = frozenset({"card", "iin", "phone"})
_EMAIL = re.compile(r"[\w.%+\-]{1,64}@[\w\-]{1,63}(?:\.[\w\-]{1,63}){1,8}")  # \w: Cyrillic parts, ".рф", ".қаз"
# "ivan @ mail.ru", "ivan собака mail.ru": a looser "@", so both sides must look like an address (letter TLD)
_EMAIL_SPACED = re.compile(
    r"(?i)(?<![\w.%+\-])[\w.%+\-]{1,64}(?:\s{1,2}@\s{0,2}|\s{0,2}@\s{1,2}|\s{1,2}собака\s{1,2})"
    r"[\w\-]{1,63}(?:\.[\w\-]{1,63}){0,7}\.[^\W\d_]{2,24}(?![\w\-])"
)
_AT = r"[\[({]\s{0,2}(?:at|собака)\s{0,2}[\])}]"
_DOT = r"(?:\.|[\[({]\s{0,2}(?:dot|точка)\s{0,2}[\])}])"
_EMAIL_OBF = re.compile(  # written to dodge filters: "ivan [at] mail.ru", "ivan(at)mail(dot)ru"
    rf"(?i)[A-Za-z0-9._%+\-]{{1,64}}\s{{0,2}}{_AT}\s{{0,2}}[A-Za-z0-9\-]{{1,63}}"
    rf"(?:\s{{0,2}}{_DOT}\s{{0,2}}[A-Za-z0-9\-]{{1,63}}){{1,8}}"
)
# country code -> check digits: spaces only ("KZ 86"); "sk-46…" is an API key prefix, not Slovakia
_IBAN = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]{2}\s{0,3}\d{2}(?:[\s\-]{0,3}[A-Za-z0-9]){11,30}(?![A-Za-z0-9])")
# Cyrillic letters typed in an IBAN ("КZ86…", "125КZТ"); one-to-one, so offsets do not move
_IBAN_LATIN = str.maketrans("АВЕКМНОРСТХаеорсх", "ABEKMHOPCTXaeopcx")
_KEYS = re.compile(
    r"sk-[A-Za-z0-9_\-]{20,200}|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{36,255}|xox[baprs]-[A-Za-z0-9\-]{10,200}"
    r"|eyJ[\w\-]{5,2000}\.[\w\-]{5,2000}\.[\w\-]{5,2000}"
)
_HEX = re.compile(r"(?<![0-9A-Fa-f])[0-9a-fA-F]{32,128}(?![0-9A-Fa-f])")
_TOKENISH = re.compile(r"[A-Za-z0-9_\-+/=]{24,200}")
_PW_KEY = (  # Cyrillic, English, and the same words typed in Latin (keyboard translit / Kazakh Latin-2021)
    r"(?<![^\W\d_])(?:пароль|парол[ьяюе]|паролем|құпия\s{0,3}сөз\w{0,3}|password|passwd|pwd|pass"
    r"|parol(?:ya|yu|e|em|ya)?|[qk][uū]pia\s{0,3}s[oö]z\w{0,3}"
    r"|(?<![^\W\d_])(?:пин-?код|пин|pin(?:-?kod)?)|cvv2?|cvc2?)\b"
)
_CODE_WORD = r"(?:\s{0,3}-?(?:код|code|kod)\b)?"  # "CVV код 482", "pin code: 4821": the value follows the word "код"
_PASSWORD = re.compile(
    rf"(?i)(?<!\[){_PW_KEY}{_CODE_WORD}(?:\s{{0,3}}(?:от|для|к|ot|dlya|k)\s{{1,3}}\w{{1,20}})?"
    rf"(?:\s{{0,3}}(?:(?:is|это)(?=\s)|[—:=-])){{0,2}}\s{{0,10}}(\S+)"
)
# the value after the first colon of a longer qualifier: "пароль от Kaspi Gold: X", "құпия сөзі мынау: X"
_PASSWORD_COLON = re.compile(rf"(?i)(?<!\[){_PW_KEY}[^\n:=!?;]{{1,40}}?[:=]\s{{0,10}}(\S+)")
_PASSPORT = re.compile(  # the document number after its name: "паспорт N12345678", "удостоверение личности № 045678912"
    r"(?i)(?:паспорт\w{0,3}(?:\s{1,3}данн\w{1,3})?|passport|pasport\w{0,3}|удостоверени\w{1,3}(?:\s{1,3}личности)?"
    r"|udostovereni\w{1,3}(?:\s{1,3}lichnosti)?|(?:j|zh)eke\s{1,3}ku[aä]l[iı][kg]\w{0,8}"
    r"|уд\.\s{0,2}личности|жеке\s{1,3}куәлі[кг]\w{0,8})"  # KK possessive: куәлік -> куәлігі, куәлігімнің
    r"(?:[\s:№#.,\-]|no|nr|серия|серии|номер\w{0,2}|и|series|number|нөмір\w{0,4}|гражданин\w{0,2}|рк|рф|kz|n"
    r"|seriya|serii|nomer\w{0,2}|n[oö]m[iı]r\w{0,4}"
    r"|[a-z]{2}(?=\s{0,3}\d)){0,14}?"
    r"(\d{2}\s{0,2}\d{2}(?:[\s,]|n|номер){1,12}?\d{6}(?!\d)"  # RU series + number: "45 10 № 123456", "4510, номер 123456"
    r"|(?:[A-Za-zА-Яа-я]{1,2}\s{0,2})?\d(?:[ \-]?\d){5,11})"
)
_PHRASE = re.compile(  # a passphrase / seed phrase runs to the end of the sentence (several words)
    r"(?i)(?:парольн\w{1,3}\s{1,3}фраз\w{0,3}|секретн\w{1,3}\s{1,3}(?:слово|фраза|код)\w{0,2}"
    r"|(?:seed|recovery|secret)\s{1,3}(?:phrase|word|code)|сид-?фраз\w{0,3}|мнемоническ\w{1,6}\s{1,3}фраз\w{0,3}"
    r"|parol\w{1,4}\s{1,3}fraz\w{0,3}|sekretn\w{1,4}\s{1,3}(?:slovo|fraza|kod)\w{0,2}|sid-?fraz\w{0,3}"
    r"|mnemonichesk\w{1,6}\s{1,3}fraz\w{0,3})"
    r"(?:\s{0,3}(?:is|это|[—:=-])){0,2}\s{0,3}([^\n.!?;]{1,160})"
)
_LABEL_NAMES = "|".join(
    ("PASSWORD", "CARD", "CVV", "OTP", "API_KEY", "IIN", "IBAN", "PASSPORT", "PHONE", "EMAIL", "ADDRESS", "PERSON")
)
_LABEL = re.compile(rf"(?:\[(?:{_LABEL_NAMES})\][.,;!?)]*)+")  # scrub labels in a row: "[PASSWORD][PHONE]"
_OTP_CTX = re.compile(
    r"(?i)код|code|смс|sms|otp|растау|құпия\s{0,3}код|token|токен|подтвержд|verif"
    r"|\bkod|podtverzhd|rastau|[qk][uū]pia\s{0,3}kod"  # the same words typed in Latin
)
_OTP_BEFORE = 64  # "Ваш код подтверждения для входа в сервис Kaspi: 482913" keeps the word 48 characters back
# the number comes first: "482913 is your verification code", "4829 - никому не сообщайте", "Use 482913 to verify"
_OTP_AFTER = re.compile(
    r"(?i)\s{0,3}(?:[—–\-:,]\s{0,3})?(?:[\w\-]{1,20}\s{1,3}){0,3}?"
    r"(?:код|code|otp|смс|sms|verify|verif\w*|подтвержд\w*|никому|kod|podtverzhd\w*|nikomu)"
)
_OTP_GROUPS = re.compile(r"\d{4,8}(?:\s{1,3}\d{4,8})+")
_ADDRESS = re.compile(  # RU order "дом 15, кв. 7"; KK order "15 үй, 7 пәтер"; chat "ул Абая 15 кв 7" (no dot)
    r"(?i)(?<!\w)(?:ул\.|ул\s{1,3}(?-i:(?=[А-ЯЁӘҒҚҢӨҰҮҺІ]))|улица|көшесі|проспект|пр\.|даңғылы|мкр\.?|микрорайон"
    r"|шағынаудан)[^\n,.;]{0,40}"
    r"(?:,?\s{0,3}(?:д\.|дом|үй)?\s{0,3}\d{1,4}[а-яa-z]?(?:\s{0,3}үй(?!\w))?)?"
    r"(?:,?\s{0,3}(?:(?:кв\.?|квартира|пәтер)\s{0,3}\d{1,4}|\d{1,4}\s{0,3}пәтер(?!\w)))?"
)
_CARD_WINDOWS = (16, 19, 15)  # lengths tried inside longer digit runs; first digit 2-6 (card networks)


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    type: str
    detector: str
    merged: frozenset[str] = frozenset()  # every type merged into this span ("password" holding a card and an IIN)

    @property
    def types(self) -> frozenset[str]:
        return self.merged | {self.type}


def _classify_digits(digits: str, raw: str, context: str, after: str = "") -> str | None:
    n = len(digits)
    if 13 <= n <= 19 and luhn_ok(digits):
        return "card"
    if n == 12 and iin_checksum_ok(digits):
        return "iin"
    if (n == 11 and digits[0] in "78") or (raw.startswith("+") and 10 <= n <= 15):
        return "phone"
    in_context = bool(_OTP_CTX.search(context)) or bool(_OTP_AFTER.match(after))
    if 4 <= n <= 8 and in_context:
        return "otp"
    if in_context and _OTP_GROUPS.fullmatch(raw.strip()):  # "код 482913 482913": codes in a row, not one long number
        return "otp"
    return None


def _window_hits(digits: str, text: str, pos: list[int]) -> list[tuple[int, int, str]]:
    """Every valid number glued inside a longer digit run -> [(start_idx, end_idx, type)].

    Card / IIN windows may sit anywhere (a card glued to other digits). Phone windows (11 digits from 7 or 8) must
    begin and end at a separator, so a list of phones ("8 770 886 70 42\n8 755 819 64 82") is found without turning
    every 7 or 8 of a long number into a phone. All windows are returned, not the first: a spurious checksum hit
    overlapping the real number must not hide it. Overlaps merge in `_resolve`; over-removal is cheap."""
    n = len(digits)

    def bounded(i: int, j: int) -> bool:  # digit i starts a token and digit j ends one (not inside a word / id)
        before, after = text[pos[i] - 1 : pos[i]] if pos[i] else "", text[pos[j] + 1 : pos[j] + 2]
        return not before.isalnum() and not after.isalnum()

    hits = [(s, s + length, "card") for length in _CARD_WINDOWS for s in range(n - length + 1)
            if digits[s] in "23456" and luhn_ok(digits[s : s + length])]  # fmt: skip
    # Repeated windows need only one checksum. Keep the cache local to this bounded run.
    valid_iin: dict[str, bool] = {}
    for s in range(n - 11):
        candidate = digits[s : s + 12]
        if candidate not in valid_iin:
            valid_iin[candidate] = iin_ok(candidate)
        if valid_iin[candidate]:
            hits.append((s, s + 12, "iin"))
    hits += [(s, s + 11, "phone") for s in range(n - 10) if digits[s] in "78" and bounded(s, s + 10)]
    return hits


def _digit_runs(text: str) -> Iterable[re.Match[str]]:
    """Digit runs of the folded text. A match is capped (ReDoS bound), so a run of more than the cap, e.g. three
    card numbers in a row, would be cut mid-number and the cut one would leak. After a capped match the search
    restarts `_RUN_OVERLAP` digits before its end, so the next match holds any number that straddled the cap."""
    pos = 0
    while (m := _DIGIT_RUN.search(text, pos)) is not None:
        yield m
        digit_at = [m.start() + i for i, c in enumerate(m.group(0)) if c.isdigit()]
        pos = digit_at[-_RUN_OVERLAP] if len(digit_at) >= _RUN_MAX_DIGITS else m.end()


def _number_spans(view: FoldedView) -> Iterable[Span]:
    text = view.folded
    for m in _digit_runs(text):
        raw = m.group(0).rstrip(" -.(")
        pos = [m.start() + i for i, c in enumerate(raw) if c.isdigit()]
        digits = "".join(text[p] for p in pos)
        context = text[max(0, m.start() - _OTP_BEFORE) : m.start()]
        kind = _classify_digits(digits, raw, context, text[m.start() + len(raw) : m.start() + len(raw) + 48])
        if kind:
            a, b = view.to_original(m.start(), m.start() + len(raw))
            yield Span(a, b, kind, "number")
        if kind in (None, "otp") and len(digits) > 12:  # codes in a row may hide a card behind them
            for s, e, t in _window_hits(digits, text, pos):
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
    kind = _classify_digits(digits, run, text[max(0, start - _OTP_BEFORE) : start], text[end : end + 48])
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
    if not _LOOKALIKE.search(text):
        return
    for m in _EDGE_EXT.finditer(text):
        if not _LOOKALIKE.search(text, m.start(), m.end()):
            continue  # the plain number pass already covered this entire match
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


def _iban_end(raw: str) -> int | None:
    """End offset of the longest prefix of `raw` that is a valid IBAN and ends at a group boundary (end of the match,
    a space or a hyphen). The matcher is greedy and swallows the words and numbers that follow an IBAN
    ("KZ... thanks", "KZ... 5000 tenge"); the checksum of the whole then fails, so the IBAN must be cut out."""
    ends = [i for i in range(len(raw), 0, -1) if i == len(raw) or raw[i].isspace() or raw[i] == "-"]
    return next((e for e in ends if iban_ok(raw[:e])), None)


def _iban_spans(raw_text: str) -> Iterable[tuple[int, int]]:
    text = raw_text.translate(_IBAN_LATIN)
    pos = 0
    while (m := _IBAN.search(text, pos)) is not None:
        end = _iban_end(m.group(0))
        if end is None:
            pos = m.start() + 1
        else:
            yield m.start(), m.start() + end
            pos = m.start() + end


def _regex_spans(view: FoldedView) -> Iterable[Span]:
    text = view.folded

    def mapped(m: re.Match[str], g: int = 0) -> tuple[int, int]:
        a, b = m.span(g)
        return view.to_original(a, b) if b > a else (a, b)

    for m in _EMAIL.finditer(text):
        yield Span(*mapped(m), "email", "regex")
    for rx in (_EMAIL_OBF, _EMAIL_SPACED):
        for m in rx.finditer(text):
            yield Span(*mapped(m), "email", "regex")
    for a, b in _iban_spans(text):
        yield Span(*view.to_original(a, b), "iban", "checksum")
    if view.original != text:  # the fold may rewrite look-alike letters (O, I) inside an IBAN: try the raw text too
        for a, b in _iban_spans(view.original):
            yield Span(a, b, "iban", "checksum")
    for m in _KEYS.finditer(text):
        yield Span(*mapped(m), "api_key", "prefix")
    for m in _HEX.finditer(text):
        yield Span(*mapped(m), "api_key", "hex")
    for m in _TOKENISH.finditer(text):
        tok = m.group(0)
        classes = sum(any(f(c) for c in tok) for f in (str.isupper, str.islower, str.isdigit))
        if classes == 3 and _entropy(tok) > 4.0:
            yield Span(*mapped(m), "api_key", "entropy")
    for rx in (_PASSWORD, _PASSWORD_COLON):
        for m in rx.finditer(text):
            if _LABEL.fullmatch(m.group(1)):
                continue  # already a scrub label: keeps scrub idempotent and the output gate quiet
            yield Span(*mapped(m, 1), "password", "context")  # whole token removed (over-removal is cheap)
    for m in _PHRASE.finditer(text):
        if not _LABEL.fullmatch(m.group(1).strip()):
            yield Span(*mapped(m, 1), "password", "context")
    for m in _PASSPORT.finditer(text):
        yield Span(*mapped(m, 1), "passport", "context")
    for m in _ADDRESS.finditer(text):
        yield Span(*mapped(m), "address", "context")


# Names are matched on a name view of the folded text, folded the same way on both sides: ё -> е and Kazakh letters
# -> Russian ("Нұржан" typed as "Нуржан"), every letter to its base letter (й -> и, so NFD "Андрей" matches too),
# combining marks dropped, Latin look-alikes -> Cyrillic ("Aйдос" with a Latin A). The fold is one character to one
# character, so offsets map back exactly.
_NAME_FOLD = str.maketrans("ёЁәӘғҒқҚңҢөӨұҰүҮһҺіІ", "еЕаАгГкКнНоОуУуУхХиИ")
_LATIN_LOOKALIKE = str.maketrans("AaBEeKMHOoPpCcTXxy", "АаВЕеКМНОоРрСсТХху")
_NAME_MARKS = frozenset({"Mn", "Me"})
# Case endings after a name, folded like the name (Russian, then Kazakh with its letters folded). An explicit list,
# not "any 0-4 letters": "Роман" must not match "романтика", while "Андрея", "Анны", "Айдосқа" must match.
_ENDINGS_RU = ("а", "я", "у", "ю", "е", "ы", "и", "ом", "ем", "ой", "ей", "ою", "ею", "ов", "ев", "ам", "ям", "ах",
               "ях", "ами", "ями", "ым", "им", "ого", "его", "ому", "ему", "ин", "ина", "ину", "иным", "ке", "ка",
               "ку", "кой", "ки", "ик", "ика", "ику", "иком")  # fmt: skip
_ENDINGS_KK = ("га", "ге", "ка", "на", "не", "нын", "нин", "дын", "дин", "тын", "тин", "ды", "ди", "ты", "ти", "ны",
               "ни", "да", "де", "та", "те", "дан", "ден", "тан", "тен", "нан", "нен", "мен", "бен", "пен", "ым", "ын",
               "ымыз", "имиз", "сы", "си", "жан", "еке", "ага", "апа", "тар", "тер", "дар", "дер", "лар", "лер")  # fmt: skip
_VOWELS = frozenset("аеиоуыэюя")


@functools.lru_cache(maxsize=8192)  # pure per-character fold; a night sees a few hundred distinct characters
def _name_char(ch: str) -> str:
    base = unicodedata.normalize("NFD", ch)[:1] or ch
    return base.translate(_NAME_FOLD).translate(_LATIN_LOOKALIKE)


_ENDINGS = "|".join(sorted({"".join(map(_name_char, e)) for e in (*_ENDINGS_RU, *_ENDINGS_KK)},
                           key=lambda e: (-len(e), e)))  # folded like the text: "ой" is matched as "ои"


def _name_view(folded: str) -> tuple[str, list[int]]:
    """The name view of a folded text and, per character, its index in the folded text (marks are dropped)."""
    keep = [j for j, c in enumerate(folded) if unicodedata.category(c) not in _NAME_MARKS]
    return "".join(_name_char(folded[j]) for j in keep), keep


def _word_pattern(word: str) -> str:
    """One word of a name with its case forms: the word itself or a stem that drops a final vowel / й / ь
    (Андрей -> Андрея, Анна -> Анны) or a fleeting vowel (Павел -> Павла), each followed by an optional ending."""
    low = word.lower()
    stems = {re.escape(word) + f"(?:{_ENDINGS})?"}
    if len(low) >= 3 and (low[-1] in _VOWELS or low[-1] == "ь"):  # й is folded to и, a vowel
        stems.add(re.escape(word[:-1]) + f"(?:{_ENDINGS})")
    if len(low) >= 4 and low[-2] in "ео" and low[-1] not in _VOWELS and low[-3] not in _VOWELS:
        stems.add(re.escape(word[:-2] + word[-1]) + f"(?:{_ENDINGS})")
    return "(?:" + "|".join(sorted(stems, key=len, reverse=True)) + ")"


def _name_key_pattern(name: str) -> str:
    return _name_view(fold_for_detection(name).folded)[0]


@functools.lru_cache(maxsize=16384)  # a contact list is matched against every message of the night
def _name_regex(name: str) -> re.Pattern[str] | None:
    parts = _name_key_pattern(name).split()
    if not parts or len("".join(parts)) < 2:
        return None
    return re.compile(r"(?<!\w)" + r"\s{1,3}".join(_word_pattern(p) for p in parts) + r"(?!\w)", re.IGNORECASE)


def canonical_name(found: str, names: Iterable[str]) -> str | None:
    """The known name whose pattern matches the whole of `found` ("Андрея" -> "Андрей"), longest first; None if none.
    Lets one contact keep one surrogate in every case form."""
    text = _name_view(fold_for_detection(found).folded)[0].strip()
    for name in sorted(set(names), key=len, reverse=True):
        rx = _name_regex(name)
        if rx is not None and rx.fullmatch(text):
            return name
    return None


def _name_spans(view: FoldedView, names: Iterable[str]) -> Iterable[Span]:
    patterns = {rx for rx in (_name_regex(n) for n in names) if rx is not None}
    if not patterns:
        return
    text, keep = _name_view(view.folded)
    for pat in sorted(patterns, key=lambda rx: len(rx.pattern), reverse=True):
        for m in pat.finditer(text):
            a, b = keep[m.start()], keep[m.end() - 1] + 1
            while b < len(view.folded) and unicodedata.category(view.folded[b]) in _NAME_MARKS:
                b += 1  # a combining mark of the last letter (NFD й) belongs to the name
            yield Span(*view.to_original(a, b), "person", "known_name")


_PRIORITY = {"card": 0, "iin": 1, "iban": 2, "api_key": 3, "passport": 4, "password": 5, "otp": 6, "phone": 7,
             "email": 8, "address": 9, "person": 10}  # fmt: skip


def _merge(spans: list[Span]) -> list[Span]:
    """Merge overlapping spans; the longer/higher-priority one decides the type."""
    spans.sort(key=lambda s: (s.start, -(s.end - s.start), _PRIORITY.get(s.type, 99)))
    out: list[Span] = []
    for s in spans:
        if out and s.start < out[-1].end:
            prev = out[-1]
            winner = s if (s.end - s.start, -_PRIORITY.get(s.type, 99)) > (
                prev.end - prev.start, -_PRIORITY.get(prev.type, 99)) else prev  # fmt: skip
            out[-1] = Span(min(prev.start, s.start), max(prev.end, s.end), winner.type, winner.detector,
                           prev.types | s.types)  # fmt: skip
            continue
        out.append(s)
    return out


def _subtract(span: Span, cuts: list[Span], text: str) -> list[Span]:
    """`span` minus the (sorted, disjoint) `cuts`; whitespace-only remainders are not worth a label."""
    pieces, pos = [], span.start
    first = bisect_right(cuts, pos, key=lambda cut: cut.end)
    for index in range(first, len(cuts)):
        c = cuts[index]
        if c.start >= span.end:
            break
        if c.start > pos:
            pieces.append(Span(pos, c.start, span.type, span.detector, span.merged))
        pos = max(pos, c.end)
    if pos < span.end:
        pieces.append(Span(pos, span.end, span.type, span.detector, span.merged))
    return [p for p in pieces if text[p.start : p.end].strip()]


def _resolve(spans: list[Span], text: str) -> list[Span]:
    """Secrets are resolved first and never absorbed by a longer non-secret span (a card inside an address
    phrase must stay a card: the drop threshold and the index barrier key on the secret class); the other
    types are merged among themselves and keep only what the secrets do not cover."""
    secrets = _merge([s for s in spans if s.type in SECRET_TYPES])
    rest = [p for s in _merge([s for s in spans if s.type not in SECRET_TYPES]) for p in _subtract(s, secrets, text)]
    return sorted([*secrets, *rest], key=lambda s: (s.start, s.end))


_MASK = "\x00"  # not a digit, a separator or a word character: it ends every digit run and token it touches
_MAX_PASSES = 4


def _masked(text: str, spans: Iterable[Span]) -> str:
    chars = list(text)
    for s in spans:
        chars[s.start : s.end] = _MASK * (s.end - s.start)
    return "".join(chars)


def detect_spans(text: str, known_names: Iterable[str] = ()) -> list[Span]:
    """All PII spans, to a fixpoint: a number glued to a neighbour that is itself PII ("<phone> <iin>", an IBAN
    followed by digits) is hidden inside one digit run or token until the neighbour is found, so the found spans are
    masked (same length: offsets stay valid) and the text is scanned again until nothing new turns up."""
    names = tuple(known_names)
    spans: list[Span] = []
    work = text
    for _ in range(_MAX_PASSES):
        view = fold_for_detection(work)
        found = [*_number_spans(view), *_regex_spans(view), *_name_spans(view, names)]
        new = [s for s in found if work[s.start : s.end].strip(_MASK)]  # a span over masked text only is not news
        if not new:
            break
        spans.extend(new)
        work = _masked(work, new)
    return _resolve(spans, text)
