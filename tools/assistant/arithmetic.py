"""Exact answers to what a program computes better than a language model: expressions, percentages, roots, GCD, LCM, mean, median, mode, range."""

from __future__ import annotations

import math
import re
import statistics
from decimal import Decimal
from fractions import Fraction

N = r"(\d+(?:[.,]\d+)?)"
SUMS = (  # one operation on two numbers, in words
    ("×", rf"{N}\s*(?:умножить|умножь|помножить) на\s*{N}", rf"{N}-\w+ {N}-\w+ көбейт"),
    ("+", rf"{N}\s*(?:плюс|қосу)\s*{N}", rf"{N}-\w+ {N}-\w+ қос(?:са|у)"),
    ("−", rf"{N}\s*(?:минус|азайту)\s*{N}", rf"{N}-\w+ {N}-\w+ (?:алса|азайт)"),
    ("÷", rf"{N}\s*(?:разделить|раздели|поделить) на\s*{N}", rf"{N}-\w+ {N}-\w+ бөл(?:се|у)"),
)
PERCENT = (rf"{N}\s*(?:%|процент\w*)\s+(?:от|из)\s+(?:числа\s+)?{N}(?![\d,.]*\s*%)", rf"{N}(?:-?[а-яәғқңөұүһі]+)?\s+(?:санының\s+)?{N}\s*(?:%|пайыз|процент)")
ROOT = (rf"(?:корень (?:квадратный )?из|квадратный корень из|√)\s*(?:числа\s+)?{N}", rf"{N}(?:-?[а-яәғқңөұүһі]+)?\s+(?:санының\s+)?(?:квадрат )?түбірі")


def only_mode(values: list[Fraction]) -> Fraction:
    """ValueError when several numbers are equally frequent."""
    found = statistics.multimode(values)
    if len(found) != 1:
        raise ValueError(values)
    return found[0]


SERIES = (  # sign, words, function; only for a question that lists the numbers
    ("НОД", r"\bнод\b|наибольш\w+ общ\w+ делител|ең үлкен ортақ бөлгіш|\bеүоб\b", lambda v: Fraction(math.gcd(*v))),
    ("НОК", r"\bнок\b|наименьш\w+ общ\w+ кратн|ең кіші ортақ еселі|\bекое\b", lambda v: Fraction(math.lcm(*v))),
    ("медиана", r"медиан", statistics.median),
    ("мода", r"\bмод[аеуы]\w*", lambda v: only_mode(v)),
    ("размах", r"размах|(?:қатардың|сандардың) (?:құлаш\w*|өзгеріс ауқым\w*)", lambda v: max(v) - min(v)),
    ("среднее", r"средн\w+ арифметическ|арифметикалық орта", lambda v: sum(v, Fraction()) / len(v)),
)
ASKS = re.compile(r"сколько будет|чему рав\w+|вычисли\w*|посчитай\w*|найди\w*|значение|выражени\w*|неше(?: болады)?|нешеге тең|есепте\w*|қанша|болады|мәнін|та[бп]\w*|өрнек\w*|тең|[?=:.\s]")
PLAIN = re.compile(  # words that do not change what is asked; any other word leaves the question to the model
    r"чис\w+|числов\w+|ряд\w*|определите|определи|найдите|найди|назови\w*|вычисли\w*|посчитай\w*|каков\w*|чему|равен|равна|равно|сколько|будет|это|и|для|от|из|"
    r"сан\w*|қатар\w*|мен|бен|пен|және|та[бп]\w*|анықта\w*|есепте\w*|неше\w*|нешеге|қанша|қандай|болады|тең|нің|ның|тің|тың|дің|дың|ні|ны|ті|ты|ді|ды|і|ы|ін|ын|ін\w*|квадратный",
)
TOKEN = re.compile(r"\d+(?:[.,]\d+)?|\*\*|[-+*/^()]")


def nothing_else(text: str, pattern: str) -> bool:
    return all(PLAIN.fullmatch(w) for w in re.findall("[a-zа-яёәғқңөұүһі]+", re.sub(pattern + r"[а-яәғқңөұүһі]*", " ", text, count=1)))


def number(text: str) -> Fraction:
    return Fraction(text.replace(",", "."))


def shown(value: Fraction) -> tuple[str, str]:
    """"=" or "≈" and the number: in full when it ends within ten decimals, else with four."""
    places = 10 if round(value, 10) == value else 4
    short = round(value, places)
    text = str(short.numerator) if short.denominator == 1 else f"{Decimal(short.numerator) / short.denominator:.{places}f}".rstrip("0").replace(".", ",")
    return "=" if short == value else "≈", text.replace("-", "−")


def evaluate(text: str) -> Fraction:
    """+ − × ÷ ^ and brackets with the usual precedence; ValueError for anything else."""
    tokens = TOKEN.findall(text)
    if "".join(tokens) != re.sub(r"\s", "", text):
        raise ValueError(text)

    def take() -> str:
        if not tokens:
            raise ValueError(text)
        return tokens.pop(0)

    def atom() -> Fraction:
        token = take()
        if token == "-":
            return -power()
        if token == "(":
            value = total()
            if take() != ")":
                raise ValueError(text)
            return value
        return number(token)  # ValueError for an operator out of place

    def power() -> Fraction:
        value = atom()
        if tokens and tokens[0] in ("^", "**"):
            take()
            exponent = power()
            if exponent.denominator != 1 or abs(exponent) > 64 or abs(value) > 10**6:
                raise ValueError(text)
            value **= int(exponent)
        return value

    def product() -> Fraction:
        value = power()
        while tokens and tokens[0] in "*/":
            value = value * power() if take() == "*" else value / power()
        return value

    def total() -> Fraction:
        value = product()
        while tokens and tokens[0] in "+-":
            value = value + product() if take() == "+" else value - product()
        return value

    result = total()
    if tokens:
        raise ValueError(text)
    return result


def expression(text: str) -> str:
    """The question with its words taken away, when only an expression with an operation is left."""
    text = re.sub(r"(?<=[\d)])\s*[xх]\s*(?=[\d(])", "*", text)
    text = text.translate(str.maketrans({"×": "*", "·": "*", "÷": "/", "−": "-", "–": "-"}))
    text = re.sub(r"(?<=[\d)])\s*:\s*(?=[\d(])", "/", text)
    text = re.sub(r"(?<!\d)[.]|[.](?!\d)", " ", text)
    text = re.sub(ASKS.pattern.replace(r".\s]", r"]"), " ", text).strip(" ,")
    return text if re.search(r"[\d)]\s*(?:[-+/^]|\*\*?)\s*[-(\d]", text) and not re.search(r"\d\s+\d", text) else ""


def calculation(question: str) -> str:
    """"347 × 286 = 99242", or "" when the question is not a plain calculation."""
    text = question.lower().replace("\xa0", " ").strip()
    try:
        if (written := expression(text)) and not re.fullmatch(r"\d{4}\s*-\s*\d{4}", written):
            sign, value = shown(evaluate(written))
            pretty = re.sub(r"\s*([-+*/])\s*", r" \1 ", written.replace("**", "^")).strip().replace("( - ", "(-").replace("*", "×").replace("/", "÷").replace("-", "−")
            return f"{pretty} {sign} {value}"
    except (ValueError, ZeroDivisionError):
        return ""
    found = re.findall(r"(?<![\d,.])-?\d+(?:[.,]\d+)?", text)
    if len(found) == 2:
        for sign, *patterns in SUMS:
            for pattern in patterns:
                if m := re.search(pattern, text):
                    a, b = number(m[1]), number(m[2])
                    if sign == "÷" and not b:
                        return ""
                    equal, value = shown({"×": lambda: a * b, "+": lambda: a + b, "−": lambda: a - b, "÷": lambda: a / b}[sign]())  # noqa: B023
                    return f"{m[1]} {sign} {m[2]} {equal} {value}"
        for i, pattern in enumerate(PERCENT):
            if (m := re.search(pattern, text)) and nothing_else(text, pattern):
                part, whole = (m[1], m[2]) if i == 0 else (m[2], m[1])
                equal, value = shown(number(part) * number(whole) / 100)
                return f"{whole} × {part}% {equal} {value}"
    if len(found) == 1:
        for pattern in ROOT:
            if (m := re.search(pattern, text)) and nothing_else(text, pattern):
                equal, value = shown(Fraction(math.isqrt(int(x)) if (x := number(m[1])).denominator == 1 and math.isqrt(int(x)) ** 2 == x else math.sqrt(x)))
                return f"√{m[1]} {equal} {value}"
    listed = [w for w in re.findall(r"(?<![\w·*/^])-?\d+(?:,\d+)?(?![\d·*/^])", text) if w]
    kinds = [(name, function) for name, pattern, function in SERIES if re.search(pattern, text) and nothing_else(text, f"(?:{pattern})")]
    if len(kinds) == 1 and 2 <= len(listed) == len(found):
        name, function = kinds[0]
        values = [number(x) for x in listed]
        if name in ("НОД", "НОК"):
            if any(v.denominator != 1 or v <= 0 for v in values):
                return ""
            values = [int(v) for v in values]  # type: ignore[misc]
        try:
            equal, value = shown(Fraction(function(values)))
        except ValueError:
            return ""
        return f"{name} ({'; '.join(listed)}) {equal} {value}"
    return ""
