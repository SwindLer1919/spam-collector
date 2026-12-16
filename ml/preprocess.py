from __future__ import annotations

import re
from collections.abc import Iterable

_TLDS = r"com|net|org|co|tr|ly|info|biz|xyz"
# uzantıdan sonraki \b olmadan "ok.come" gibi bitişik cümleler link sanılıyor
_URL_RE = re.compile(rf"(https?://\S+|www\.\S+|\b[\w-]+\.(?:{_TLDS})\b(?:/\S*)?)", re.I)
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_CURRENCIES = r"tl|try|usd|eur|gbp|pounds?|dollars?|lira"
_MONEY_RE = re.compile(rf"([£$€₺]\s?\d[\d.,]*|\d[\d.,]*\s?(?:{_CURRENCIES})\b)", re.I)
_PHONE_RE = re.compile(r"(?:\+?\d[\d\s-]{7,}\d)")
_NUMBER_RE = re.compile(r"\b\d+\b")
_REPEAT_RE = re.compile(r"(.)\1{3,}")
_SPACE_RE = re.compile(r"\s+")

# lower() "İ" harfini "i̇", "I" harfini "i" yapıyor. "ı" da "i" olunca
# "KAZANDINIZ" ile "kazandınız" aynı kelimeye dönüşüyor.
_TR_MAP = str.maketrans({"İ": "i", "ı": "i"})


def fold_case(text: str) -> str:
    return text.translate(_TR_MAP).lower()


def normalize_text(text: str) -> str:
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    t = fold_case(text)
    t = _EMAIL_RE.sub(" emailtoken ", t)
    t = _URL_RE.sub(" urltoken ", t)
    t = _MONEY_RE.sub(" moneytoken ", t)
    t = _PHONE_RE.sub(" phonetoken ", t)
    t = _NUMBER_RE.sub(" numtoken ", t)
    t = _REPEAT_RE.sub(r"\1\1\1", t)
    return _SPACE_RE.sub(" ", t).strip()


def normalize_many(texts: Iterable[str]) -> list[str]:
    return [normalize_text(t) for t in texts]
