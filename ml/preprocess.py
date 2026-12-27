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

# Kayıtlı bir model yalnızca eğitildiği ön işlemeyle doğru çalışır.
# normalize_text değişirse bu sayıyı artır; eski sürümler uyumsuz sayılır.
PREPROCESS_VERSION = 2

# lower() "İ" harfini "i̇", "I" harfini "i" yapıyor. "ı" da "i" olunca
# "KAZANDINIZ" ile "kazandınız" aynı kelimeye dönüşüyor.
_TR_MAP = str.maketrans({"İ": "i", "ı": "i"})

# SMS'lerin bir kısmı "Bugune ozel" gibi Türkçe karaktersiz yazılıyor. Harfler
# eşitlenmezse model "karaktersiz = spam" kestirmesini öğreniyor.
_ASCII_MAP = str.maketrans("şğüöçâîû", "sguocaiu")


def fold_case(text: str) -> str:
    return text.translate(_TR_MAP).lower()


def fold_ascii(text: str) -> str:
    return fold_case(text).translate(_ASCII_MAP)


def normalize_text(text: str) -> str:
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    t = fold_ascii(text)
    t = _EMAIL_RE.sub(" emailtoken ", t)
    t = _URL_RE.sub(" urltoken ", t)
    t = _MONEY_RE.sub(" moneytoken ", t)
    t = _PHONE_RE.sub(" phonetoken ", t)
    t = _NUMBER_RE.sub(" numtoken ", t)
    t = _REPEAT_RE.sub(r"\1\1\1", t)
    return _SPACE_RE.sub(" ", t).strip()


def normalize_many(texts: Iterable[str]) -> list[str]:
    return [normalize_text(t) for t in texts]
