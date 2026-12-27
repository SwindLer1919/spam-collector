"""Spam türünü anahtar kelimelerle belirler.

Etiketli tür verisi olmadığı için öğrenen bir model değil, okunabilir bir kural listesi.
"""

from __future__ import annotations

import re

from ml.preprocess import fold_ascii

CATEGORIES = {
    "banka": "Banka / hesap",
    "kargo": "Sahte kargo",
    "resmi": "Resmî kurum / borç",
    "bahis": "Bahis / kumar",
    "yatirim": "Yatırım / iş vaadi",
    "odul": "Ödül / çekiliş",
    "kampanya": "Reklam / kampanya",
    "diger": "Diğer",
}

# Kelimeler Türkçe karaktersiz ve kelime başından eşleşir: "kargo" -> "kargonuz".
# Eşitlikte üstteki tür kazanır.
_KEYWORDS = {
    "bahis": "bahis bahse casino slot freespin rulet iddaa kupon banko cevrim jackpot betting "
    "bonusu poker",
    "kargo": "kargo gonderiniz paketiniz teslimat gumruk ptt kurye parcel courier delivery",
    "resmi": "e-devlet edevlet icra haciz dava avukat vergi sgk hgs ceza trafik borcunuz "
    "destek_odemesi destek_parasi",
    "banka": "hesabiniz kartiniz banka mobil_bankacilik sifre iban kredi account bank card_details",
    "yatirim": "yatirim forex borsa bitcoin kripto coin sinyal ek_is evden_calis evden_ek "
    "gunluk_odeme investment",
    "odul": "tebrikler kazandiniz kazandin cekilis odul hediye talihli prize winner won claim "
    "award reward",
    "kampanya": "indirim kampanya firsat sepette magaza taksit bedava ucretsiz tarife sale offer "
    "discount free",
}
_PATTERNS = {
    name: [re.compile(r"\b" + re.escape(w).replace("_", " ")) for w in words.split()]
    for name, words in _KEYWORDS.items()
}


def detect_category(text: str) -> str:
    folded = fold_ascii(text)
    scores = {name: sum(bool(p.search(folded)) for p in ps) for name, ps in _PATTERNS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] else "diger"
