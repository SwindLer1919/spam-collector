"""Mesajdaki linkleri yalnızca adreslerine bakarak inceler; hiçbir siteye bağlanmaz."""

from __future__ import annotations

import ipaddress
import re
from typing import Any
from urllib.parse import urlsplit

from ml.preprocess import fold_ascii

_LINK_RE = re.compile(
    r"https?://[^\s<>\"']+"
    r"|(?<![@\w.-])(?:[\w-]+\.)+"
    r"(?:com|net|org|co|tr|ly|info|biz|xyz|top|site|online|club|link|icu|vip|shop|gd|io|me)"
    r"\b(?![\w.-]*@)(?:/[^\s<>\"']*)?",
    re.I,
)
_SHORTENERS = {
    "bit.ly", "t.co", "goo.gl", "tinyurl.com", "is.gd", "cutt.ly", "t.ly", "ow.ly", "rb.gy",
    "shorturl.at", "tiny.cc", "s.id", "rebrand.ly", "buff.ly",
}  # fmt: skip
_RISKY_TLDS = {"xyz", "top", "icu", "vip", "club", "site", "online", "click", "biz", "shop"}
_SECOND_LEVEL = {"com", "gov", "org", "net", "edu", "bel", "k12", "gen", "av", "web", "co"}

# marka -> resmî alan adları
_BRANDS = {
    "garanti": {"garantibbva.com.tr", "garanti.com.tr"},
    "garantibbva": {"garantibbva.com.tr"},
    "isbank": {"isbank.com.tr"},
    "ziraat": {"ziraatbank.com.tr"},
    "akbank": {"akbank.com", "akbank.com.tr"},
    "yapikredi": {"yapikredi.com.tr"},
    "vakifbank": {"vakifbank.com.tr"},
    "halkbank": {"halkbank.com.tr"},
    "denizbank": {"denizbank.com"},
    "enpara": {"enpara.com"},
    "papara": {"papara.com"},
    "ptt": {"ptt.gov.tr", "pttavm.com"},
    "edevlet": {"turkiye.gov.tr"},
    "hgs": {"ptt.gov.tr"},
    "sgk": {"sgk.gov.tr"},
    "trendyol": {"trendyol.com", "ty.gl"},
    "hepsiburada": {"hepsiburada.com"},
    "sahibinden": {"sahibinden.com"},
    "yurtici": {"yurticikargo.com"},
    "aras": {"araskargo.com.tr"},
    "turkcell": {"turkcell.com.tr"},
    "vodafone": {"vodafone.com.tr", "vodafone.com"},
    "netflix": {"netflix.com"},
    "instagram": {"instagram.com"},
    "whatsapp": {"whatsapp.com"},
    "paypal": {"paypal.com"},
    "apple": {"apple.com"},
    "google": {"google.com", "google.com.tr"},
}
_LOOKALIKE = str.maketrans("013457", "oieast")


def registered_domain(host: str) -> str:
    parts = host.split(".")
    if len(parts) >= 3 and parts[-1] == "tr" and parts[-2] in _SECOND_LEVEL:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def _one_edit_apart(a: str, b: str) -> bool:
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    return a[i + 1 :] == b[i + 1 :] or a[i + 1 :] == b[i:] or a[i:] == b[i + 1 :]


def _impersonated_brand(host: str) -> str | None:
    domain = registered_domain(host)
    words = re.split(r"[.-]", fold_ascii(host))
    if any(domain in official for official in _BRANDS.values()):
        return None
    for brand in _BRANDS:
        for word in words:
            plain = word.translate(_LOOKALIKE)
            # kısa markalar başka kelimelerin içinde geçebilir ("garantili"): tam kelime olmalı
            if brand in (word, plain) or (len(brand) >= 8 and brand in plain):
                return brand
            if len(brand) >= 7 and _one_edit_apart(plain, brand):
                return brand
    return None


def analyze_link(url: str) -> dict[str, Any]:
    warnings: list[str] = []
    try:
        parts = urlsplit(url if "://" in url else f"http://{url}")
        host = (parts.hostname or "").rstrip(".")
    except ValueError:
        return {"url": url, "domain": "", "risk": "yüksek", "warnings": ["Adres bozuk yazılmış"]}

    risky = False
    try:
        ipaddress.ip_address(host)
        warnings.append("Alan adı yerine IP adresi kullanılmış")
        risky, domain = True, host
    except ValueError:
        domain = registered_domain(host)

    if brand := _impersonated_brand(host):
        warnings.append(f"“{brand}” adını kullanıyor ama resmî adresi değil")
        risky = True
    if "@" in parts.netloc:
        warnings.append("Gerçek adresi gizleyen @ işareti var")
        risky = True
    if "xn--" in host or not host.isascii():
        warnings.append("Alan adında benzer görünen özel harfler olabilir")
        risky = True
    if domain in _SHORTENERS:
        warnings.append("Kısaltılmış link, nereye gittiği görünmüyor")
    if host.rsplit(".", 1)[-1] in _RISKY_TLDS:
        warnings.append("Dolandırıcılıkta sık kullanılan bir uzantı")

    risk = "yüksek" if risky else "orta" if warnings else "düşük"
    return {"url": url, "domain": domain, "risk": risk, "warnings": warnings}


def analyze_links(text: str, limit: int = 10) -> list[dict[str, Any]]:
    found = dict.fromkeys(m.group().rstrip(".,;:!?)]}…") for m in _LINK_RE.finditer(text))
    return [analyze_link(u) for u in list(found)[:limit]]
