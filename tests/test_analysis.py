import pytest

from ml.categories import CATEGORIES, detect_category
from ml.links import analyze_links


@pytest.mark.parametrize(
    ("text", "category"),
    [
        ("Hesabınız askıya alındı, şifrenizi girin", "banka"),
        ("KARGONUZ TESLİM EDİLEMEDİ", "kargo"),
        ("Hakkınızda icra takibi başlatıldı", "resmi"),
        ("Çevrimsiz deneme bonusu, casino", "bahis"),
        ("Bitcoin ile kazanç", "yatirim"),
        ("Tebrikler, çekilişi kazandınız", "odul"),
        ("Mağazada %50 indirim", "kampanya"),
        ("Naber", "diger"),
    ],
)
def test_categories(text, category):
    assert detect_category(text) == category
    assert category in CATEGORIES


@pytest.mark.parametrize(
    ("text", "risk"),
    [
        ("bilgi için https://www.garantibbva.com.tr/kampanya", "düşük"),
        ("tıkla garanti-bonus.xyz", "yüksek"),
        ("http://garantibbva.com.tr.giris.co/x", "yüksek"),
        ("ptt-kargo.top/tr", "yüksek"),
        ("trendy0l.com", "yüksek"),
        ("http://192.168.4.5/giris", "yüksek"),
        ("http://garantibbva.com.tr@kotu.com", "yüksek"),
        ("bit.ly/abc", "orta"),
        ("garantili.com", "düşük"),
    ],
)
def test_link_risk(text, risk):
    (link,) = analyze_links(text)
    assert link["risk"] == risk, link


def test_plain_text_and_emails_are_not_links():
    assert analyze_links("ok.come home, saat 10.30, ali@example.com") == []


def test_link_punctuation_and_repeats():
    links = analyze_links("Bak: https://example.com/a. Yine https://example.com/a!")
    assert [x["url"] for x in links] == ["https://example.com/a"]


def test_broken_url_does_not_crash():
    assert analyze_links("http://[bozuk/adres")[0]["risk"] == "yüksek"
