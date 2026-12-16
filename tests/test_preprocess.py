import pytest

from ml.preprocess import normalize_text


@pytest.mark.parametrize(
    ("raw", "expected_token"),
    [
        ("visit http://example.com/win now", "urltoken"),
        ("go to www.prize.net", "urltoken"),
        ("tıkla bit.ly/abc", "urltoken"),
        ("mail me at a.b@example.org", "emailtoken"),
        ("you won £1000", "moneytoken"),
        ("5000 TL kazandınız", "moneytoken"),
        ("call 09061701461", "phonetoken"),
        ("ara 0850 123 45 67", "phonetoken"),
        ("only 3 left", "numtoken"),
    ],
)
def test_placeholders(raw, expected_token):
    assert expected_token in normalize_text(raw)


@pytest.mark.parametrize("raw", ["ok.come home now", "see you.try again", "evet.trafik var"])
def test_missing_space_after_period_is_not_url(raw):
    assert "urltoken" not in normalize_text(raw)


def test_turkish_dotless_i_matches_across_case():
    assert normalize_text("KAZANDINIZ TIKLAYIN") == normalize_text("kazandınız tıklayın")


def test_lowercase_and_turkish_dotted_i():
    assert normalize_text("İSTANBUL Merhaba") == "istanbul merhaba"


def test_repeated_chars_collapsed_and_whitespace():
    assert normalize_text("WIN!!!!!!!   now") == "win!!! now"


@pytest.mark.parametrize("value", [None, "", "   ", 123])
def test_non_string_and_empty_inputs(value):
    assert isinstance(normalize_text(value), str)
