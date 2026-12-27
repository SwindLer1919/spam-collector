"""Koleksiyonun CSV olarak dışa ve içe aktarılması."""

from __future__ import annotations

import csv
import io
from typing import Any

from ml.categories import CATEGORIES
from ml.preprocess import fold_ascii

MAX_ROWS = 10000
FIELDS = ["text", "label", "category", "predicted_label", "spam_probability"]
FIELDS += ["source", "sender", "date"]

_TEXT_NAMES = ("text", "message", "mesaj", "metin", "sms")
_LABEL_NAMES = ("label", "etiket", "grouptext", "group", "class")
_CATEGORY_NAMES = ("category", "tur", "kategori")
_LABELS = {
    **dict.fromkeys(("spam", "1", "istenmeyen"), "spam"),
    **dict.fromkeys(("ham", "0", "normal"), "ham"),
}
# Excel bu karakterlerle başlayan hücreyi formül olarak çalıştırır
_FORMULA = ("=", "+", "-", "@", "\t", "\r")


class CsvError(ValueError):
    pass


def _escape(value: Any) -> Any:
    return f"'{value}" if isinstance(value, str) and value.startswith(_FORMULA) else value


def _unescape(value: str) -> str:
    return value[1:] if value.startswith("'") and value[1:].startswith(_FORMULA) else value


def export_csv(rows: list[dict[str, Any]]) -> str:
    out = io.StringIO()
    writer = csv.DictWriter(out, FIELDS, delimiter=";", lineterminator="\r\n")
    writer.writeheader()
    for r in rows:
        values = {
            **{k: r.get(k) for k in FIELDS},
            "label": r["user_label"],
            "category": r["user_category"],
            "date": r["received_at"] or r["created_at"],
        }
        writer.writerow({k: _escape(v) for k, v in values.items()})
    return "\ufeff" + out.getvalue()  # Excel Türkçe harfleri BOM ile tanıyor


def _find(header: list[str], names: tuple[str, ...]) -> int | None:
    folded = [fold_ascii(h).strip() for h in header]
    return next((folded.index(n) for n in names if n in folded), None)


def parse_csv(content: str, max_text: int = 5000) -> tuple[list[dict[str, Any]], int]:
    """(satırlar, atlanan satır sayısı) döndürür. Etiketi boş satırlar kabul edilir."""
    content = content.lstrip("\ufeff")
    first_line = content.partition("\n")[0]
    delimiter = max(";,\t", key=first_line.count)
    try:
        rows = list(csv.reader(io.StringIO(content, newline=""), delimiter=delimiter))
    except csv.Error as exc:
        raise CsvError(f"CSV okunamadı: {exc}") from exc
    text_col = _find(rows[0], _TEXT_NAMES) if rows else None
    if text_col is None:
        raise CsvError("İlk satırda “text” ya da “mesaj” adlı bir sütun olmalı")
    if len(rows) - 1 > MAX_ROWS:
        raise CsvError(f"Tek seferde en fazla {MAX_ROWS} satır yüklenebilir")
    label_col = _find(rows[0], _LABEL_NAMES)
    category_col = _find(rows[0], _CATEGORY_NAMES)

    parsed, skipped = [], 0
    for row in rows[1:]:

        def cell(i: int | None, row: list[str] = row) -> str:
            return _unescape(row[i]).strip() if i is not None and i < len(row) else ""

        text, raw_label = cell(text_col)[:max_text], fold_ascii(cell(label_col))
        if not text or (raw_label and raw_label not in _LABELS):
            skipped += bool(row)  # tamamen boş satırlar sayılmaz
            continue
        label = _LABELS.get(raw_label)
        category = cell(category_col)
        keep = label == "spam" and category in CATEGORIES
        parsed.append({"text": text, "label": label, "category": category if keep else None})
    return parsed, skipped
