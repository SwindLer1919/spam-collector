"""iPhone SMS'lerini Mac'teki Mesajlar uygulamasının veritabanından salt okunur çeker."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

from backend.sources.base import Batch, Incoming, SourceError

APPLE_EPOCH = datetime(2001, 1, 1, tzinfo=UTC)
BATCH = 500

_QUERY = """
SELECT m.ROWID AS rowid, m.guid, m.text, m.attributedBody AS body, m.date, h.id AS sender
FROM message m LEFT JOIN handle h ON h.ROWID = m.handle_id
WHERE m.ROWID > ? AND m.date >= ? AND m.is_from_me = 0
  AND COALESCE(m.associated_message_type, 0) = 0 AND m.service IN ({services})
ORDER BY m.ROWID LIMIT ?
"""


def decode_attributed_body(blob: bytes | None) -> str:
    """Yeni macOS sürümleri metni `text` yerine NSAttributedString arşivinde tutuyor."""
    if not blob:
        return ""
    start = blob.find(b"NSString")
    start = blob.find(b"+", start) + 1 if start >= 0 else 0
    if start <= 0 or start >= len(blob):
        return ""
    size, start = blob[start], start + 1
    if size in (0x81, 0x82):  # uzunluk sonraki 2 ya da 4 baytta
        width = 2 if size == 0x81 else 4
        size, start = int.from_bytes(blob[start : start + width], "little"), start + width
    return blob[start : start + size].decode("utf-8", errors="replace")


def _to_iso(value: int) -> str:
    # eski sürümler saniye, yenileri nanosaniye tutuyor
    seconds = value / 1e9 if value > 1e11 else value
    return (APPLE_EPOCH + timedelta(seconds=seconds)).isoformat(timespec="seconds")


class IMessageSource:
    name = "imessage"
    title = "iPhone SMS"

    def __init__(self, db_path: Path, services: list[str], initial_days: int = 7):
        self.db_path = Path(db_path).expanduser()
        self.services = services
        self.initial_days = initial_days

    def fetch(self, cursor: str | None) -> Batch:
        try:
            conn = sqlite3.connect(f"{self.db_path.resolve().as_uri()}?mode=ro", uri=True)
            try:
                conn.row_factory = sqlite3.Row
                return self._read(conn, cursor)
            finally:
                conn.close()
        except (sqlite3.Error, OSError) as exc:
            raise SourceError(
                "Mesajlar veritabanı okunamadı. Sistem Ayarları > Gizlilik ve Güvenlik > "
                f"Tam Disk Erişimi iznini kontrol edin. ({exc})"
            ) from exc

    def _read(self, conn: sqlite3.Connection, cursor: str | None) -> Batch:
        since = 0
        if cursor is None:
            start = datetime.now(UTC) - timedelta(days=self.initial_days)
            since = int((start - APPLE_EPOCH).total_seconds() * 1e9)
        # sorgu sırasında gelen mesaj atlanmasın diye üst sınır önce okunuyor
        newest = conn.execute("SELECT COALESCE(MAX(ROWID), 0) FROM message").fetchone()[0]
        query = _QUERY.format(services=",".join("?" * len(self.services)))
        rows = conn.execute(query, (int(cursor or 0), since, *self.services, BATCH)).fetchall()
        messages = []
        for r in rows:
            text = (r["text"] or decode_attributed_body(r["body"])).replace("\ufffc", "").strip()
            if text:
                messages.append(Incoming(r["guid"], text, _to_iso(r["date"]), r["sender"]))
        more = len(rows) == BATCH
        last = rows[-1]["rowid"] if rows else 0
        # ilk okuma birden çok parçaysa ROWID sırası tarih sırasıyla aynı kabul edilir
        return Batch(str(last if more else max(newest, last, int(cursor or 0))), messages, more)
