from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterable
from contextlib import contextmanager
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from ml.categories import detect_category
from ml.preprocess import fold_case

SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    text             TEXT    NOT NULL,
    predicted_label  TEXT,
    spam_probability REAL,
    user_label       TEXT CHECK (user_label IN ('spam', 'ham')),
    source           TEXT    NOT NULL DEFAULT 'classify',
    created_at       TEXT    NOT NULL,
    labeled_at       TEXT
);
CREATE INDEX IF NOT EXISTS idx_messages_created ON messages(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_messages_user_label ON messages(user_label);
CREATE TABLE IF NOT EXISTS sync_state (
    source     TEXT PRIMARY KEY,
    cursor     TEXT,
    last_sync  TEXT,
    last_error TEXT
);
"""

# sonradan eklenen sütunlar; eski veritabanları açılışta güncellenir
_ADDED_COLUMNS = {
    "user_category": "TEXT",
    "sender": "TEXT",
    "external_id": "TEXT",
    "received_at": "TEXT",
}
_ADDED_INDEX = (
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_messages_external "
    "ON messages(source, external_id) WHERE external_id IS NOT NULL"
)

_COLUMNS = (
    "id, text, predicted_label, spam_probability, user_label, user_category, source, sender, "
    "received_at, created_at, labeled_at"
)
_LABEL = "COALESCE(user_label, predicted_label)"
_DATE = "COALESCE(received_at, created_at)"
_INSERT = (
    "INSERT OR IGNORE INTO messages (text, predicted_label, spam_probability, user_label, "
    "user_category, source, sender, external_id, received_at, created_at, labeled_at) "
    "VALUES (:text, :predicted_label, :spam_probability, :user_label, :user_category, :source, "
    ":sender, :external_id, :received_at, :created_at, :labeled_at)"
)

# "Yüksek" güven dışında kalan olasılıklar (bkz. classifier.confidence_level)
UNCERTAIN_LOW, UNCERTAIN_HIGH = 0.15, 0.85


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _row_values(message: dict[str, Any]) -> dict[str, Any]:
    now = _now()
    defaults = dict.fromkeys(
        ("predicted_label", "spam_probability", "user_label", "user_category")
        + ("sender", "external_id", "received_at")
    )
    return {
        **defaults,
        "source": "classify",
        "created_at": now,
        "labeled_at": now if message.get("user_label") else None,
        **message,
    }


class MessageStore:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._conn() as conn:
            conn.executescript(SCHEMA)
            existing = {r["name"] for r in conn.execute("PRAGMA table_info(messages)")}
            for name, kind in _ADDED_COLUMNS.items():
                if name not in existing:
                    conn.execute(f"ALTER TABLE messages ADD COLUMN {name} {kind}")
            conn.execute(_ADDED_INDEX)

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        # SQLite'ın LIKE'ı Türkçe harflerde büyük/küçük ayrımını bilmiyor
        conn.create_function("fold_case", 1, fold_case, deterministic=True)
        conn.create_function("detect_category", 1, detect_category, deterministic=True)
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def add(
        self,
        text: str,
        predicted_label: str | None = None,
        spam_probability: float | None = None,
        user_label: str | None = None,
        source: str = "classify",
    ) -> dict[str, Any]:
        values = _row_values(
            {
                "text": text,
                "predicted_label": predicted_label,
                "spam_probability": spam_probability,
                "user_label": user_label,
                "source": source,
            }
        )
        with self._lock, self._conn() as conn:
            cur = conn.execute(_INSERT, values)
            row = conn.execute(
                f"SELECT {_COLUMNS} FROM messages WHERE id = ?", (cur.lastrowid,)
            ).fetchone()
        return dict(row)

    def add_many(self, messages: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
        """Mesajları ekler, daha önce çekilmiş olanları atlar. Yeni eklenenleri döndürür."""
        added = []
        with self._lock, self._conn() as conn:
            for message in messages:
                if conn.execute(_INSERT, _row_values(message)).rowcount > 0:
                    added.append(message)
        return added

    def get(self, message_id: int) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute(
                f"SELECT {_COLUMNS} FROM messages WHERE id = ?", (message_id,)
            ).fetchone()
        return dict(row) if row else None

    def set_label(
        self, message_id: int, label: str, category: str | None = None
    ) -> dict[str, Any] | None:
        with self._lock, self._conn() as conn:
            # tür verilmediyse eskisi kalır; normal mesajın türü olmaz
            conn.execute(
                "UPDATE messages SET user_label = :label, labeled_at = :now, user_category = "
                "CASE WHEN :label = 'spam' THEN COALESCE(:category, user_category) END "
                "WHERE id = :id",
                {"label": label, "category": category, "now": _now(), "id": message_id},
            )
        return self.get(message_id)

    def delete(self, message_id: int) -> bool:
        with self._lock, self._conn() as conn:
            cur = conn.execute("DELETE FROM messages WHERE id = ?", (message_id,))
        return cur.rowcount > 0

    def list(
        self,
        limit: int | None = 50,
        offset: int = 0,
        label: str | None = None,
        labeled: bool | None = None,
        q: str | None = None,
        category: str | None = None,
        uncertain: bool = False,
    ) -> tuple[list[dict[str, Any]], int]:
        where, params = [], []
        if label:
            # kullanıcı etiketi varsa o, yoksa tahmin
            where.append(f"{_LABEL} = ?")
            params.append(label)
        if labeled is True:
            where.append("user_label IS NOT NULL")
        elif labeled is False:
            where.append("user_label IS NULL")
        if uncertain:
            where.append("user_label IS NULL AND spam_probability > ? AND spam_probability < ?")
            params += [UNCERTAIN_LOW, UNCERTAIN_HIGH]
        if category:
            where.append(f"{_LABEL} = 'spam'")
            where.append("COALESCE(user_category, detect_category(text)) = ?")
            params.append(category)
        if q:
            where.append("instr(fold_case(text), ?) > 0")
            params.append(fold_case(q))
        clause = f"WHERE {' AND '.join(where)}" if where else ""
        order = "ABS(spam_probability - 0.5), " if uncertain else ""
        with self._conn() as conn:
            total = conn.execute(f"SELECT COUNT(*) FROM messages {clause}", params).fetchone()[0]
            rows = conn.execute(
                f"SELECT {_COLUMNS} FROM messages {clause} "
                f"ORDER BY {order}{_DATE} DESC, id DESC LIMIT ? OFFSET ?",
                [*params, -1 if limit is None else limit, offset],
            ).fetchall()
        return [dict(r) for r in rows], total

    def stats(self) -> dict[str, int]:
        with self._conn() as conn:
            row = conn.execute(
                """
                SELECT
                  COUNT(*)                                                    AS total,
                  SUM(COALESCE(user_label, predicted_label) = 'spam')         AS spam,
                  SUM(COALESCE(user_label, predicted_label) = 'ham')          AS ham,
                  SUM(user_label IS NOT NULL)                                 AS labeled,
                  SUM(user_label IS NOT NULL AND predicted_label IS NOT NULL
                      AND user_label != predicted_label)                      AS corrections,
                  SUM(user_label IS NULL AND spam_probability > ?
                      AND spam_probability < ?)                               AS uncertain
                FROM messages
                """,
                (UNCERTAIN_LOW, UNCERTAIN_HIGH),
            ).fetchone()
        return {k: int(row[k] or 0) for k in row.keys()}

    def timeline(self, weeks: int = 12, today: date | None = None) -> list[dict[str, Any]]:
        """Pazartesiden başlayan haftalara göre sayılar; mesajsız haftalar da listede yer alır."""
        today = today or datetime.now().astimezone().date()
        this_week = today - timedelta(days=today.weekday())
        first = this_week - timedelta(weeks=weeks - 1)
        keys = ("total", "spam", "ham", "labeled", "corrections")
        result = {first + timedelta(weeks=i): dict.fromkeys(keys, 0) for i in range(weeks)}
        with self._conn() as conn:
            rows = conn.execute(
                f"SELECT {_DATE} AS at, {_LABEL} AS label, user_label, predicted_label "
                f"FROM messages WHERE {_DATE} >= ?",
                ((first - timedelta(days=1)).isoformat(),),  # saat farkı payı
            ).fetchall()
        for r in rows:
            day = datetime.fromisoformat(r["at"]).astimezone().date()
            bucket = result.get(day - timedelta(days=day.weekday()))
            if bucket is None:
                continue
            bucket["total"] += 1
            if r["label"]:
                bucket[r["label"]] += 1
            if r["user_label"] and r["predicted_label"]:
                bucket["labeled"] += 1
                bucket["corrections"] += r["user_label"] != r["predicted_label"]
        return [{"week": week.isoformat(), **counts} for week, counts in result.items()]

    def unlabeled(self) -> list[tuple[int, str]]:
        with self._conn() as conn:
            rows = conn.execute("SELECT id, text FROM messages WHERE user_label IS NULL").fetchall()
        return [(r["id"], r["text"]) for r in rows]

    def update_predictions(self, rows: Iterable[tuple[str, float, int]]) -> None:
        with self._lock, self._conn() as conn:
            # hesap sürerken etiketlenen mesajın eski tahmini korunur
            conn.executemany(
                "UPDATE messages SET predicted_label = ?, spam_probability = ? "
                "WHERE id = ? AND user_label IS NULL",
                rows,
            )

    def label_by_text(self) -> dict[str, tuple[int, str | None]]:
        with self._conn() as conn:
            rows = conn.execute("SELECT id, text, user_label FROM messages").fetchall()
        return {r["text"]: (r["id"], r["user_label"]) for r in rows}

    def sync_state(self, source: str) -> dict[str, Any]:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM sync_state WHERE source = ?", (source,)).fetchone()
            total = conn.execute(
                "SELECT COUNT(*) FROM messages WHERE source = ?", (source,)
            ).fetchone()[0]
        state = dict(row) if row else {"cursor": None, "last_sync": None, "last_error": None}
        return {**state, "total": total}

    def save_sync(self, source: str, cursor: str | None, error: str | None = None) -> None:
        with self._lock, self._conn() as conn:
            # hata olursa imleç ve son başarılı zaman değişmez
            conn.execute(
                "INSERT INTO sync_state (source, cursor, last_sync, last_error) "
                "VALUES (:source, :cursor, :now, :error) ON CONFLICT(source) DO UPDATE SET "
                "cursor = COALESCE(:cursor, cursor), last_error = :error, "
                "last_sync = COALESCE(:now, last_sync)",
                {
                    "source": source,
                    "cursor": cursor,
                    "error": error,
                    "now": None if error else _now(),
                },
            )
