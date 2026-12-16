from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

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
"""

_COLUMNS = "id, text, predicted_label, spam_probability, user_label, source, created_at, labeled_at"


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class MessageStore:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._conn() as conn:
            conn.executescript(SCHEMA)

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        # SQLite'ın LIKE'ı Türkçe harflerde büyük/küçük ayrımını bilmiyor
        conn.create_function("fold_case", 1, fold_case, deterministic=True)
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
        now = _now()
        with self._lock, self._conn() as conn:
            cur = conn.execute(
                "INSERT INTO messages (text, predicted_label, spam_probability, user_label, "
                "source, created_at, labeled_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    text,
                    predicted_label,
                    spam_probability,
                    user_label,
                    source,
                    now,
                    now if user_label else None,
                ),
            )
            row = conn.execute(
                f"SELECT {_COLUMNS} FROM messages WHERE id = ?", (cur.lastrowid,)
            ).fetchone()
        return dict(row)

    def get(self, message_id: int) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute(
                f"SELECT {_COLUMNS} FROM messages WHERE id = ?", (message_id,)
            ).fetchone()
        return dict(row) if row else None

    def set_label(self, message_id: int, label: str) -> dict[str, Any] | None:
        with self._lock, self._conn() as conn:
            conn.execute(
                "UPDATE messages SET user_label = ?, labeled_at = ? WHERE id = ?",
                (label, _now(), message_id),
            )
        return self.get(message_id)

    def delete(self, message_id: int) -> bool:
        with self._lock, self._conn() as conn:
            cur = conn.execute("DELETE FROM messages WHERE id = ?", (message_id,))
        return cur.rowcount > 0

    def list(
        self,
        limit: int = 50,
        offset: int = 0,
        label: str | None = None,
        labeled: bool | None = None,
        q: str | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        where, params = [], []
        if label:
            # kullanıcı etiketi varsa o, yoksa tahmin
            where.append("COALESCE(user_label, predicted_label) = ?")
            params.append(label)
        if labeled is True:
            where.append("user_label IS NOT NULL")
        elif labeled is False:
            where.append("user_label IS NULL")
        if q:
            where.append("instr(fold_case(text), ?) > 0")
            params.append(fold_case(q))
        clause = f"WHERE {' AND '.join(where)}" if where else ""
        with self._conn() as conn:
            total = conn.execute(f"SELECT COUNT(*) FROM messages {clause}", params).fetchone()[0]
            rows = conn.execute(
                f"SELECT {_COLUMNS} FROM messages {clause} "
                "ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?",
                [*params, limit, offset],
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
                      AND user_label != predicted_label)                      AS corrections
                FROM messages
                """
            ).fetchone()
        return {k: int(row[k] or 0) for k in row.keys()}
