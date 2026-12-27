"""Gelen kutusunu IMAP ile salt okunur kontrol eder; mesajları okundu işaretlemez."""

from __future__ import annotations

import email
import imaplib
import re
from datetime import UTC, datetime, timedelta
from email import policy
from email.message import EmailMessage
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser

from backend.sources.base import Batch, Incoming, SourceError

BATCH = 50
MAX_BYTES = 256 * 1024
_MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts: list[str] = []
        self._hidden = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("style", "script", "head", "title"):
            self._hidden += 1

    def handle_endtag(self, tag):
        if tag in ("style", "script", "head", "title") and self._hidden:
            self._hidden -= 1

    def handle_data(self, data):
        if not self._hidden:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    parser = _TextExtractor()
    parser.feed(html)
    parser.close()
    return " ".join(parser.parts)


def message_text(msg: EmailMessage, limit: int) -> str:
    body = ""
    part = msg.get_body(preferencelist=("plain", "html"))
    if part is not None:
        try:
            body = part.get_content()
        except (LookupError, UnicodeError, ValueError):  # bilinmeyen karakter kodlaması
            body = (part.get_payload(decode=True) or b"").decode("utf-8", errors="replace")
        if part.get_content_type() == "text/html":
            body = html_to_text(body)
    body = re.sub(r"[\s\u200b\u200c\u034f\ufeff]+", " ", body)
    return f"{msg.get('Subject', '')}\n{body}".strip()[:limit]


def _received_at(msg: EmailMessage) -> str:
    try:
        when = parsedate_to_datetime(str(msg["Date"]))
        when = when if when.tzinfo else when.replace(tzinfo=UTC)
        return min(when.astimezone(UTC), datetime.now(UTC)).isoformat(timespec="seconds")
    except (TypeError, ValueError, OverflowError):
        return datetime.now(UTC).isoformat(timespec="seconds")


class GmailSource:
    name = "gmail"
    title = "Gmail"

    def __init__(
        self,
        user: str,
        password: str,
        host: str = "imap.gmail.com",
        folder: str = "INBOX",
        initial_days: int = 7,
        max_text: int = 5000,
    ):
        self.user, self.host, self.folder = user, host, folder
        self._password = password.replace(" ", "")  # Google şifreyi boşluklu gösteriyor
        self.initial_days = initial_days
        self.max_text = max_text

    def fetch(self, cursor: str | None) -> Batch:
        try:
            conn = imaplib.IMAP4_SSL(self.host, timeout=30)
        except OSError as exc:
            raise SourceError(f"{self.host} sunucusuna bağlanılamadı ({exc})") from exc
        try:
            try:
                conn.login(self.user, self._password)
            except imaplib.IMAP4.error as exc:
                raise SourceError(
                    "Gmail girişi reddedildi. SPAM_GMAIL_USER ve uygulama şifresini kontrol edin."
                ) from exc
            return self._read(conn, cursor)
        except (imaplib.IMAP4.error, OSError) as exc:
            raise SourceError(f"E-postalar okunamadı ({exc})") from exc
        finally:
            try:
                conn.logout()
            except (imaplib.IMAP4.error, OSError):
                pass

    def _read(self, conn: imaplib.IMAP4_SSL, cursor: str | None) -> Batch:
        status, _ = conn.select(f'"{self.folder}"', readonly=True)
        if status != "OK":
            raise SourceError(f"“{self.folder}” klasörü açılamadı")
        validity = (conn.response("UIDVALIDITY")[1] or [b"0"])[0].decode()

        old_validity, _, last = (cursor or "").partition(":")
        last_uid = int(last) if last and old_validity == validity else 0
        if last_uid:
            criteria = f"UID {last_uid + 1}:*"
        else:
            day = datetime.now(UTC) - timedelta(days=self.initial_days)
            criteria = f"SINCE {day.day:02d}-{_MONTHS[day.month - 1]}-{day.year}"
        _, data = conn.uid("SEARCH", criteria)
        # "N:*" aralığı yeni mesaj yoksa bile son mesajı döndürür
        uids = sorted(u for u in map(int, (data[0] or b"").split()) if u > last_uid)

        messages = []
        for uid in uids[:BATCH]:
            _, parts = conn.uid("FETCH", str(uid), f"(BODY.PEEK[]<0.{MAX_BYTES}>)")
            raw = next((p[1] for p in parts if isinstance(p, tuple)), None)
            if raw is None:  # arada silinmiş
                continue
            msg = email.message_from_bytes(raw, policy=policy.default)
            if text := message_text(msg, self.max_text):
                sender = str(msg.get("From", "")).strip() or None
                external_id = str(msg.get("Message-ID", "")).strip() or f"{validity}:{uid}"
                messages.append(Incoming(external_id, text, _received_at(msg), sender))
        last_seen = uids[:BATCH][-1] if uids else last_uid
        return Batch(f"{validity}:{last_seen}", messages, len(uids) > BATCH)
