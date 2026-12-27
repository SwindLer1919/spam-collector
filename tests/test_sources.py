import base64
import sqlite3
from datetime import UTC, datetime, timedelta

import pytest

from backend.db import MessageStore
from backend.sources import gmail as gmail_module
from backend.sources.base import Batch, Incoming, SourceError
from backend.sources.gmail import GmailSource
from backend.sources.imessage import APPLE_EPOCH, IMessageSource, decode_attributed_body
from backend.sync import SyncManager, build_sources

# macOS'ta NSArchiver ile üretildi: "Kargonuz yola çıktı 📦"
ARCHIVED = base64.b64decode(
    "BAtzdHJlYW10eXBlZIHoA4QBQISEhBlOU011dGFibGVBdHRyaWJ1dGVkU3RyaW5nAISEEk5TQXR0cmlidXRlZFN0"
    "cmluZwCEhAhOU09iamVjdACFkoSEhA9OU011dGFibGVTdHJpbmcBhIQITlNTdHJpbmcBlYQBKxtLYXJnb251eiB5"
    "b2xhIMOnxLFrdMSxIPCfk6aGhAJpSQEWkoSEhAxOU0RpY3Rpb25hcnkAlYQBaQGShJiYHV9fa0lNTWVzc2FnZVBh"
    "cnRBdHRyaWJ1dGVOYW1lhpKEhIQITlNOdW1iZXIAhIQHTlNWYWx1ZQCVhAEqhIQBcZ8AhoaG"
)


def apple_time(days_ago=0):
    when = datetime.now(UTC) - timedelta(days=days_ago)
    return int((when - APPLE_EPOCH).total_seconds() * 1e9)


@pytest.fixture
def chat_db(tmp_path):
    path = tmp_path / "Mesajlar kopyası" / "chat.db"  # yolda boşluk ve Türkçe harf
    path.parent.mkdir()
    with sqlite3.connect(path) as conn:
        conn.executescript(
            "CREATE TABLE handle (ROWID INTEGER PRIMARY KEY, id TEXT);"
            "CREATE TABLE message (ROWID INTEGER PRIMARY KEY, guid TEXT, text TEXT, "
            "attributedBody BLOB, date INTEGER, is_from_me INTEGER, service TEXT, "
            "handle_id INTEGER, associated_message_type INTEGER);"
            "INSERT INTO handle VALUES (1, 'BANKA');"
        )
    return path


def add_sms(path, guid, text, body=None, days_ago=0, from_me=0, service="SMS", kind=0):
    with sqlite3.connect(path) as conn:
        conn.execute(
            "INSERT INTO message (guid, text, attributedBody, date, is_from_me, service, "
            "handle_id, associated_message_type) VALUES (?, ?, ?, ?, ?, ?, 1, ?)",
            (guid, text, body, apple_time(days_ago), from_me, service, kind),
        )


def test_attributed_body_is_decoded():
    assert decode_attributed_body(ARCHIVED) == "Kargonuz yola çıktı 📦"
    assert decode_attributed_body(None) == ""
    assert decode_attributed_body(b"bozuk veri") == ""


def test_imessage_reads_only_new_incoming_sms(chat_db):
    add_sms(chat_db, "eski", "geçen ayki mesaj", days_ago=30)
    add_sms(chat_db, "a", "bugünkü mesaj")
    add_sms(chat_db, "b", None, ARCHIVED)
    add_sms(chat_db, "benden", "giden mesaj", from_me=1)
    add_sms(chat_db, "sohbet", "mavi balon", service="iMessage")
    add_sms(chat_db, "tepki", "Beğendi", kind=2000)
    source = IMessageSource(chat_db, ["SMS", "RCS"], initial_days=7)

    first = source.fetch(None)
    assert [m.external_id for m in first.messages] == ["a", "b"]
    assert first.messages[1].text == "Kargonuz yola çıktı 📦"
    assert first.messages[0].sender == "BANKA"

    assert source.fetch(first.cursor).messages == []
    add_sms(chat_db, "c", "yeni mesaj")
    assert [m.external_id for m in source.fetch(first.cursor).messages] == ["c"]


def test_imessage_without_permission_explains_what_to_do(tmp_path):
    with pytest.raises(SourceError, match="Tam Disk Erişimi"):
        IMessageSource(tmp_path / "yok.db", ["SMS"]).fetch(None)


MAILS = {
    11: b"From: Ali <ali@example.com>\r\nSubject: =?utf-8?b?VG9wbGFudMSx?=\r\n"
    b"Message-ID: <1@x>\r\nDate: Mon, 01 Dec 2025 10:00:00 +0300\r\n"
    b"Content-Type: text/plain; charset=utf-8\r\n\r\nYar\xc4\xb1n 10'da",
    12: b"From: x@example.com\r\nSubject: Kazandin\r\nMessage-ID: <2@x>\r\n"
    b"Content-Type: text/html; charset=utf-8\r\n\r\n"
    b"<style>p{color:red}</style><p>Hemen</p><script>x()</script><b>tikla</b>",
}


class FakeImap:
    error = gmail_module.imaplib.IMAP4.error
    calls = []
    password_ok = True

    def __init__(self, host, timeout):
        pass

    def login(self, user, password):
        self.calls.append(("login", password))
        if not self.password_ok:
            raise self.error("gizli ayrıntı")

    def select(self, folder, readonly=False):
        assert readonly, "gelen kutusu salt okunur açılmalı"
        return "OK", [b"2"]

    def response(self, name):
        return name, [b"7"]

    def uid(self, command, *args):
        self.calls.append((command, *args))
        if command == "SEARCH":
            return "OK", [b"12" if args[0] == "UID 13:*" else b"11 12"]
        assert "PEEK" in args[1], "e-postalar okundu işaretlenmemeli"
        return "OK", [(b"1", MAILS[int(args[0])]), b")"]

    def logout(self):
        pass


@pytest.fixture
def fake_imap(monkeypatch):
    monkeypatch.setattr(gmail_module.imaplib, "IMAP4_SSL", FakeImap)
    monkeypatch.setattr(FakeImap, "calls", [])
    return FakeImap


def test_gmail_reads_plain_and_html(fake_imap):
    batch = GmailSource("me@example.com", "abcd efgh").fetch(None)
    assert [m.text for m in batch.messages] == ["Toplantı\nYarın 10'da", "Kazandin\nHemen tikla"]
    assert batch.messages[0].sender == "Ali <ali@example.com>"
    assert batch.messages[0].received_at == "2025-12-01T07:00:00+00:00"
    assert batch.cursor == "7:12"
    assert fake_imap.calls[0] == ("login", "abcdefgh")
    assert fake_imap.calls[1][1].startswith("SINCE ")


def test_gmail_resumes_after_last_message(fake_imap):
    source = GmailSource("me@example.com", "x")
    # sunucu yeni mesaj yokken son mesajı döndürür; tekrar eklenmemeli
    batch = source.fetch("7:12")
    assert batch.messages == [] and batch.cursor == "7:12"
    # klasör yenilenmişse (UIDVALIDITY değişti) eski numaralar geçersizdir
    assert len(source.fetch("6:500").messages) == 2


def test_gmail_login_error_hides_details(fake_imap, monkeypatch):
    monkeypatch.setattr(FakeImap, "password_ok", False)
    with pytest.raises(SourceError) as exc:
        GmailSource("me@example.com", "cokgizli").fetch(None)
    assert "cokgizli" not in str(exc.value) and "gizli ayrıntı" not in str(exc.value)


class FakeClassifier:
    is_loaded = True

    def classify_many(self, texts, explain=True):
        return [
            {
                "text": t,
                "label": "spam" if "bonus" in t else "ham",
                "spam_probability": 0.9 if "bonus" in t else 0.1,
            }
            for t in texts
        ]


class FakeSource:
    name, title = "imessage", "iPhone SMS"

    def __init__(self, *batches):
        self.batches, self.cursors = list(batches), []

    def fetch(self, cursor):
        self.cursors.append(cursor)
        item = self.batches.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def sms(guid, text):
    return Incoming(guid, text, "2026-01-05T10:00:00+00:00", "+905550000000")


def test_sync_stores_once_and_notifies_only_new_spam(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr("backend.sync.notify", lambda *a: sent.append(a))
    store = MessageStore(tmp_path / "t.db")
    source = FakeSource(
        Batch("5", [sms("a", "bonus kap"), sms("b", "selam")], more=True),
        Batch("6", [sms("c", "naber")]),
        Batch("8", [sms("c", "naber"), sms("d", "bonus burada")]),
        SourceError("izin yok"),
    )
    sync = SyncManager(store, FakeClassifier(), [source])

    assert sync.run_all() == 3
    assert sent == []  # ilk eşitlemede eski mesajlar için bildirim yağmasın
    assert sync.run_all() == 1
    assert len(sent) == 1 and "bonus burada" in sent[0][1]
    assert store.list()[1] == 4

    assert sync.run_all() == 0
    status = sync.status()[0]
    assert status["last_error"] == "izin yok" and status["last_sync"] and status["total"] == 4
    assert "cursor" not in status
    assert source.cursors == [None, "5", "6", "8"]
    assert store.sync_state("imessage")["cursor"] == "8"


def test_deleted_message_does_not_come_back(tmp_path):
    store = MessageStore(tmp_path / "t.db")
    source = FakeSource(Batch("1", [sms("a", "selam")]), Batch("1", []))
    sync = SyncManager(store, FakeClassifier(), [source], notify_spam=False)
    sync.run_all()
    store.delete(store.list()[0][0]["id"])
    sync.run_all()
    assert store.list()[1] == 0


def test_sources_are_off_by_default(settings):
    assert build_sources(settings) == []
