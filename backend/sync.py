"""Açık kaynakları arka planda düzenli kontrol edip yeni mesajları sınıflandırır."""

from __future__ import annotations

import logging
import threading
from typing import Any

from backend.classifier import SpamClassifier
from backend.config import Settings
from backend.db import MessageStore
from backend.notify import notify
from backend.sources.base import Source, SourceError
from backend.sources.gmail import GmailSource
from backend.sources.imessage import IMessageSource

logger = logging.getLogger(__name__)

MAX_BATCHES = 40  # tek turda sonsuza kadar okumamak için; kalanlar sonraki turda gelir


def build_sources(settings: Settings) -> list[Source]:
    sources: list[Source] = []
    if settings.imessage_enabled:
        sources.append(
            IMessageSource(
                settings.imessage_db, settings.imessage_services, settings.sync_initial_days
            )
        )
    password = settings.gmail_app_password.get_secret_value()
    if settings.gmail_user and password:
        sources.append(
            GmailSource(
                settings.gmail_user,
                password,
                settings.gmail_host,
                settings.gmail_folder,
                settings.sync_initial_days,
                settings.max_text_length,
            )
        )
    return sources


class SyncManager:
    def __init__(
        self,
        store: MessageStore,
        classifier: SpamClassifier,
        sources: list[Source],
        interval: int = 60,
        notify_spam: bool = True,
        max_text: int = 5000,
    ):
        self.store = store
        self.classifier = classifier
        self.sources = sources
        self.interval = max(10, interval)
        self.notify_spam = notify_spam
        self.max_text = max_text
        self._running = threading.Lock()
        self._wake = threading.Event()
        self._stopped = False

    def start(self) -> None:
        if self.sources:
            threading.Thread(target=self._loop, name="sync", daemon=True).start()

    def stop(self) -> None:
        self._stopped = True
        self._wake.set()

    def _loop(self) -> None:
        while not self._stopped:
            self.run_all()
            self._wake.wait(self.interval)
            self._wake.clear()

    def run_all(self) -> int:
        with self._running:
            return sum(self._run(s) for s in self.sources)

    def _run(self, source: Source) -> int:
        try:
            return self._pull(source)
        except SourceError as exc:
            logger.warning("%s: %s", source.name, exc)
            self.store.save_sync(source.name, None, error=str(exc))
        except Exception:
            logger.exception("%s eşitlenemedi", source.name)
            self.store.save_sync(source.name, None, error="Beklenmeyen hata, ayrıntı günlükte")
        return 0

    def _pull(self, source: Source) -> int:
        if not self.classifier.is_loaded:
            raise SourceError("Model yüklü değil, önce modeli eğitin")
        cursor = self.store.sync_state(source.name)["cursor"]
        first_run, new = cursor is None, []
        for _ in range(MAX_BATCHES):
            batch = source.fetch(cursor)
            texts = [m.text[: self.max_text] for m in batch.messages]
            results = self.classifier.classify_many(texts, explain=False) if texts else []
            new += self.store.add_many(
                {
                    "text": r["text"],
                    "predicted_label": r["label"],
                    "spam_probability": r["spam_probability"],
                    "source": source.name,
                    "sender": m.sender,
                    "external_id": m.external_id,
                    "received_at": m.received_at,
                }
                for m, r in zip(batch.messages, results, strict=True)
            )
            # mesajlar yazıldıktan sonra: arada kapanırsa aynı mesajlar tekrar okunur, kaybolmaz
            cursor = batch.cursor
            self.store.save_sync(source.name, cursor)
            if not batch.more or self._stopped:
                break
        spam = [m for m in new if m["predicted_label"] == "spam"]
        if spam and self.notify_spam and not first_run:
            title = "Spam yakalandı" if len(spam) == 1 else f"{len(spam)} yeni spam yakalandı"
            notify(title, f"{spam[-1]['sender'] or source.title}: {spam[-1]['text'][:120]}")
        return len(new)

    def status(self) -> list[dict[str, Any]]:
        active = {s.name for s in self.sources}
        return [
            {"name": name, "title": title, "enabled": name in active}
            | {k: v for k, v in self.store.sync_state(name).items() if k != "cursor"}
            for name, title in (
                (IMessageSource.name, IMessageSource.title),
                (GmailSource.name, GmailSource.title),
            )
        ]
