"""Şüpheli bir mesajı Telegram'dan ileterek kontrol etmeyi sağlayan bot."""

from __future__ import annotations

import json
import logging
import threading
import urllib.error
import urllib.request
from typing import Any

from backend.classifier import SpamClassifier
from backend.db import MessageStore
from ml.categories import CATEGORIES, detect_category
from ml.links import analyze_links

logger = logging.getLogger(__name__)

LABELS = {"spam": "SPAM", "ham": "NORMAL"}


class TelegramBot:
    def __init__(
        self, token: str, allowed_chats: list[int], store: MessageStore, clf: SpamClassifier
    ):
        self._token = token
        self.allowed = set(allowed_chats)
        self.store = store
        self.classifier = clf
        self._stop = threading.Event()

    def start(self) -> None:
        threading.Thread(target=self._loop, name="telegram", daemon=True).start()

    def stop(self) -> None:
        self._stop.set()

    def call(self, method: str, **params: Any) -> Any:
        req = urllib.request.Request(
            f"https://api.telegram.org/bot{self._token}/{method}",
            data=json.dumps(params).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=40) as resp:
            return json.load(resp)["result"]

    def _loop(self) -> None:
        offset = 0
        while not self._stop.is_set():
            try:
                updates = self.call("getUpdates", offset=offset, timeout=25)
            except (OSError, ValueError, KeyError) as exc:
                # adreste token olduğu için hatanın kendisi değil türü yazılıyor
                code = getattr(exc, "code", type(exc).__name__)
                logger.warning("Telegram'a ulaşılamadı (%s)", code)
                self._stop.wait(300 if code in (401, 404) else 15)
                continue
            for update in updates:
                offset = update["update_id"] + 1
                try:
                    self.handle(update)
                except Exception as exc:
                    logger.error("Telegram mesajı işlenemedi (%s)", type(exc).__name__)

    def handle(self, update: dict[str, Any]) -> None:
        if query := update.get("callback_query"):
            self._feedback(query)
            return
        message = update.get("message") or {}
        chat = message.get("chat", {}).get("id")
        text = (message.get("text") or message.get("caption") or "").strip()
        if chat is None:
            return
        if chat not in self.allowed:
            self._send(
                chat,
                f"Bu bot özel. Kullanmak için .env dosyasına SPAM_TELEGRAM_ALLOWED_CHATS=[{chat}] "
                "satırını ekleyip uygulamayı yeniden başlatın.",
            )
        elif not text or text.startswith("/"):
            self._send(chat, "Kontrol etmemi istediğiniz mesajı buraya iletin ya da yapıştırın.")
        elif not self.classifier.is_loaded:
            self._send(chat, "Model yüklü değil, önce modeli eğitin.")
        else:
            self._classify(chat, text[:5000])

    def _classify(self, chat: int, text: str) -> None:
        result = self.classifier.classify(text)
        row = self.store.add(text, result["label"], result["spam_probability"], source="telegram")
        percent = round(result["spam_probability"] * 100)
        lines = [f"{LABELS[result['label']]} (spam olasılığı %{percent})"]
        if result["is_spam"]:
            lines.append(f"Tür: {CATEGORIES[detect_category(text)]}")
        for link in analyze_links(text):
            lines += [f"⚠️ {link['domain']}: {w}" for w in link["warnings"]]
        buttons = [
            {"text": title, "callback_data": f"{row['id']}:{label}"}
            for title, label in (("Bu spam", "spam"), ("Bu normal", "ham"))
        ]
        self._send(chat, "\n".join(lines), reply_markup={"inline_keyboard": [buttons]})

    def _feedback(self, query: dict[str, Any]) -> None:
        chat = (query.get("message") or {}).get("chat", {}).get("id")
        message_id, _, label = (query.get("data") or "").partition(":")
        reply = "İşlem yapılamadı"
        if chat in self.allowed and message_id.isdigit() and label in LABELS:
            saved = self.store.set_label(int(message_id), label)
            reply = f"{LABELS[label]} olarak kaydedildi" if saved else "Mesaj silinmiş"
        self.call("answerCallbackQuery", callback_query_id=query["id"], text=reply)

    def _send(self, chat: int, text: str, **extra: Any) -> None:
        self.call(
            "sendMessage",
            chat_id=chat,
            text=text,
            link_preview_options={"is_disabled": True},
            **extra,
        )
