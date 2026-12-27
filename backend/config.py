from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SPAM_", env_file=ROOT / ".env", extra="ignore")

    app_name: str = "Spam Collector API"
    version: str = "1.0.0"
    model_path: Path = ROOT / "models" / "spam_pipeline.joblib"
    metadata_path: Path = ROOT / "models" / "metadata.json"
    db_path: Path = ROOT / "data" / "collector.db"
    spam_threshold: float = 0.5
    max_text_length: int = 5000
    max_batch_size: int = 100
    store_messages: bool = True
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]
    # başka bir alan adı üzerinden (DNS rebinding) mesajlara erişilmesin
    allowed_hosts: list[str] = ["localhost", "127.0.0.1"]

    # otomatik toplama
    sync_interval: int = 60
    sync_initial_days: int = 7
    notify: bool = True
    imessage_enabled: bool = False
    imessage_db: Path = Path("~/Library/Messages/chat.db")
    imessage_services: list[str] = ["SMS", "RCS"]
    gmail_user: str = ""
    gmail_app_password: SecretStr = SecretStr("")
    gmail_host: str = "imap.gmail.com"
    gmail_folder: str = "INBOX"

    # Telegram botu
    telegram_token: SecretStr = SecretStr("")
    telegram_allowed_chats: list[int] = []


@lru_cache
def get_settings() -> Settings:
    return Settings()
