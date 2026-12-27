from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


class SourceError(RuntimeError):
    """Kullanıcıya olduğu gibi gösterilebilecek bir kaynak hatası."""


@dataclass
class Incoming:
    external_id: str
    text: str
    received_at: str
    sender: str | None = None


@dataclass
class Batch:
    cursor: str | None
    messages: list[Incoming] = field(default_factory=list)
    more: bool = False


class Source(Protocol):
    name: str
    title: str

    def fetch(self, cursor: str | None) -> Batch:
        """İmleçten sonra gelen mesajları getirir. İmleç yoksa son birkaç günü okur."""
