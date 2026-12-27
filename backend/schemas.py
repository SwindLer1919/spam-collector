from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

Label = Literal["spam", "ham"]
Category = Literal["banka", "kargo", "resmi", "bahis", "yatirim", "odul", "kampanya", "diger"]


class _TextModel(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)

    @field_validator("text")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Metin boş olamaz")
        return v.strip()


class ClassifyRequest(_TextModel):
    store: bool = Field(True, description="Mesajı koleksiyona kaydet")

    model_config = {
        "json_schema_extra": {
            "examples": [{"text": "WINNER!! You have won a £1000 prize. Call 09061701461 now!"}]
        }
    }


class Keyword(BaseModel):
    term: str
    weight: float = Field(..., description="Pozitif: spam yönünde, negatif: normal yönünde")


class Link(BaseModel):
    url: str
    domain: str
    risk: Literal["düşük", "orta", "yüksek"]
    warnings: list[str]


class ClassifyResponse(BaseModel):
    id: int | None = Field(None, description="Kaydedildiyse koleksiyondaki mesaj ID'si")
    text: str
    label: Label
    is_spam: bool
    spam_probability: float = Field(..., ge=0, le=1)
    confidence_level: Literal["Düşük", "Orta", "Yüksek"]
    keywords: list[Keyword] = []
    category: Category | None = Field(None, description="Spam türü (yalnızca spam ise)")
    links: list[Link] = []


class BatchClassifyRequest(BaseModel):
    messages: list[str] = Field(..., min_length=1, max_length=100)
    store: bool = False


class BatchClassifyResponse(BaseModel):
    results: list[ClassifyResponse]
    total: int
    spam_count: int
    ham_count: int


class ReportRequest(_TextModel):
    label: Label


class FeedbackRequest(BaseModel):
    label: Label
    category: Category | None = None


class Message(BaseModel):
    id: int
    text: str
    predicted_label: Label | None
    spam_probability: float | None
    user_label: Label | None
    category: Category | None = None
    links: list[Link] = []
    source: str
    sender: str | None = None
    received_at: str | None = None
    created_at: str
    labeled_at: str | None


class MessageList(BaseModel):
    items: list[Message]
    total: int
    limit: int
    offset: int


class Stats(BaseModel):
    total: int
    spam: int
    ham: int
    labeled: int
    corrections: int
    uncertain: int


class Week(BaseModel):
    week: str = Field(..., description="Haftanın pazartesi günü")
    total: int
    spam: int
    ham: int
    labeled: int
    corrections: int


class ImportRequest(BaseModel):
    content: str = Field(..., min_length=1, max_length=8_000_000, description="CSV içeriği")


class ImportResult(BaseModel):
    added: int
    updated: int
    skipped: int


class SyncSource(BaseModel):
    name: str
    title: str
    enabled: bool
    last_sync: str | None
    last_error: str | None
    total: int


class ModelVersion(BaseModel):
    version: str
    model_name: str
    trained_at: str
    n_samples: int
    n_collected: int
    f1: float
    active: bool
    compatible: bool


class ModelInfo(BaseModel):
    loaded: bool
    needs_retrain: bool = False
    metadata: dict
    training: dict


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    version: str
