from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

Label = Literal["spam", "ham"]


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


class ClassifyResponse(BaseModel):
    id: int | None = Field(None, description="Kaydedildiyse koleksiyondaki mesaj ID'si")
    text: str
    label: Label
    is_spam: bool
    spam_probability: float = Field(..., ge=0, le=1)
    confidence_level: Literal["Düşük", "Orta", "Yüksek"]
    keywords: list[Keyword] = []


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


class Message(BaseModel):
    id: int
    text: str
    predicted_label: Label | None
    spam_probability: float | None
    user_label: Label | None
    source: str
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


class ModelInfo(BaseModel):
    loaded: bool
    metadata: dict
    training: dict


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    version: str
