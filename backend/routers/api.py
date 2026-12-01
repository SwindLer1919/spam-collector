from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

from backend.classifier import ModelNotLoadedError, SpamClassifier
from backend.db import MessageStore
from backend.schemas import (
    BatchClassifyRequest,
    BatchClassifyResponse,
    ClassifyRequest,
    ClassifyResponse,
    FeedbackRequest,
    Label,
    Message,
    MessageList,
    ModelInfo,
    ReportRequest,
    Stats,
)

router = APIRouter(prefix="/api/v1")


def get_classifier(request: Request) -> SpamClassifier:
    return request.app.state.classifier


def get_store(request: Request) -> MessageStore:
    return request.app.state.store


def _require_model(clf: SpamClassifier) -> None:
    if not clf.is_loaded:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "Model yüklü değil. `python -m ml.train` ile eğitip API'yi yeniden başlatın.",
        )


@router.post("/classify", response_model=ClassifyResponse, tags=["Sınıflandırma"])
def classify(
    body: ClassifyRequest,
    request: Request,
    clf: SpamClassifier = Depends(get_classifier),
    store: MessageStore = Depends(get_store),
):
    """Tek bir mesajı spam / normal (ham) olarak sınıflandırır."""
    _require_model(clf)
    try:
        result = clf.classify(body.text)
    except ModelNotLoadedError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc
    if body.store and request.app.state.settings.store_messages:
        row = store.add(body.text, result["label"], result["spam_probability"])
        result["id"] = row["id"]
    return result


@router.post("/classify/batch", response_model=BatchClassifyResponse, tags=["Sınıflandırma"])
def classify_batch(
    body: BatchClassifyRequest,
    request: Request,
    clf: SpamClassifier = Depends(get_classifier),
    store: MessageStore = Depends(get_store),
):
    """En fazla 100 mesajı tek istekte sınıflandırır. Boş satırlar atlanır."""
    _require_model(clf)
    texts = [t.strip()[:5000] for t in body.messages if t and t.strip()]
    if not texts:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Geçerli mesaj yok")
    results = clf.classify_many(texts)
    if body.store and request.app.state.settings.store_messages:
        for r in results:
            r["id"] = store.add(r["text"], r["label"], r["spam_probability"], source="batch")["id"]
    spam = sum(r["is_spam"] for r in results)
    return {
        "results": results,
        "total": len(results),
        "spam_count": spam,
        "ham_count": len(results) - spam,
    }


@router.get("/messages", response_model=MessageList, tags=["Koleksiyon"])
def list_messages(
    store: MessageStore = Depends(get_store),
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    label: Label | None = Query(None, description="Etkin etikete göre filtre"),
    labeled: bool | None = Query(None, description="Sadece etiketlenmiş / etiketlenmemiş"),
    q: str | None = Query(None, max_length=200, description="Metin içinde ara"),
):
    items, total = store.list(limit=limit, offset=offset, label=label, labeled=labeled, q=q)
    return {"items": items, "total": total, "limit": limit, "offset": offset}


@router.post(
    "/messages",
    response_model=Message,
    status_code=status.HTTP_201_CREATED,
    tags=["Koleksiyon"],
)
def report_message(
    body: ReportRequest,
    clf: SpamClassifier = Depends(get_classifier),
    store: MessageStore = Depends(get_store),
):
    """Elle etiketlenmiş bir mesaj ekler (ör. aldığınız bir spam'i bildirmek)."""
    pred = clf.classify(body.text) if clf.is_loaded else None
    return store.add(
        body.text,
        pred["label"] if pred else None,
        pred["spam_probability"] if pred else None,
        user_label=body.label,
        source="report",
    )


@router.post("/messages/{message_id}/feedback", response_model=Message, tags=["Koleksiyon"])
def feedback(message_id: int, body: FeedbackRequest, store: MessageStore = Depends(get_store)):
    """Bir tahminin doğru etiketini kaydeder. Yeniden eğitimde kullanılır."""
    row = store.set_label(message_id, body.label)
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Mesaj bulunamadı")
    return row


@router.delete(
    "/messages/{message_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["Koleksiyon"]
)
def delete_message(message_id: int, store: MessageStore = Depends(get_store)):
    if not store.delete(message_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Mesaj bulunamadı")


@router.get("/stats", response_model=Stats, tags=["Koleksiyon"])
def stats(store: MessageStore = Depends(get_store)):
    return store.stats()


@router.get("/model", response_model=ModelInfo, tags=["Model"])
def model_info(clf: SpamClassifier = Depends(get_classifier)):
    return {"loaded": clf.is_loaded, "metadata": clf.metadata, "training": clf.training}


@router.post("/model/retrain", status_code=status.HTTP_202_ACCEPTED, tags=["Model"])
def retrain(request: Request, clf: SpamClassifier = Depends(get_classifier)):
    """Temel veri seti + kullanıcı etiketleriyle modeli arka planda yeniden eğitir."""
    if not clf.retrain_async(request.app.state.settings.db_path):
        raise HTTPException(status.HTTP_409_CONFLICT, "Eğitim zaten devam ediyor")
    return {"status": "running"}
