from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status

from backend.classifier import ModelNotLoadedError, SpamClassifier, TrainingInProgressError
from backend.csvio import CsvError, export_csv, parse_csv
from backend.db import MessageStore
from backend.schemas import (
    BatchClassifyRequest,
    BatchClassifyResponse,
    Category,
    ClassifyRequest,
    ClassifyResponse,
    FeedbackRequest,
    ImportRequest,
    ImportResult,
    Label,
    Message,
    MessageList,
    ModelInfo,
    ModelVersion,
    ReportRequest,
    Stats,
    SyncSource,
    Week,
)
from backend.sync import SyncManager
from ml.categories import detect_category
from ml.links import analyze_links
from ml.registry import VersionError

router = APIRouter(prefix="/api/v1")


def get_classifier(request: Request) -> SpamClassifier:
    return request.app.state.classifier


def get_store(request: Request) -> MessageStore:
    return request.app.state.store


def get_sync(request: Request) -> SyncManager:
    return request.app.state.sync


def _with_details(row: dict[str, Any], label: str | None) -> dict[str, Any]:
    """Spam türünü ve link uyarılarını ekler; kullanıcının seçtiği tür önceliklidir."""
    category = None
    if label == "spam":
        category = row.get("user_category") or detect_category(row["text"])
    return {**row, "category": category, "links": analyze_links(row["text"])}


def _message(row: dict[str, Any]) -> dict[str, Any]:
    return _with_details(row, row["user_label"] or row["predicted_label"])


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
    return _with_details(result, result["label"])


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
        "results": [_with_details(r, r["label"]) for r in results],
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
    category: Category | None = Query(None, description="Spam türüne göre filtre"),
    uncertain: bool = Query(False, description="Modelin kararsız kaldıkları, en kararsızı önce"),
):
    items, total = store.list(
        limit=limit,
        offset=offset,
        label=label,
        labeled=labeled,
        q=q,
        category=category,
        uncertain=uncertain,
    )
    return {
        "items": [_message(m) for m in items],
        "total": total,
        "limit": limit,
        "offset": offset,
    }


@router.get("/messages/export", response_class=Response, tags=["Koleksiyon"])
def export_messages(
    store: MessageStore = Depends(get_store),
    labeled: bool | None = Query(None, description="Sadece etiketlenmiş / etiketlenmemiş"),
):
    """Koleksiyonu Excel'de açılabilen bir CSV dosyası olarak indirir."""
    rows, _ = store.list(limit=None, labeled=labeled)
    return Response(
        export_csv(rows),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="spam-collector.csv"'},
    )


@router.post("/messages/import", response_model=ImportResult, tags=["Koleksiyon"])
def import_messages(
    body: ImportRequest,
    request: Request,
    clf: SpamClassifier = Depends(get_classifier),
    store: MessageStore = Depends(get_store),
):
    """CSV'deki mesajları ekler. Koleksiyonda etiketli olan mesajların etiketi değişmez."""
    try:
        rows, skipped = parse_csv(body.content, request.app.state.settings.max_text_length)
    except CsvError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc
    known = store.label_by_text()
    new: dict[str, dict[str, Any]] = {}
    updated = 0
    for row in rows:
        if row["text"] in new:
            skipped += 1
        elif row["text"] not in known:
            new[row["text"]] = row
        elif row["label"] and known[row["text"]][1] is None:
            store.set_label(known[row["text"]][0], row["label"], row["category"])
            known[row["text"]] = (known[row["text"]][0], row["label"])
            updated += 1
        else:
            skipped += 1
    texts = list(new)
    for i in range(0, len(texts), 500):
        chunk = texts[i : i + 500]
        preds = clf.classify_many(chunk, explain=False) if clf.is_loaded else [{}] * len(chunk)
        store.add_many(
            {
                "text": text,
                "user_label": new[text]["label"],
                "user_category": new[text]["category"],
                "predicted_label": p.get("label"),
                "spam_probability": p.get("spam_probability"),
                "source": "import",
            }
            for text, p in zip(chunk, preds, strict=True)
        )
    return {"added": len(texts), "updated": updated, "skipped": skipped}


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
    row = store.add(
        body.text,
        pred["label"] if pred else None,
        pred["spam_probability"] if pred else None,
        user_label=body.label,
        source="report",
    )
    return _message(row)


@router.post("/messages/{message_id}/feedback", response_model=Message, tags=["Koleksiyon"])
def feedback(message_id: int, body: FeedbackRequest, store: MessageStore = Depends(get_store)):
    """Bir tahminin doğru etiketini kaydeder. Yeniden eğitimde kullanılır."""
    row = store.set_label(message_id, body.label, body.category)
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Mesaj bulunamadı")
    return _message(row)


@router.delete(
    "/messages/{message_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["Koleksiyon"]
)
def delete_message(message_id: int, store: MessageStore = Depends(get_store)):
    if not store.delete(message_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Mesaj bulunamadı")


@router.get("/stats", response_model=Stats, tags=["Koleksiyon"])
def stats(store: MessageStore = Depends(get_store)):
    return store.stats()


@router.get("/stats/timeline", response_model=list[Week], tags=["Koleksiyon"])
def timeline(store: MessageStore = Depends(get_store), weeks: int = Query(12, ge=1, le=104)):
    """Haftalık mesaj, spam ve düzeltme sayıları."""
    return store.timeline(weeks)


@router.get("/sync", response_model=list[SyncSource], tags=["Otomatik toplama"])
def sync_status(sync: SyncManager = Depends(get_sync)):
    return sync.status()


@router.post("/sync/run", tags=["Otomatik toplama"])
def sync_run(sync: SyncManager = Depends(get_sync)):
    """Açık kaynakları beklemeden kontrol eder."""
    return {"added": sync.run_all()}


@router.get("/model", response_model=ModelInfo, tags=["Model"])
def model_info(clf: SpamClassifier = Depends(get_classifier)):
    return {
        "loaded": clf.is_loaded,
        "needs_retrain": clf.needs_retrain,
        "metadata": clf.metadata,
        "training": clf.training,
    }


@router.get("/model/versions", response_model=list[ModelVersion], tags=["Model"])
def model_versions(clf: SpamClassifier = Depends(get_classifier)):
    return clf.versions()


@router.post("/model/versions/{version}/activate", response_model=ModelInfo, tags=["Model"])
def activate_version(
    version: str,
    clf: SpamClassifier = Depends(get_classifier),
    store: MessageStore = Depends(get_store),
):
    """Geçmişteki bir modeli yeniden kullanıma alır."""
    try:
        clf.activate_version(version)
    except KeyError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Sürüm bulunamadı") from exc
    except TrainingInProgressError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, "Eğitim sürerken değiştirilemez") from exc
    except VersionError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    clf.rescore(store)
    return model_info(clf)


@router.post("/model/retrain", status_code=status.HTTP_202_ACCEPTED, tags=["Model"])
def retrain(
    request: Request,
    clf: SpamClassifier = Depends(get_classifier),
    store: MessageStore = Depends(get_store),
):
    """Temel veri seti + kullanıcı etiketleriyle modeli arka planda yeniden eğitir."""
    db_path = request.app.state.settings.db_path
    if not clf.retrain_async(db_path, on_loaded=lambda: clf.rescore(store)):
        raise HTTPException(status.HTTP_409_CONFLICT, "Eğitim zaten devam ediyor")
    return {"status": "running"}
