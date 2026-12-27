import time

import pytest
from fastapi.testclient import TestClient

from backend.config import Settings
from backend.main import create_app

SPAM_TEXT = "WINNER!! You won a £1000 prize, call 09061701461 now to claim"
HAM_TEXT = "Can you pick up some bread on the way home?"


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": True, "version": "1.0.0"}


def test_classify_spam_and_store(client):
    r = client.post("/api/v1/classify", json={"text": SPAM_TEXT})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] == "spam"
    assert body["id"] == 1
    assert body["confidence_level"] in {"Düşük", "Orta", "Yüksek"}
    assert client.get("/api/v1/messages").json()["total"] == 1


def test_classify_without_storing(client):
    r = client.post("/api/v1/classify", json={"text": HAM_TEXT, "store": False})
    assert r.json()["id"] is None
    assert client.get("/api/v1/messages").json()["total"] == 0


@pytest.mark.parametrize("payload", [{}, {"text": ""}, {"text": "   "}, {"text": "x" * 5001}])
def test_classify_validation(client, payload):
    assert client.post("/api/v1/classify", json=payload).status_code == 422


def test_batch(client):
    r = client.post(
        "/api/v1/classify/batch", json={"messages": [SPAM_TEXT, HAM_TEXT, "  "], "store": True}
    )
    body = r.json()
    assert r.status_code == 200
    assert body["total"] == 2
    assert body["spam_count"] + body["ham_count"] == 2
    assert all(x["id"] for x in body["results"])


def test_batch_limits(client):
    assert client.post("/api/v1/classify/batch", json={"messages": []}).status_code == 422
    too_many = {"messages": ["hi"] * 101}
    assert client.post("/api/v1/classify/batch", json=too_many).status_code == 422


def test_feedback_flow_and_stats(client):
    msg_id = client.post("/api/v1/classify", json={"text": HAM_TEXT}).json()["id"]
    predicted = client.get("/api/v1/messages").json()["items"][0]["predicted_label"]
    corrected = "spam" if predicted == "ham" else "ham"

    r = client.post(f"/api/v1/messages/{msg_id}/feedback", json={"label": corrected})
    assert r.status_code == 200
    assert r.json()["user_label"] == corrected

    stats = client.get("/api/v1/stats").json()
    assert stats == {
        "total": 1,
        "spam": int(corrected == "spam"),
        "ham": int(corrected == "ham"),
        "labeled": 1,
        "corrections": 1,
        "uncertain": 0,
    }


def test_feedback_errors(client):
    assert client.post("/api/v1/messages/999/feedback", json={"label": "spam"}).status_code == 404
    msg_id = client.post("/api/v1/classify", json={"text": HAM_TEXT}).json()["id"]
    bad = client.post(f"/api/v1/messages/{msg_id}/feedback", json={"label": "maybe"})
    assert bad.status_code == 422


def test_report_and_filters(client):
    r = client.post("/api/v1/messages", json={"text": "Bedava bonus için tıkla", "label": "spam"})
    assert r.status_code == 201
    assert r.json()["source"] == "report"
    client.post("/api/v1/classify", json={"text": HAM_TEXT})

    assert client.get("/api/v1/messages", params={"labeled": True}).json()["total"] == 1
    assert client.get("/api/v1/messages", params={"labeled": False}).json()["total"] == 1
    assert client.get("/api/v1/messages", params={"q": "bonus"}).json()["total"] == 1
    spam_items = client.get("/api/v1/messages", params={"label": "spam"}).json()["items"]
    assert any(m["text"] == "Bedava bonus için tıkla" for m in spam_items)


@pytest.mark.parametrize(
    ("q", "expected"),
    [
        ("ışık", {"IŞIK faturası", "ışık geldi"}),
        ("IŞIK", {"IŞIK faturası", "ışık geldi"}),
        ("%", {"%100 indirim"}),
        ("_", set()),
    ],
)
def test_search_turkish_case_and_wildcards(client, q, expected):
    for text in ("IŞIK faturası", "ışık geldi", "%100 indirim"):
        client.post("/api/v1/messages", json={"text": text, "label": "ham"})
    items = client.get("/api/v1/messages", params={"q": q}).json()["items"]
    assert {m["text"] for m in items} == expected


def test_pagination(client):
    for i in range(5):
        client.post("/api/v1/classify", json={"text": f"message number {i}"})
    page = client.get("/api/v1/messages", params={"limit": 2, "offset": 2}).json()
    assert page["total"] == 5 and len(page["items"]) == 2


def test_delete(client):
    msg_id = client.post("/api/v1/classify", json={"text": HAM_TEXT}).json()["id"]
    assert client.delete(f"/api/v1/messages/{msg_id}").status_code == 204
    assert client.delete(f"/api/v1/messages/{msg_id}").status_code == 404


def test_model_info(client):
    body = client.get("/api/v1/model").json()
    assert body["loaded"] is True
    assert body["metadata"]["model_name"]
    assert body["training"]["status"] == "idle"


def test_retrain_uses_collected_labels(client, settings, tiny_frame, monkeypatch, tmp_path):
    import ml.train as train_module
    from ml.dataset import load_collected

    def fake_frame(db_path):
        collected = load_collected(db_path)
        import pandas as pd

        return pd.concat([tiny_frame, collected], ignore_index=True)

    monkeypatch.setattr(train_module, "build_training_frame", fake_frame)
    clf = client.app.state.classifier
    clf.model_path = tmp_path / "m.joblib"
    clf.metadata_path = tmp_path / "m.json"

    client.post("/api/v1/messages", json={"text": "Yeni kampanya kodu: BEDAVA50", "label": "spam"})
    assert client.post("/api/v1/model/retrain").status_code == 202

    for _ in range(120):
        status = client.get("/api/v1/model").json()["training"]["status"]
        if status != "running":
            break
        time.sleep(0.25)
    info = client.get("/api/v1/model").json()
    assert info["training"]["status"] == "done", info["training"]
    assert info["metadata"]["n_collected"] == 1


def test_missing_model_returns_503(tmp_path):
    settings = Settings(
        model_path=tmp_path / "nope.joblib",
        metadata_path=tmp_path / "nope.json",
        db_path=tmp_path / "db.sqlite",
    )
    with TestClient(create_app(settings), base_url="http://localhost") as c:
        assert c.get("/health").json()["status"] == "degraded"
        assert c.post("/api/v1/classify", json={"text": "hi"}).status_code == 503


def test_corrupt_model_does_not_block_startup(tmp_path):
    (tmp_path / "bad.joblib").write_bytes(b"bozuk")
    settings = Settings(
        model_path=tmp_path / "bad.joblib",
        metadata_path=tmp_path / "nope.json",
        db_path=tmp_path / "db.sqlite",
    )
    with TestClient(create_app(settings), base_url="http://localhost") as c:
        assert c.get("/health").json()["status"] == "degraded"
        assert c.post("/api/v1/classify", json={"text": "hi"}).status_code == 503
