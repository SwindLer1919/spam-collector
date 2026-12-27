import sqlite3
from datetime import date

import pandas as pd
import pytest

from backend.csvio import export_csv
from backend.db import MessageStore
from backend.telegram_bot import TelegramBot
from ml import registry
from ml.train import split_mask, train

API = "/api/v1"
SPAM_TEXT = "WINNER!! You won a £1000 prize, call 09061701461 now to claim"


def test_old_database_is_upgraded(tmp_path):
    path = tmp_path / "eski.db"
    with sqlite3.connect(path) as conn:
        conn.execute(
            "CREATE TABLE messages (id INTEGER PRIMARY KEY AUTOINCREMENT, text TEXT NOT NULL, "
            "predicted_label TEXT, spam_probability REAL, user_label TEXT, "
            "source TEXT NOT NULL DEFAULT 'classify', created_at TEXT NOT NULL, labeled_at TEXT)"
        )
        conn.execute(
            "INSERT INTO messages (text, user_label, created_at) "
            "VALUES ('eski mesaj', 'ham', '2025-12-01T10:00:00+00:00')"
        )
    MessageStore(path)
    items, total = MessageStore(path).list()
    assert total == 1 and items[0]["text"] == "eski mesaj" and items[0]["sender"] is None


def test_uncertain_lists_most_uncertain_first(client):
    store = client.app.state.store
    for text, p in (("emin", 0.99), ("az", 0.7), ("çok", 0.52), ("etiketli", 0.5)):
        store.add(text, "spam", p, user_label="ham" if text == "etiketli" else None)
    items = client.get(f"{API}/messages", params={"uncertain": True}).json()["items"]
    assert [m["text"] for m in items] == ["çok", "az"]
    assert client.get(f"{API}/stats").json()["uncertain"] == 2


def test_category_can_be_corrected_and_filtered(client):
    body = {"text": "Kargonuz bekliyor ptt-kargo.xyz", "label": "spam"}
    msg = client.post(f"{API}/messages", json=body).json()
    assert msg["category"] == "kargo" and msg["links"][0]["risk"] == "yüksek"

    url = f"{API}/messages/{msg['id']}/feedback"
    assert client.post(url, json={"label": "spam", "category": "banka"}).json()["category"] == (
        "banka"
    )
    assert client.get(f"{API}/messages", params={"category": "banka"}).json()["total"] == 1
    assert client.get(f"{API}/messages", params={"category": "kargo"}).json()["total"] == 0
    assert client.post(url, json={"label": "ham"}).json()["category"] is None
    assert client.post(url, json={"label": "spam", "category": "yok"}).status_code == 422


def test_csv_import(client):
    client.post(f"{API}/messages", json={"text": "benim etiketim", "label": "ham"})
    client.app.state.store.add("etiketsiz", "ham", 0.2)
    content = (
        'Mesaj;Etiket\n"iki satırlı\nmesaj";spam\nmerhaba;Normal\nbenim etiketim;spam\n'
        "etiketsiz;spam\nmerhaba;ham\netiketi boş;\nhatalı;belki\n"
    )
    r = client.post(f"{API}/messages/import", json={"content": content})
    assert r.json() == {"added": 3, "updated": 1, "skipped": 3}
    items = {m["text"]: m for m in client.get(f"{API}/messages").json()["items"]}
    assert items["benim etiketim"]["user_label"] == "ham"
    assert items["etiketsiz"]["user_label"] == "spam"
    assert items["iki satırlı\nmesaj"]["user_label"] == "spam"
    assert items["etiketi boş"]["user_label"] is None
    assert items["etiketi boş"]["predicted_label"]


def test_csv_import_needs_text_column(client):
    r = client.post(f"{API}/messages/import", json={"content": "a,b\n1,2"})
    assert r.status_code == 400 and "mesaj" in r.json()["detail"]


def test_csv_export_can_be_imported_back(client, tmp_path):
    texts = ['=HYPERLINK("http://x")', "+905551112233 aradı", 'ışık; "tırnak" var']
    for text in texts:
        client.post(f"{API}/messages", json={"text": text, "label": "spam"})
    r = client.get(f"{API}/messages/export")
    assert r.text.startswith("\ufeff") and "\"'=HYPERLINK" in r.text
    client.app.state.store = MessageStore(tmp_path / "bos.db")
    assert client.post(f"{API}/messages/import", json={"content": r.text}).json()["added"] == 3
    items = client.get(f"{API}/messages").json()["items"]
    assert {m["text"] for m in items} == set(texts)


def test_export_of_empty_collection():
    assert export_csv([]).count("\r\n") == 1


def test_timeline_counts_weeks_with_gaps(tmp_path):
    store = MessageStore(tmp_path / "t.db")
    for text, label, at in (
        ("a", "ham", "2026-01-07T12:00:00+00:00"),
        ("b", None, "2026-01-06T12:00:00+00:00"),
        ("c", None, "2025-12-24T12:00:00+00:00"),
        ("d", None, "2025-01-01T12:00:00+00:00"),
    ):
        message = {"text": text, "predicted_label": "spam", "user_label": label, "received_at": at}
        store.add_many([message])
    weeks = store.timeline(3, today=date(2026, 1, 8))
    assert [(w["week"], w["total"], w["spam"]) for w in weeks] == [
        ("2025-12-22", 1, 1),
        ("2025-12-29", 0, 0),
        ("2026-01-05", 2, 1),
    ]
    assert weeks[2]["corrections"] == 1 and weeks[2]["labeled"] == 1


def test_foreign_sites_cannot_change_or_reach_data(client):
    evil = {"Origin": "https://evil.example"}
    assert client.post(f"{API}/model/retrain", headers=evil).status_code == 403
    assert client.delete(f"{API}/messages/1", headers=evil).status_code == 403
    assert client.get(f"{API}/messages", headers={"Host": "evil.example"}).status_code == 400
    ok = {"Origin": "http://localhost:5173"}
    assert client.post(f"{API}/sync/run", headers=ok).json() == {"added": 0}


def test_sync_status_lists_disabled_sources(client):
    assert [(s["name"], s["enabled"]) for s in client.get(f"{API}/sync").json()] == [
        ("imessage", False),
        ("gmail", False),
    ]


# --- model geçmişi ---


@pytest.fixture
def two_versions(tmp_path, tiny_frame):
    paths = {"model_path": tmp_path / "m.joblib", "metadata_path": tmp_path / "m.json"}
    first = train(frame=tiny_frame, verbose=False, **paths)
    second = train(frame=tiny_frame, verbose=False, **paths)
    return paths, first["version"], second["version"]


def test_versions_can_be_rolled_back(client, two_versions):
    paths, first, second = two_versions
    clf = client.app.state.classifier
    clf.model_path, clf.metadata_path = paths["model_path"], paths["metadata_path"]
    listed = client.get(f"{API}/model/versions").json()
    assert [(v["version"], v["active"]) for v in listed] == [(second, True), (first, False)]

    r = client.post(f"{API}/model/versions/{first}/activate")
    assert r.status_code == 200 and r.json()["metadata"]["version"] == first
    assert client.post(f"{API}/model/versions/yok/activate").status_code == 404
    clf.training = {"status": "running"}
    assert client.post(f"{API}/model/versions/{second}/activate").status_code == 409


def test_incompatible_version_is_refused(two_versions, monkeypatch):
    paths, first, _ = two_versions
    monkeypatch.setattr(registry, "PREPROCESS_VERSION", 999)
    with pytest.raises(registry.VersionError):
        registry.activate(first, **paths)


def test_worse_model_is_not_activated(two_versions, tiny_frame, monkeypatch):
    paths, _, second = two_versions
    monkeypatch.setattr("ml.train._current_f1", lambda *a: 1.01)
    result = train(frame=tiny_frame, verbose=False, **paths)
    assert result["activated"] is False
    active = [v["version"] for v in registry.list_versions(**paths) if v["active"]]
    assert active == [second]
    assert train(frame=tiny_frame, verbose=False, force=True, **paths)["activated"] is True


def test_prune_keeps_active_version(two_versions):
    paths, first, second = two_versions
    registry.activate(first, **paths)
    registry.prune(**paths, keep=0)
    assert [v["version"] for v in registry.list_versions(**paths)] == [first]


def test_split_is_stable_and_keeps_user_labels_in_training(tiny_frame):
    frame = tiny_frame.assign(text=[f"kelime{i}x metin" for i in range(48)])
    before = split_mask(frame)
    extra = pd.DataFrame(
        [(f"yeni{i}y mesaj", "spam", "collected") for i in range(30)], columns=frame.columns
    )
    after = split_mask(pd.concat([extra, frame], ignore_index=True))
    assert not after[:30].any()
    assert (after[30:] == before).all()


# --- Telegram ---


@pytest.fixture
def bot(client):
    state = client.app.state
    bot = TelegramBot("gizli", [42], state.store, state.classifier)
    bot.sent = []
    bot.call = lambda method, **params: bot.sent.append((method, params))
    return bot


def test_telegram_classifies_and_takes_feedback(bot):
    bot.handle({"message": {"chat": {"id": 42}, "text": SPAM_TEXT + " bit.ly/x"}})
    method, params = bot.sent[0]
    assert method == "sendMessage" and params["text"].startswith("SPAM")
    assert "bit.ly" in params["text"]
    data = params["reply_markup"]["inline_keyboard"][0][1]["callback_data"]
    bot.handle({"callback_query": {"id": "1", "data": data, "message": {"chat": {"id": 42}}}})
    assert bot.store.list()[0][0]["user_label"] == "ham"


def test_telegram_ignores_strangers(bot):
    bot.handle({"message": {"chat": {"id": 7}, "text": SPAM_TEXT}})
    row = bot.store.add("x", "ham", 0.1)
    query = {"id": "1", "data": f"{row['id']}:spam", "message": {"chat": {"id": 7}}}
    bot.handle({"callback_query": query})
    assert "[7]" in bot.sent[0][1]["text"]
    assert [m["user_label"] for m in bot.store.list()[0]] == [None]


def test_berturk_comparison_measures_any_model(tiny_frame):
    # torch kurulu olmadan: karşılaştırma ölçümünün kendisi denenir
    from ml.compare_berturk import SETS, measure
    from ml.train import candidate_models, make_pipeline

    model = make_pipeline(candidate_models()["LogisticRegression"])
    is_test = split_mask(tiny_frame)
    result = measure(model, tiny_frame[~is_test], tiny_frame[is_test])
    assert set(result) <= {*SETS, "train_seconds", "ms_per_message"}
    assert 0 <= result["all"]["f1"] <= 1
