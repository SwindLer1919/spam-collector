import json

from backend.classifier import SpamClassifier, confidence_level


def test_training_writes_artifacts(model_dir):
    meta = json.loads((model_dir / "metadata.json").read_text())
    assert (model_dir / "model.joblib").exists()
    assert meta["model_name"] in meta["comparison"]
    assert set(meta["comparison"]) == {
        "MultinomialNB",
        "ComplementNB",
        "LogisticRegression",
        "LinearSVC (calibrated)",
    }
    assert 0 <= meta["test_metrics"]["f1"] <= 1


def test_classifier_predicts_obvious_cases(model_dir):
    clf = SpamClassifier(model_dir / "model.joblib", model_dir / "metadata.json")
    clf.load()
    spam = clf.classify("WINNER! You won £5000 cash, call 09061701461 to claim your prize now")
    ham = clf.classify("are we still meeting for lunch tomorrow?")
    assert spam["label"] == "spam" and spam["is_spam"]
    assert ham["label"] == "ham" and not ham["is_spam"]
    assert spam["spam_probability"] > ham["spam_probability"]


def test_keywords_explain_prediction(model_dir):
    clf = SpamClassifier(model_dir / "model.joblib", model_dir / "metadata.json")
    clf.load()
    result = clf.classify("You won £1000, call 09061701461 now")
    assert result["keywords"], "expected at least one contributing term"
    assert all({"term", "weight"} <= k.keys() for k in result["keywords"])


def test_confidence_levels():
    assert confidence_level(0.99) == "Yüksek"
    assert confidence_level(0.02) == "Yüksek"
    assert confidence_level(0.75) == "Orta"
    assert confidence_level(0.55) == "Düşük"
