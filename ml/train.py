from __future__ import annotations

import argparse
import hashlib
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import LinearSVC

from ml.dataset import ROOT, TURKISH_EVAL, build_training_frame, load_seed
from ml.preprocess import PREPROCESS_VERSION, normalize_many, normalize_text
from ml.registry import activate, is_compatible, prune, read_metadata, save_version

MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "spam_pipeline.joblib"
METADATA_PATH = MODELS_DIR / "metadata.json"
RANDOM_STATE = 42
SPLIT_VERSION = "hash-v1"
# ölçüm gürültüsü yüzünden iyi bir modeli reddetmemek için
F1_TOLERANCE = 0.005


def build_features() -> Pipeline:
    return Pipeline(
        [
            ("normalize", FunctionTransformer(normalize_many)),
            (
                "tfidf",
                FeatureUnion(
                    [
                        (
                            "word",
                            TfidfVectorizer(
                                ngram_range=(1, 2),
                                min_df=2,
                                max_features=20000,
                                sublinear_tf=True,
                                token_pattern=r"(?u)\b\w\w+\b|[!?£$€₺]",
                            ),
                        ),
                        (
                            "char",
                            TfidfVectorizer(
                                analyzer="char_wb",
                                ngram_range=(3, 5),
                                min_df=3,
                                max_features=30000,
                                sublinear_tf=True,
                            ),
                        ),
                    ]
                ),
            ),
        ]
    )


def candidate_models() -> dict[str, Any]:
    return {
        "MultinomialNB": MultinomialNB(alpha=0.05),
        "ComplementNB": ComplementNB(alpha=0.3),
        "LogisticRegression": LogisticRegression(
            C=20, class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE
        ),
        # LinearSVC'de predict_proba yok
        "LinearSVC (calibrated)": CalibratedClassifierCV(
            LinearSVC(C=0.5, class_weight="balanced", random_state=RANDOM_STATE),
            method="sigmoid",
            cv=5,
        ),
    }


def make_pipeline(model: Any) -> Pipeline:
    return Pipeline([("features", build_features()), ("clf", model)])


def evaluate(pipe: Pipeline, X_test, y_test) -> dict[str, Any]:
    y_pred = pipe.predict(X_test)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def _bucket(text: str) -> int:
    return int(hashlib.sha256(normalize_text(text).encode()).hexdigest(), 16) % 5


def split_mask(df: pd.DataFrame) -> np.ndarray:
    """Test satırlarını seçer. Seçim metne bağlı olduğundan her eğitimde aynı kalır.

    Kullanıcı etiketleri ve elle yazılmış örnekler hep eğitimde kalır.
    """
    fixed = ~df["source"].isin(["collected", "seed"]).to_numpy()
    test = fixed & np.array([_bucket(t) == 0 for t in df["text"]])
    y = (df["label"] == "spam").to_numpy()
    if len(set(y[test])) < 2 or len(set(y[~test])) < 2:
        idx = np.arange(len(df))
        _, chosen = train_test_split(idx, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
        test = np.isin(idx, chosen)
    return test


def evaluate_sets(pipe: Pipeline, test_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    sets = {
        "en": test_df[test_df["source"] == "uci"],
        "tr": test_df[test_df["source"] == "tr_sms"],
        "tr_daily": load_seed(TURKISH_EVAL, "eval"),
    }
    return {
        name: evaluate(pipe, d["text"].tolist(), (d["label"] == "spam").astype(int).to_numpy())
        for name, d in sets.items()
        if not d.empty
    }


def _current_f1(model_path: Path, metadata_path: Path, X_test, y_test) -> float | None:
    """Kullanımdaki modelin aynı test setindeki F1'i; karşılaştırılamıyorsa None."""
    meta = read_metadata(metadata_path)
    if meta.get("split") != SPLIT_VERSION or not is_compatible(meta):
        return None
    try:
        return evaluate(joblib.load(model_path), X_test, y_test)["f1"]
    except Exception:
        return None


def train(
    db_path: Path | None = None,
    model_path: Path = MODEL_PATH,
    metadata_path: Path = METADATA_PATH,
    verbose: bool = True,
    frame: pd.DataFrame | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Modelleri karşılaştırır, en iyisini geçmişe kaydeder ve kötüleşme yoksa devreye alır."""
    log = print if verbose else (lambda *a, **k: None)
    t0 = time.perf_counter()

    df = frame if frame is not None else build_training_frame(db_path)
    y = (df["label"] == "spam").astype(int).to_numpy()
    n_collected = int((df["source"] == "collected").sum())
    log(f"Eğitim verisi: {len(df)} mesaj ({int(y.sum())} spam, {n_collected} toplanan)")

    is_test = split_mask(df)
    test_df = df[is_test]
    X_train, y_train = df["text"][~is_test].tolist(), y[~is_test]
    X_test, y_test = test_df["text"].tolist(), y[is_test]

    results: dict[str, dict[str, Any]] = {}
    pipelines: dict[str, Pipeline] = {}
    for name, model in candidate_models().items():
        start = time.perf_counter()
        pipelines[name] = make_pipeline(model).fit(X_train, y_train)
        metrics = evaluate(pipelines[name], X_test, y_test)
        metrics["train_seconds"] = round(time.perf_counter() - start, 2)
        results[name] = metrics
        log(
            f"  {name:<24} acc={metrics['accuracy']:.4f} prec={metrics['precision']:.4f} "
            f"rec={metrics['recall']:.4f} f1={metrics['f1']:.4f}"
        )

    # eşitlikte precision'a bak
    best_name = max(results, key=lambda n: (results[n]["f1"], results[n]["precision"]))
    best = pipelines[best_name]
    new_f1 = results[best_name]["f1"]
    log(f"En iyi model: {best_name}")

    # Test mesajları son modele de verilmiyor: ölçülen model, kullanılan modelin kendisi.
    now = datetime.now(UTC)
    metadata = {
        "version": now.strftime("%Y%m%d-%H%M%S-%f"),
        "split": SPLIT_VERSION,
        "preprocess_version": PREPROCESS_VERSION,
        "sklearn_version": sklearn.__version__,
        "model_name": best_name,
        "trained_at": now.isoformat(timespec="seconds"),
        "n_samples": len(X_train),
        "n_test": len(X_test),
        "n_spam": int(y_train.sum()),
        "n_ham": int(len(y_train) - y_train.sum()),
        "n_collected": n_collected,
        "test_metrics": results[best_name],
        "test_sets": evaluate_sets(best, test_df),
        "comparison": results,
        "training_seconds": round(time.perf_counter() - t0, 2),
    }
    for name, m in metadata["test_sets"].items():
        log(f"  test/{name:<10} prec={m['precision']:.4f} rec={m['recall']:.4f} f1={m['f1']:.4f}")

    previous_f1 = _current_f1(model_path, metadata_path, X_test, y_test)
    accepted = force or previous_f1 is None or new_f1 >= previous_f1 - F1_TOLERANCE
    save_version(best, metadata, model_path)
    if accepted:
        activate(metadata["version"], model_path, metadata_path)
        log(f"Model devrede: {model_path} ({metadata['training_seconds']} sn)")
    else:
        log(f"Yeni model daha kötü (F1 {new_f1} < {previous_f1}); eski model kullanımda kaldı.")
    prune(model_path, metadata_path)
    return {**metadata, "activated": accepted, "previous_f1": previous_f1}


def main() -> None:
    parser = argparse.ArgumentParser(description="Spam sınıflandırıcıyı eğit")
    parser.add_argument(
        "--db", type=Path, default=ROOT / "data" / "collector.db", help="Toplanan mesaj veritabanı"
    )
    parser.add_argument("--no-collected", action="store_true", help="Toplanan veriyi kullanma")
    parser.add_argument("--force", action="store_true", help="Daha kötü olsa da devreye al")
    args = parser.parse_args()
    np.random.seed(RANDOM_STATE)
    train(db_path=None if args.no_collected else args.db, force=args.force)


if __name__ == "__main__":
    main()
