from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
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

from ml.dataset import ROOT, build_training_frame
from ml.preprocess import normalize_many

MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "spam_pipeline.joblib"
METADATA_PATH = MODELS_DIR / "metadata.json"
RANDOM_STATE = 42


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


def _write_atomic(path: Path, write: Callable[[Path], Any]) -> None:
    # yazma yarıda kesilirse eski dosya bozulmadan kalsın
    tmp = path.with_name(path.name + ".tmp")
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def train(
    db_path: Path | None = None,
    model_path: Path = MODEL_PATH,
    metadata_path: Path = METADATA_PATH,
    verbose: bool = True,
    frame: pd.DataFrame | None = None,
) -> dict[str, Any]:
    log = print if verbose else (lambda *a, **k: None)
    t0 = time.perf_counter()

    df = frame if frame is not None else build_training_frame(db_path)
    X = df["text"].tolist()
    y = (df["label"] == "spam").astype(int).to_numpy()
    n_collected = int((df["source"] == "collected").sum())
    log(f"Eğitim verisi: {len(df)} mesaj ({int(y.sum())} spam, {n_collected} toplanan)")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    results: dict[str, dict[str, Any]] = {}
    for name, model in candidate_models().items():
        start = time.perf_counter()
        pipe = make_pipeline(model).fit(X_train, y_train)
        metrics = evaluate(pipe, X_test, y_test)
        metrics["train_seconds"] = round(time.perf_counter() - start, 2)
        results[name] = metrics
        log(
            f"  {name:<24} acc={metrics['accuracy']:.4f} prec={metrics['precision']:.4f} "
            f"rec={metrics['recall']:.4f} f1={metrics['f1']:.4f}"
        )

    # eşitlikte precision'a bak
    best_name = max(results, key=lambda n: (results[n]["f1"], results[n]["precision"]))
    log(f"En iyi model: {best_name}. Tüm veriyle yeniden eğitiliyor...")

    final = make_pipeline(candidate_models()[best_name]).fit(X, y)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    _write_atomic(model_path, lambda p: joblib.dump(final, p, compress=3))

    metadata = {
        "model_name": best_name,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "n_samples": len(df),
        "n_spam": int(y.sum()),
        "n_ham": int(len(y) - y.sum()),
        "n_collected": n_collected,
        "test_metrics": results[best_name],
        "comparison": results,
        "training_seconds": round(time.perf_counter() - t0, 2),
    }
    payload = json.dumps(metadata, indent=2, ensure_ascii=False)
    _write_atomic(metadata_path, lambda p: p.write_text(payload, encoding="utf-8"))
    log(f"Model kaydedildi: {model_path} ({metadata['training_seconds']} sn)")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Spam sınıflandırıcıyı eğit")
    parser.add_argument(
        "--db", type=Path, default=ROOT / "data" / "collector.db", help="Toplanan mesaj veritabanı"
    )
    parser.add_argument("--no-collected", action="store_true", help="Toplanan veriyi kullanma")
    args = parser.parse_args()
    np.random.seed(RANDOM_STATE)
    train(db_path=None if args.no_collected else args.db)


if __name__ == "__main__":
    main()
