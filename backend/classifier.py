from __future__ import annotations

import json
import logging
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np

logger = logging.getLogger(__name__)


def confidence_level(p: float) -> str:
    margin = abs(p - 0.5) * 2
    if margin >= 0.7:
        return "Yüksek"
    if margin >= 0.4:
        return "Orta"
    return "Düşük"


class ModelNotLoadedError(RuntimeError):
    pass


class SpamClassifier:
    def __init__(self, model_path: Path, metadata_path: Path, threshold: float = 0.5):
        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path)
        self.threshold = threshold
        self._pipeline = None
        self._metadata: dict[str, Any] = {}
        self._term_weights: tuple[np.ndarray, np.ndarray] | None = None
        self._lock = threading.RLock()
        self.training: dict[str, Any] = {"status": "idle"}

    @property
    def is_loaded(self) -> bool:
        return self._pipeline is not None

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata

    def load(self) -> None:
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model bulunamadı: {self.model_path}. Önce `python -m ml.train` çalıştırın."
            )
        pipeline = joblib.load(self.model_path)
        metadata = (
            json.loads(self.metadata_path.read_text(encoding="utf-8"))
            if self.metadata_path.exists()
            else {}
        )
        with self._lock:
            self._pipeline = pipeline
            self._metadata = metadata
            self._term_weights = self._extract_word_weights(pipeline)
        logger.info("Model yüklendi: %s", metadata.get("model_name", "?"))

    def classify_many(self, texts: list[str]) -> list[dict[str, Any]]:
        with self._lock:
            if self._pipeline is None:
                raise ModelNotLoadedError("Model yüklü değil")
            probs = self._pipeline.predict_proba(texts)[:, 1]
            keywords = [self._top_terms(t) for t in texts] if self._term_weights else None
        results = []
        for i, (text, p) in enumerate(zip(texts, probs, strict=True)):
            p = float(round(p, 4))
            is_spam = p >= self.threshold
            results.append(
                {
                    "text": text,
                    "label": "spam" if is_spam else "ham",
                    "is_spam": is_spam,
                    "spam_probability": p,
                    "confidence_level": confidence_level(p),
                    "keywords": keywords[i] if keywords else [],
                }
            )
        return results

    def classify(self, text: str) -> dict[str, Any]:
        return self.classify_many([text])[0]

    @staticmethod
    def _extract_word_weights(pipeline) -> tuple[np.ndarray, np.ndarray] | None:
        try:
            clf = pipeline.named_steps["clf"]
            union = pipeline.named_steps["features"].named_steps["tfidf"]
            if hasattr(clf, "calibrated_classifiers_"):
                weights = np.mean(
                    [c.estimator.coef_[0] for c in clf.calibrated_classifiers_], axis=0
                )
            elif hasattr(clf, "coef_"):
                weights = np.asarray(clf.coef_[0])
            elif hasattr(clf, "feature_log_prob_"):
                weights = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
            else:
                return None
            names = union.get_feature_names_out()
            word_mask = np.char.startswith(names.astype(str), "word__")
            return names, np.where(word_mask, weights, 0.0)
        except Exception:
            logger.warning("Anahtar kelime ağırlıkları çıkarılamadı", exc_info=True)
            return None

    def _top_terms(self, text: str, k: int = 5) -> list[dict[str, Any]]:
        names, weights = self._term_weights  # type: ignore[misc]
        features = self._pipeline.named_steps["features"]
        vec = features.transform([text]).tocsr()
        idx = vec.indices
        contrib = vec.data * weights[idx]
        order = np.argsort(-np.abs(contrib))
        out = []
        for j in order:
            if contrib[j] == 0 or len(out) >= k:
                continue
            out.append(
                {
                    "term": names[idx[j]].removeprefix("word__"),
                    "weight": round(float(contrib[j]), 4),
                }
            )
        return out

    def retrain_async(self, db_path: Path) -> bool:
        with self._lock:
            if self.training.get("status") == "running":
                return False
            self.training = {"status": "running", "started_at": _now()}
        threading.Thread(target=self._retrain, args=(db_path,), daemon=True).start()
        return True

    def _retrain(self, db_path: Path) -> None:
        from ml.train import train

        try:
            meta = train(
                db_path=db_path,
                model_path=self.model_path,
                metadata_path=self.metadata_path,
                verbose=False,
            )
            self.load()
            self.training = {
                "status": "done",
                "finished_at": _now(),
                "model_name": meta["model_name"],
                "f1": meta["test_metrics"]["f1"],
            }
        except Exception as exc:
            logger.exception("Yeniden eğitim başarısız")
            self.training = {"status": "failed", "finished_at": _now(), "error": str(exc)}


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")
