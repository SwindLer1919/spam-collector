"""Kullanılan modeli BERTurk ile aynı test mesajlarında karşılaştırır.

pip install -r requirements-bert.txt
python -m ml.compare_berturk

İlk çalıştırmada Hugging Face'ten model dosyası indirilir. BERTurk uygulamaya alınmaz,
yalnızca sonuçlar yazdırılır ve models/berturk_comparison.json dosyasına kaydedilir.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml.dataset import ROOT, build_training_frame
from ml.train import (
    MODELS_DIR,
    candidate_models,
    evaluate,
    evaluate_sets,
    make_pipeline,
    split_mask,
)

MODEL_NAME = "dbmdz/bert-base-turkish-cased"
OUTPUT = MODELS_DIR / "berturk_comparison.json"
BASELINE = "LinearSVC (calibrated)"
SETS = ("all", "en", "tr", "tr_daily")


class BertClassifier:
    """`ml.train.evaluate` ile kullanılabilsin diye sklearn gibi fit/predict sunar."""

    def __init__(self, epochs: int = 2, batch_size: int = 32, max_length: int = 128):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.epochs, self.batch_size, self.max_length = epochs, batch_size, max_length
        self.device = (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
        torch.manual_seed(42)
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
        self.model.to(self.device)

    def _encode(self, texts: list[str]):
        return self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)

    def fit(self, texts: list[str], y: np.ndarray) -> BertClassifier:
        torch = self.torch
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=3e-5)
        rng = np.random.default_rng(42)
        self.model.train()
        for epoch in range(self.epochs):
            order, losses = rng.permutation(len(texts)), []
            for i in range(0, len(order), self.batch_size):
                idx = order[i : i + self.batch_size]
                labels = torch.tensor(y[idx], dtype=torch.long, device=self.device)
                loss = self.model(**self._encode([texts[j] for j in idx]), labels=labels).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
                losses.append(loss.item())
            print(f"  tur {epoch + 1}/{self.epochs}, ortalama kayıp {np.mean(losses):.4f}")
        return self

    def predict(self, texts: list[str]) -> np.ndarray:
        self.model.eval()
        out = []
        with self.torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                logits = self.model(**self._encode(texts[i : i + self.batch_size])).logits
                out.append(logits.argmax(dim=-1).cpu().numpy())
        return np.concatenate(out)


def measure(model: Any, train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict[str, Any]:
    def labels(df: pd.DataFrame) -> np.ndarray:
        return (df["label"] == "spam").astype(int).to_numpy()

    start = time.perf_counter()
    model.fit(train_df["text"].tolist(), labels(train_df))
    trained = time.perf_counter()
    overall = evaluate(model, test_df["text"].tolist(), labels(test_df))
    predict_ms = (time.perf_counter() - trained) / len(test_df) * 1000
    return {
        "all": overall,
        **evaluate_sets(model, test_df),
        "train_seconds": round(trained - start, 1),
        "ms_per_message": round(predict_ms, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Kullanılan modeli BERTurk ile karşılaştır")
    parser.add_argument("--db", type=Path, default=ROOT / "data" / "collector.db")
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()

    df = build_training_frame(args.db)
    is_test = split_mask(df)
    train_df, test_df = df[~is_test], df[is_test]
    try:
        bert = BertClassifier(epochs=args.epochs)
    except ImportError as exc:
        raise SystemExit("Önce kurun: pip install -r requirements-bert.txt") from exc

    results = {
        BASELINE: measure(make_pipeline(candidate_models()[BASELINE]), train_df, test_df),
        "BERTurk": measure(bert, train_df, test_df),
    }
    print(f"\n{'':<24}{'tümü':>8}{'en':>8}{'tr':>8}{'günlük':>8}{'eğitim':>10}{'ms/mesaj':>10}")
    for name, r in results.items():
        f1 = "".join(f"{r[k]['f1']:>8.3f}" if k in r else f"{'-':>8}" for k in SETS)
        print(f"{name:<24}{f1}{r['train_seconds']:>9}s{r['ms_per_message']:>10}")
    OUTPUT.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nF1 değerleri. Ayrıntılar: {OUTPUT}")


if __name__ == "__main__":
    main()
