from __future__ import annotations

import csv
import io
import sqlite3
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
BASE_DATASET = RAW_DIR / "sms_spam.tsv"
TURKISH_DATASET = RAW_DIR / "turkish_sms.csv"
SEED_DIR = ROOT / "data" / "seed"
TURKISH_SEED = SEED_DIR / "turkish_train.csv"
TURKISH_EVAL = SEED_DIR / "turkish_eval.csv"

# UCI erişilemezse aynı dosyanın GitHub kopyası
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
MIRROR_TSV_URL = (
    "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
)
# Karasoy & Ballı (2021), https://doi.org/10.1007/s13369-021-06187-1
TURKISH_CSV_URL = (
    "https://raw.githubusercontent.com/onrkrsy/TurkishSMS-Collection/"
    "1bf571bf52dbd1f3b1f87110112da64983751f96/TurkishSMSCollection.csv"
)


def _fetch(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "spam-collector/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def download_dataset(force: bool = False) -> Path:
    if BASE_DATASET.exists() and not force:
        print(f"Veri seti zaten mevcut: {BASE_DATASET}")
        return BASE_DATASET
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    try:
        payload = _fetch(UCI_ZIP_URL)
        with zipfile.ZipFile(io.BytesIO(payload)) as zf:
            content = zf.read("SMSSpamCollection")
        print("UCI resmi kaynağından indirildi.")
    except Exception as exc:
        print(f"UCI kaynağına ulaşılamadı ({exc}); GitHub yansısı deneniyor...")
        content = _fetch(MIRROR_TSV_URL)
    BASE_DATASET.write_bytes(content)
    print(f"Veri seti kaydedildi: {BASE_DATASET}")
    return BASE_DATASET


def download_turkish_dataset(force: bool = False) -> Path:
    if TURKISH_DATASET.exists() and not force:
        print(f"Türkçe veri seti zaten mevcut: {TURKISH_DATASET}")
        return TURKISH_DATASET
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    TURKISH_DATASET.write_bytes(_fetch(TURKISH_CSV_URL))
    print(f"Türkçe veri seti kaydedildi: {TURKISH_DATASET}")
    return TURKISH_DATASET


def load_turkish_dataset(path: Path = TURKISH_DATASET) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["text", "label", "source"])
    labels = {"1": "spam", "2": "ham"}
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = [
            (r[0], labels[r[1]], "tr_sms")
            for r in csv.reader(f, delimiter=";")
            if len(r) == 3 and r[1] in labels
        ]
    return pd.DataFrame(rows, columns=["text", "label", "source"])


def load_seed(path: Path, source: str) -> pd.DataFrame:
    """Elle yazılmış örnekler: açık veri setlerinde olmayan banka, kargo, kod mesajları."""
    df = pd.read_csv(path, sep=";", encoding="utf-8")
    df["source"] = source
    return df[["text", "label", "source"]]


def load_base_dataset(path: Path = BASE_DATASET) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} bulunamadı. Önce `python -m ml.download` komutunu çalıştırın."
        )
    df = pd.read_csv(
        path, sep="\t", header=None, names=["label", "text"], quoting=3, encoding="utf-8"
    )
    df["label"] = df["label"].str.strip().str.lower()
    df = df[df["label"].isin(["spam", "ham"])].dropna(subset=["text"])
    df["source"] = "uci"
    return df[["text", "label", "source"]]


def load_collected(db_path: Path | None) -> pd.DataFrame:
    empty = pd.DataFrame(columns=["text", "label", "source"])
    if db_path is None or not Path(db_path).exists():
        return empty
    with sqlite3.connect(db_path) as conn:
        try:
            df = pd.read_sql_query(
                "SELECT text, user_label AS label FROM messages WHERE user_label IS NOT NULL",
                conn,
            )
        except Exception:
            return empty
    df["source"] = "collected"
    return df


def build_training_frame(db_path: Path | None = None) -> pd.DataFrame:
    parts = [
        load_base_dataset(),
        load_turkish_dataset(),
        load_seed(TURKISH_SEED, "seed"),
        load_collected(db_path),
    ]
    df = pd.concat([p for p in parts if not p.empty], ignore_index=True)
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"] != ""]
    # aynı metin iki kez varsa kullanıcının etiketi kalsın
    df = df.drop_duplicates(subset="text", keep="last").reset_index(drop=True)
    return df
