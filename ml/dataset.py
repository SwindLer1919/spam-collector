from __future__ import annotations

import io
import sqlite3
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
BASE_DATASET = RAW_DIR / "sms_spam.tsv"

# UCI erişilemezse aynı dosyanın GitHub kopyası
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
MIRROR_TSV_URL = (
    "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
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
    base = load_base_dataset()
    collected = load_collected(db_path)
    df = pd.concat([base, collected], ignore_index=True)
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"] != ""]
    # aynı metin iki kez varsa kullanıcının etiketi kalsın
    df = df.drop_duplicates(subset="text", keep="last").reset_index(drop=True)
    return df
