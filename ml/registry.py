"""Eğitilen modellerin geçmişi: kaydetme, listeleme ve geri alma."""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import joblib
import sklearn

from ml.preprocess import PREPROCESS_VERSION

KEEP_VERSIONS = 10


class VersionError(RuntimeError):
    pass


def write_atomic(path: Path, write: Callable[[Path], Any]) -> None:
    # yazma yarıda kesilirse eski dosya bozulmadan kalsın
    tmp = path.with_name(path.name + ".tmp")
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def read_metadata(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def is_compatible(metadata: dict[str, Any]) -> bool:
    return (
        metadata.get("preprocess_version") == PREPROCESS_VERSION
        and metadata.get("sklearn_version") == sklearn.__version__
    )


def history_dir(model_path: Path) -> Path:
    return model_path.parent / "history"


def save_version(pipeline: Any, metadata: dict[str, Any], model_path: Path) -> None:
    folder = history_dir(model_path) / metadata["version"]
    folder.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(metadata, indent=2, ensure_ascii=False)
    try:
        write_atomic(folder / "model.joblib", lambda p: joblib.dump(pipeline, p, compress=3))
        write_atomic(folder / "metadata.json", lambda p: p.write_text(payload, encoding="utf-8"))
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise


def list_versions(model_path: Path, metadata_path: Path) -> list[dict[str, Any]]:
    active = read_metadata(metadata_path).get("version")
    versions = []
    for folder in history_dir(model_path).glob("*"):
        meta = read_metadata(folder / "metadata.json")
        if meta.get("version") != folder.name:
            continue
        versions.append(
            {
                "version": folder.name,
                "model_name": meta["model_name"],
                "trained_at": meta["trained_at"],
                "n_samples": meta["n_samples"],
                "n_collected": meta["n_collected"],
                "f1": meta["test_metrics"]["f1"],
                "active": folder.name == active,
                "compatible": is_compatible(meta),
            }
        )
    return sorted(versions, key=lambda v: v["version"], reverse=True)


def activate(version: str, model_path: Path, metadata_path: Path) -> None:
    # sürüm adı yalnızca listeden seçilebilir, dışarıdan gelen metin yola eklenmez
    known = {v["version"]: v for v in list_versions(model_path, metadata_path)}
    if version not in known:
        raise KeyError(version)
    if not known[version]["compatible"]:
        raise VersionError("Bu sürüm, uygulamanın güncel ön işlemesiyle uyumlu değil")
    folder = history_dir(model_path) / version
    write_atomic(model_path, lambda p: shutil.copyfile(folder / "model.joblib", p))
    write_atomic(metadata_path, lambda p: shutil.copyfile(folder / "metadata.json", p))


def prune(model_path: Path, metadata_path: Path, keep: int = KEEP_VERSIONS) -> None:
    for v in list_versions(model_path, metadata_path)[keep:]:
        if not v["active"]:
            shutil.rmtree(history_dir(model_path) / v["version"], ignore_errors=True)
