from __future__ import annotations

import os
import hashlib
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm


def main():
    data_dir = Path(os.getenv("DATA_DIR", "data/raw"))
    variant = os.getenv("DATASET_VARIANT", "official_png").lower()
    variants = {
        "official_png": {
            "archive": "gwhd_2021.zip",
            "url": "https://zenodo.org/records/5092309/files/gwhd_2021.zip?download=1",
            "md5": "22b4b542c9ae7e056d7fcdeae9ecaed5",
        },
        "compressed_jpg": {
            "archive": "gwhd2021jpg.zip",
            "url": "https://zenodo.org/records/8062267/files/gwhd2021jpg.zip?download=1",
            "md5": "92b0232d78420d1ddc1894fba89933b0",
        },
    }
    if variant not in variants:
        raise ValueError(f"Значение DATASET_VARIANT должно быть одним из: {', '.join(variants)}")
    config = variants[variant]
    archive = Path(os.getenv("ARCHIVE_PATH", f"data/{config['archive']}"))
    url = os.getenv("ZENODO_URL", config["url"])
    expected_md5 = os.getenv("ZENODO_MD5", config["md5"]).lower()
    data_dir.mkdir(parents=True, exist_ok=True)
    archive.parent.mkdir(parents=True, exist_ok=True)
    if list(data_dir.rglob("competition_train.csv")):
        print(f"Dataset already unpacked: {data_dir}")
        return
    if not archive.exists():
        response = requests.get(url, stream=True, timeout=(30, 180))
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))
        partial = archive.with_suffix(archive.suffix + ".part")
        with partial.open("wb") as handle, tqdm(total=total, unit="B", unit_scale=True, desc="Датасет GWHD 2021") as bar:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)
                    bar.update(len(chunk))
        partial.replace(archive)
    digest = hashlib.md5()
    with archive.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected_md5:
        raise RuntimeError(f"Контрольная сумма архива датасета не совпала: ожидалась {expected_md5}, получена {digest.hexdigest()}")
    with zipfile.ZipFile(archive) as zf:
        root = data_dir.resolve()
        for member in zf.infolist():
            target = (data_dir / member.filename).resolve()
            if target != root and root not in target.parents:
                raise ValueError(f"В архиве обнаружен небезопасный путь: {member.filename}")
        zf.extractall(data_dir)
    expected = list(data_dir.rglob("competition_train.csv"))
    if not expected:
        raise RuntimeError(f"Архив распакован, но competition_train.csv не найден в {data_dir}")
    print(f"Dataset ready: {data_dir} ({variant}; {len(expected)} train annotation CSV)")


if __name__ == "__main__":
    main()
