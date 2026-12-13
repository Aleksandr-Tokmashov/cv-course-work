from __future__ import annotations

import csv
import random
import re
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

from .transforms import image_to_tensor


def parse_boxes(value: str) -> list[list[float]]:
    value = (value or "").strip()
    if not value or value.lower() == "no_box":
        return []
    boxes = []
    for item in value.split(";"):
        coords = [float(v) for v in re.split(r"[\s,]+", item.strip().strip("[]")) if v]
        if len(coords) != 4:
            raise ValueError(f"Ожидались четыре координаты рамки, получено: {item!r}")
        x1, y1, x2, y2 = coords
        if x2 > x1 and y2 > y1:
            boxes.append([x1, y1, x2, y2])
    return boxes


class GWHDataset(Dataset):
    def __init__(self, root: str | Path, split: str = "train", image_size: int = 512,
                 augment: bool = False):
        self.root = Path(root)
        self.split = split
        self.image_size = image_size
        self.augment = augment and split == "train"
        csv_candidates = list(self.root.rglob(f"competition_{split}.csv"))
        if not csv_candidates:
            raise FileNotFoundError(f"Файл competition_{split}.csv не найден в {self.root}; сначала запустите scripts/download_data.py")
        self.csv_path = csv_candidates[0]
        self.image_root = self.csv_path.parent
        rows = list(csv.DictReader(self.csv_path.open(newline="", encoding="utf-8-sig")))
        if not rows:
            raise ValueError(f"В файле разметки нет записей: {self.csv_path}")
        image_paths = [*self.root.rglob("*.png"), *self.root.rglob("*.jpg"), *self.root.rglob("*.jpeg")]
        names = {Path(p).stem: p for p in image_paths}
        merged_boxes: dict[Path, list[list[float]]] = {}
        for row in rows:
            name = Path(row.get("image_name", "")).stem
            path = names.get(name)
            if path is None:
                for suffix in (".png", ".jpg", ".jpeg"):
                    candidate = self.image_root / "images" / f"{name}{suffix}"
                    if candidate.is_file():
                        path = candidate
                        break
            if path is None:
                continue
            resolved_path = Path(path)
            merged_boxes.setdefault(resolved_path, []).extend(parse_boxes(row.get("BoxesString", "")))

        self.samples = []
        for path, boxes in merged_boxes.items():
            unique_boxes = list(dict.fromkeys(tuple(box) for box in boxes))
            self.samples.append((path, [list(box) for box in unique_boxes]))
        if not self.samples:
            raise FileNotFoundError(f"Не найдены PNG/JPEG-изображения, соответствующие разметке {self.csv_path}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict[str, Any]]:
        path, raw_boxes = self.samples[index]
        image = Image.open(path).convert("RGB")
        width, height = image.size
        sx, sy = self.image_size / width, self.image_size / height
        boxes = torch.tensor(raw_boxes, dtype=torch.float32).reshape(-1, 4)
        if boxes.numel():
            boxes[:, [0, 2]] *= sx
            boxes[:, [1, 3]] *= sy
        if self.augment and random.random() < 0.5:
            image = ImageOps.mirror(image)
            if boxes.numel():
                x1 = self.image_size - boxes[:, 2]
                x2 = self.image_size - boxes[:, 0]
                boxes[:, 0], boxes[:, 2] = x1, x2
        tensor = image_to_tensor(image, self.image_size)
        return tensor, {"boxes": boxes, "labels": torch.ones((len(boxes),), dtype=torch.long),
                        "image_id": index, "orig_size": (height, width), "path": str(path)}


def collate_fn(batch: list[tuple[torch.Tensor, dict[str, Any]]]):
    images, targets = zip(*batch)
    return torch.stack(images), list(targets)
