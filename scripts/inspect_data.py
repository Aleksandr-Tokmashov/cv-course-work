from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def row_boxes(value: str) -> int:
    value = (value or "").strip()
    return 0 if not value or value.lower() == "no_box" else len(value.split(";"))


def main():
    p = argparse.ArgumentParser(description="Сводка официальных split-ов GWHD и проверка их пересечений")
    p.add_argument("--data-dir", default="data/raw")
    args = p.parse_args()
    root = Path(args.data_dir)
    report, names_by_split = {}, {}
    for split in ("train", "val", "test"):
        files = list(root.rglob(f"competition_{split}.csv"))
        if not files:
            raise FileNotFoundError(f"Файл competition_{split}.csv не найден в {root}")
        with files[0].open(newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
        names = [Path(row["image_name"]).stem for row in rows]
        duplicate_names = sorted(name for name, count in Counter(names).items() if count > 1)
        names_by_split[split] = set(names)
        domains = Counter(row.get("domain", "unknown") for row in rows)
        report[split] = {"csv": str(files[0]), "images": len(rows),
                         "unique_image_names": len(set(names)),
                         "duplicate_name_rows": len(rows) - len(set(names)),
                         "duplicate_name_examples": duplicate_names[:10],
                         "wheat_heads": sum(row_boxes(row.get("BoxesString", "")) for row in rows),
                         "domains": dict(sorted(domains.items()))}
    overlaps = {}
    for i, left in enumerate(("train", "val", "test")):
        for right in ("train", "val", "test")[i + 1:]:
            common = sorted(names_by_split[left] & names_by_split[right])
            overlaps[f"{left}_{right}"] = {"count": len(common), "examples": common[:10]}
    report["overlaps"] = overlaps
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if any(v["count"] for v in overlaps.values()):
        raise SystemExit("Найдены пересечения между split-ами; устраните их перед обучением или оценкой модели.")


if __name__ == "__main__":
    main()
