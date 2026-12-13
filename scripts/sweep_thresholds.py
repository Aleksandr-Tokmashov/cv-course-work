"""Сравнение порогов confidence FCOS за один проход по выборке."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from wheat_fcos.data import GWHDataset, collate_fn
from wheat_fcos.engine import box_iou
from wheat_fcos.inference import decode
from wheat_fcos.model import FCOS


def metrics_at_threshold(records, total_gt: int, count_abs_error: float, image_count: int):
    records.sort(key=lambda item: item[0], reverse=True)
    if not records or total_gt == 0:
        return {"map50": 0.0, "precision50": 0.0, "recall50": 0.0,
                "count_mae": count_abs_error / max(image_count, 1)}
    tp = torch.tensor([int(ok) for _, ok in records], dtype=torch.float32)
    fp = 1 - tp
    cum_tp, cum_fp = tp.cumsum(0), fp.cumsum(0)
    recall = cum_tp / total_gt
    precision = cum_tp / (cum_tp + cum_fp).clamp(min=1)
    recall_points = torch.linspace(0, 1, 101)
    ap = torch.stack([
        precision[recall >= point].max() if (recall >= point).any() else torch.tensor(0.)
        for point in recall_points
    ]).mean().item()
    return {"map50": ap, "precision50": precision[-1].item(), "recall50": recall[-1].item(),
            "count_mae": count_abs_error / max(image_count, 1)}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="Сравнение порогов confidence FCOS на validation")
    parser.add_argument("--data-dir", default=os.getenv("DATA_DIR", "data/raw"))
    parser.add_argument("--checkpoint", default=os.getenv("CHECKPOINT", "artifacts/best/model.pt"))
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--thresholds", nargs="+", type=float, default=[0.05, 0.1, 0.15, 0.2, 0.3, 0.4])
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if not args.thresholds or any(value < 0 or value > 1 for value in args.thresholds):
        raise ValueError("Пороги должны находиться в диапазоне от 0 до 1")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    image_size = int(checkpoint["image_size"])
    model = FCOS(**checkpoint.get("model_config", {})).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    dataset = GWHDataset(args.data_dir, args.split, image_size, augment=False)
    loader = DataLoader(dataset, args.batch_size, shuffle=False, num_workers=args.workers,
                        collate_fn=collate_fn)

    thresholds = sorted(set(args.thresholds))
    min_threshold = thresholds[0]
    records = {threshold: [] for threshold in thresholds}
    count_errors = {threshold: 0.0 for threshold in thresholds}
    total_gt = 0

    for images, targets in tqdm(loader, desc=f"Подбор порога ({args.split})", unit="пакет", dynamic_ncols=True):
        predictions = decode(model(images.to(device)), image_size, score_threshold=min_threshold)
        for prediction, target in zip(predictions, targets):
            gt = target["boxes"].to(device)
            boxes, scores = prediction["boxes"], prediction["scores"]
            total_gt += len(gt)

            order = scores.argsort(descending=True)
            sorted_scores = scores[order]
            matched = torch.zeros((len(gt),), dtype=torch.bool, device=device)
            if len(boxes) and len(gt):
                overlaps = box_iou(boxes[order], gt)
            else:
                overlaps = torch.zeros((len(order), len(gt)), device=device)

            true_positives = []
            for rank in range(len(order)):
                if len(gt):
                    iou, gt_idx = overlaps[rank].max(0)
                    is_tp = bool(iou >= 0.5 and not matched[gt_idx])
                    if is_tp:
                        matched[gt_idx] = True
                else:
                    is_tp = False
                true_positives.append(is_tp)

            for threshold in thresholds:
                selected = sorted_scores >= threshold
                count_errors[threshold] += abs(int(selected.sum()) - len(gt))
                records[threshold].extend(
                    (float(score), true_positives[index])
                    for index, score in enumerate(sorted_scores)
                    if bool(selected[index])
                )

    result = {
        "split": args.split,
        "images": len(dataset),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_run_id": checkpoint.get("run_id"),
        "thresholds": {
            str(threshold): metrics_at_threshold(records[threshold], total_gt,
                                                 count_errors[threshold], len(dataset))
            for threshold in thresholds
        },
    }
    output = Path(args.checkpoint).parent / f"threshold_sweep_{args.split}.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    print(f"Saved: {output}", flush=True)


if __name__ == "__main__":
    main()
