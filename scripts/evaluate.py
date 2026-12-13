from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import mlflow
from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader

from wheat_fcos.data import GWHDataset, collate_fn
from wheat_fcos.engine import evaluate
from wheat_fcos.inference import decode, preprocess_image
from wheat_fcos.model import FCOS


@torch.no_grad()
def save_examples(model, dataset, device, image_size, out_dir, limit=12):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    categories = set()
    for path, gt_values in dataset.samples:
        image = Image.open(path).convert("RGB")
        tensor, _ = preprocess_image(image, image_size)
        pred = decode(model(tensor.unsqueeze(0).to(device)), image_size, score_threshold=0.05)[0]
        gt = torch.tensor(gt_values, dtype=torch.float32, device=device).reshape(-1, 4)
        boxes, scores = pred["boxes"], pred["scores"]
        matched_gt = set()
        matched_pred = set()
        if len(boxes) and len(gt):
            a = boxes[:, None, :]
            b = gt[None, :, :]
            lt = torch.maximum(a[..., :2], b[..., :2]); rb = torch.minimum(a[..., 2:], b[..., 2:])
            wh = (rb - lt).clamp(min=0); inter = wh[..., 0] * wh[..., 1]
            area_a = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])
            area_b = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
            ious = inter / (area_a + area_b - inter).clamp(min=1e-6)
            for pi in scores.argsort(descending=True).tolist():
                value, gi = ious[pi].max(0)
                if value >= 0.5 and int(gi) not in matched_gt:
                    matched_gt.add(int(gi)); matched_pred.add(pi)
        has_tp = bool(matched_pred)
        has_fp = len(boxes) > len(matched_pred)
        has_fn = len(gt) > len(matched_gt)
        label = "TP" if has_tp else "FP" if has_fp else "FN" if has_fn else "empty"
        if label == "empty" or label in categories:
            continue
        categories.add(label)
        draw = ImageDraw.Draw(image)
        sx, sy = image.width / image_size, image.height / image_size
        for box in gt.detach().cpu().tolist():
            draw.rectangle((box[0]*sx, box[1]*sy, box[2]*sx, box[3]*sy), outline="#25a244", width=2)
        for i, box in enumerate(boxes.detach().cpu().tolist()):
            color = "#ff7b00" if i in matched_pred else "#e63946"
            xyxy = (box[0]*sx, box[1]*sy, box[2]*sx, box[3]*sy)
            draw.rectangle(xyxy, outline=color, width=3)
            draw.text((xyxy[0], xyxy[1]), f"{scores[i].item():.2f}", fill=color, stroke_width=2, stroke_fill="white")
        draw.text((8, 8), "GT: green | matched: orange | unmatched prediction: red", fill="white", stroke_width=2, stroke_fill="black")
        image.save(out_dir / f"{label}_{Path(path).stem}.jpg", quality=92)
        saved += 1
        if saved >= limit or {"TP", "FP", "FN"}.issubset(categories):
            break
    return {"saved": saved, "categories": sorted(categories)}


def main():
    p = argparse.ArgumentParser(description="Оценка сохранённого checkpoint FCOS")
    p.add_argument("--data-dir", default=os.getenv("DATA_DIR", "data/raw"))
    p.add_argument("--split", choices=("val", "test"), default="test")
    p.add_argument("--checkpoint", default=os.getenv("CHECKPOINT", "artifacts/best/model.pt"))
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    size = int(checkpoint["image_size"])
    model = FCOS(**checkpoint.get("model_config", {})).to(device)
    model.load_state_dict(checkpoint["model_state"])
    dataset = GWHDataset(args.data_dir, args.split, size, augment=False)
    loader = DataLoader(dataset, args.batch_size, shuffle=False, num_workers=args.workers, collate_fn=collate_fn)
    metrics = evaluate(model, loader, device, size)
    examples = save_examples(model, dataset, device, size,
                             Path(args.checkpoint).parent / f"examples_{args.split}")
    result = {"split": args.split, "images": len(dataset), "metrics": metrics,
              "checkpoint_run_id": checkpoint.get("run_id"), "examples": examples}
    print(json.dumps(result, indent=2))
    out = os.path.join(os.path.dirname(args.checkpoint), f"{args.split}_metrics.json")
    with open(out, "w", encoding="utf-8") as f: json.dump(result, f, indent=2)
    if checkpoint.get("run_id"):
        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns"))
        client = mlflow.tracking.MlflowClient()
        client.log_metric(checkpoint["run_id"], f"{args.split}_images", len(dataset))
        for key, value in metrics.items():
            client.log_metric(checkpoint["run_id"], f"{args.split}_{key}", float(value))
        client.log_artifact(checkpoint["run_id"], out, artifact_path=args.split)
        for image_path in (Path(args.checkpoint).parent / f"examples_{args.split}").glob("*.jpg"):
            client.log_artifact(checkpoint["run_id"], str(image_path), artifact_path=f"{args.split}/examples")


if __name__ == "__main__":
    main()
