from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import mlflow
import torch
from torch.utils.data import DataLoader

from wheat_fcos.data import GWHDataset, collate_fn
from wheat_fcos.engine import evaluate
from wheat_fcos.model import FCOS


def main():
    parser = argparse.ArgumentParser(description="Оценка сохранённой модели FCOS")
    parser.add_argument("--data-dir", default=os.getenv("DATA_DIR", "data/raw"))
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--checkpoint", default=os.getenv("CHECKPOINT", "artifacts/best/model.pt"))
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    device = torch.device("cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    image_size = int(checkpoint["image_size"])
    model = FCOS(**checkpoint.get("model_config", {})).to(device)
    model.load_state_dict(checkpoint["model_state"])

    dataset = GWHDataset(args.data_dir, args.split, image_size, augment=False)
    loader = DataLoader(
        dataset, args.batch_size, shuffle=False,
        num_workers=args.workers, collate_fn=collate_fn,
    )
    metrics = evaluate(model, loader, device, image_size)

    result = {
        "split": args.split,
        "images": len(dataset),
        "metrics": metrics,
        "checkpoint_run_id": checkpoint.get("run_id"),
    }
    output_path = Path(args.checkpoint).parent / f"{args.split}_metrics.json"
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))

    run_id = checkpoint.get("run_id")
    if run_id:
        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns"))
        client = mlflow.tracking.MlflowClient()
        client.log_metric(run_id, f"{args.split}_images", len(dataset))
        for name, value in metrics.items():
            client.log_metric(run_id, f"{args.split}_{name}", float(value))
        client.log_artifact(run_id, str(output_path), artifact_path=args.split)


if __name__ == "__main__":
    main()
