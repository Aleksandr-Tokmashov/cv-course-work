from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import torch
from torch.utils.data import DataLoader

from wheat_fcos.data import GWHDataset, collate_fn
from wheat_fcos.engine import evaluate, train_epoch
from wheat_fcos.model import FCOS


def parse_args():
    p = argparse.ArgumentParser(description="Обучение FCOS на GWHD 2021")
    p.add_argument("--data-dir", default=os.getenv("DATA_DIR", "data/raw"))
    p.add_argument("--output-dir", default=os.getenv("OUTPUT_DIR", "artifacts"))
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--image-size", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--backbone", choices=("tiny", "resnet18"), default="tiny",
                   help="tiny — собственная базовая модель; resnet18 — эксперимент с transfer learning")
    p.add_argument("--pretrained-backbone", action="store_true",
                   help="инициализировать ResNet-18 весами ImageNet")
    p.add_argument("--amp", action="store_true", help="смешанная точность вычислений для CUDA")
    return p.parse_args()


def main():
    args = parse_args()
    if args.epochs < 1:
        raise ValueError("Число эпох должно быть не меньше 1")
    if args.pretrained_backbone and args.backbone != "resnet18":
        raise ValueError("Параметр --pretrained-backbone можно использовать только с --backbone resnet18")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = GWHDataset(args.data_dir, "train", args.image_size, augment=True)
    val_ds = GWHDataset(args.data_dir, "val", args.image_size, augment=False)
    train_names = {path.stem for path, _ in train_ds.samples}
    val_names = {path.stem for path, _ in val_ds.samples}
    overlap = train_names & val_names
    if overlap:
        raise ValueError(
            f"Найдены общие изображения в train и validation ({len(overlap)} имён), "
            f"например: {sorted(overlap)[:5]}"
        )

    train_objects = sum(len(boxes) for _, boxes in train_ds.samples)
    val_objects = sum(len(boxes) for _, boxes in val_ds.samples)
    train_loader = DataLoader(
        train_ds, args.batch_size, shuffle=True, num_workers=args.workers,
        pin_memory=device.type == "cuda", collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds, args.batch_size, shuffle=False, num_workers=args.workers,
        pin_memory=device.type == "cuda", collate_fn=collate_fn,
    )

    model = FCOS(
        backbone=args.backbone,
        pretrained_backbone=args.pretrained_backbone,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")

    best_dir = Path(args.output_dir) / "best"
    best_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best_map = -1.0

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("wheat-fcos")
    with mlflow.start_run(run_name=f"fcos-gwhd-2021-{args.backbone}") as run:
        params = {
            **vars(args),
            "architecture": f"educational-fcos-residual-fpn-{args.backbone}",
            "device": str(device),
            "train_split": str(train_ds.csv_path),
            "val_split": str(val_ds.csv_path),
            "train_images": len(train_ds),
            "val_images": len(val_ds),
            "num_classes": 1,
            "train_wheat_heads": train_objects,
            "val_wheat_heads": val_objects,
            "optimizer": "AdamW",
            "scheduler": "CosineAnnealingLR",
        }
        mlflow.log_params(params)
        (best_dir / "experiment.txt").write_text(run.info.run_id + "\n", encoding="utf-8")

        for epoch in range(1, args.epochs + 1):
            train_metrics = train_epoch(
                model, train_loader, optimizer, device, scaler,
                args.amp and device.type == "cuda",
            )
            val_metrics = evaluate(model, val_loader, device, args.image_size)
            scheduler.step()
            row = {
                "epoch": epoch,
                "lr": optimizer.param_groups[0]["lr"],
                **train_metrics,
                **{f"val_{key}": value for key, value in val_metrics.items()},
            }
            history.append(row)
            mlflow.log_metrics(
                {key: float(value) for key, value in row.items() if key != "epoch"},
                step=epoch,
            )
            print(json.dumps(row, ensure_ascii=False), flush=True)

            checkpoint = {
                "model_state": model.state_dict(),
                "model_config": {
                    "num_classes": 1,
                    "channels": 128,
                    "backbone": args.backbone,
                    "pretrained_backbone": False,
                },
                "image_size": args.image_size,
                "epoch": epoch,
                "val_metrics": val_metrics,
                "run_id": run.info.run_id,
                "seed": args.seed,
                "history": history,
            }
            (best_dir / "history.json").write_text(
                json.dumps(history, indent=2), encoding="utf-8",
            )
            if val_metrics["map50"] > best_map:
                best_map = val_metrics["map50"]
                torch.save(checkpoint, best_dir / "model.pt")
                (best_dir / "metrics.json").write_text(
                    json.dumps({"best_epoch": epoch, **val_metrics}, indent=2),
                    encoding="utf-8",
                )

        metric_keys = [
            key for key in history[0]
            if key.startswith("train_") or key.startswith("val_")
        ]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        epochs = [row["epoch"] for row in history]
        for key in metric_keys:
            if "loss" in key:
                axes[0].plot(epochs, [row[key] for row in history], label=key)
            elif key in ("val_map50", "val_precision50", "val_recall50"):
                axes[1].plot(epochs, [row[key] for row in history], label=key)
        axes[0].set_title("Потери")
        axes[1].set_title("Метрики на validation")
        for axis in axes:
            axis.set_xlabel("Эпоха")
            axis.legend()
        fig.tight_layout()
        fig.savefig(best_dir / "curves.png", dpi=150)
        plt.close(fig)
        mlflow.log_artifacts(str(best_dir), artifact_path="best")
        mlflow.log_metric("best_val_map50", best_map)

    print(f"Лучший validation mAP@0.5={best_map:.4f}; checkpoint: {best_dir / 'model.pt'}", flush=True)


if __name__ == "__main__":
    main()
