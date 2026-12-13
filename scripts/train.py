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
    p = argparse.ArgumentParser(description="Обучение учебной реализации FCOS на GWHD 2021")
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
                   help="tiny — собственная базовая модель проекта; resnet18 — эксперимент с transfer learning")
    p.add_argument("--pretrained-backbone", action="store_true",
                   help="инициализировать ResNet-18 весами ImageNet")
    p.add_argument("--resume-from", type=Path, default=None,
                   help="продолжить обучение из checkpoint; --epochs задаёт итоговый номер эпохи")
    p.add_argument("--max-train-images", type=int, default=0, help="0 — использовать весь официальный train split")
    p.add_argument("--max-val-images", type=int, default=0, help="0 — использовать весь официальный validation split")
    p.add_argument("--amp", action="store_true", help="смешанная точность вычислений, рекомендуется для CUDA")
    return p.parse_args()


def main():
    args = parse_args()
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
        raise ValueError(f"Найдены общие изображения в train и validation ({len(overlap)} имён), например: {sorted(overlap)[:5]}")
    train_objects = sum(len(boxes) for _, boxes in train_ds.samples)
    val_objects = sum(len(boxes) for _, boxes in val_ds.samples)
    if args.max_train_images:
        train_ds.samples = train_ds.samples[:args.max_train_images]
    if args.max_val_images:
        val_ds.samples = val_ds.samples[:args.max_val_images]
    train_loader = DataLoader(train_ds, args.batch_size, shuffle=True, num_workers=args.workers,
                              pin_memory=device.type == "cuda", collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, args.batch_size, shuffle=False, num_workers=args.workers,
                            pin_memory=device.type == "cuda", collate_fn=collate_fn)
    model = FCOS(
        backbone=args.backbone,
        pretrained_backbone=args.pretrained_backbone and args.resume_from is None,
    ).to(device)

    resume_checkpoint = None
    start_epoch = 1
    if args.resume_from is not None:
        if not args.resume_from.is_file():
            raise FileNotFoundError(f"Checkpoint не найден: {args.resume_from}")
        resume_checkpoint = torch.load(args.resume_from, map_location=device, weights_only=False)
        if "model_state" not in resume_checkpoint:
            raise ValueError(f"В checkpoint отсутствует model_state: {args.resume_from}")
        checkpoint_backbone = resume_checkpoint.get("model_config", {}).get("backbone", "tiny")
        if checkpoint_backbone != args.backbone:
            raise ValueError(
                f"В checkpoint используется backbone={checkpoint_backbone}, но задан --backbone={args.backbone}. "
                "Продолжайте обучение с тем же backbone или начните отдельный эксперимент."
            )
        model.load_state_dict(resume_checkpoint["model_state"])
        start_epoch = int(resume_checkpoint.get("epoch", 0)) + 1
        if start_epoch > args.epochs:
            raise ValueError(
                f"В checkpoint уже сохранена эпоха {start_epoch - 1}, а --epochs={args.epochs}. "
                "Укажите в --epochs больший итоговый номер эпохи."
            )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if resume_checkpoint is not None and "optimizer_state" in resume_checkpoint:
        optimizer.load_state_dict(resume_checkpoint["optimizer_state"])

    scheduler_state = resume_checkpoint.get("scheduler_state") if resume_checkpoint else None
    if scheduler_state and scheduler_state.get("T_max") == args.epochs:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        scheduler.load_state_dict(scheduler_state)
    else:
        # В старых checkpoint сохранены только веса. Устанавливаем расписание learning rate
        # на эпоху checkpoint; --epochs задаёт итоговый номер эпохи обучения.
        for group in optimizer.param_groups:
            group["initial_lr"] = args.lr
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, last_epoch=start_epoch - 2
        )

    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    if resume_checkpoint is not None and "scaler_state" in resume_checkpoint:
        scaler.load_state_dict(resume_checkpoint["scaler_state"])
    output_dir = Path(args.output_dir)
    best_dir = output_dir / "best"
    last_dir = output_dir / "last"
    best_dir.mkdir(parents=True, exist_ok=True)
    last_dir.mkdir(parents=True, exist_ok=True)

    history = []
    if resume_checkpoint is not None:
        history = resume_checkpoint.get("history", [])
        if not history:
            previous_history = args.resume_from.parent / "history.json"
            if previous_history.is_file():
                history = json.loads(previous_history.read_text(encoding="utf-8"))
        best_path = best_dir / "model.pt"
        if not best_path.exists():
            torch.save(resume_checkpoint, best_path)

    best_map = max(
        (float(row.get("val_map50", -1.0)) for row in history),
        default=float((resume_checkpoint or {}).get("val_metrics", {}).get("map50", -1.0)),
    )
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("wheat-fcos")
    with mlflow.start_run(run_name="fcos-gwhd-2021") as run:
        params = {**vars(args), "resume_from": str(args.resume_from) if args.resume_from else "",
                  "start_epoch": start_epoch, "architecture": f"educational-fcos-residual-fpn-{args.backbone}",
                  "device": str(device),
                  "pretrained_backbone": args.pretrained_backbone,
                  "train_split": str(train_ds.csv_path), "val_split": str(val_ds.csv_path),
                  "train_images": len(train_ds), "val_images": len(val_ds), "num_classes": 1,
                  "train_wheat_heads": train_objects, "val_wheat_heads": val_objects,
                  "optimizer": "AdamW", "scheduler": "CosineAnnealingLR"}
        mlflow.log_params(params)
        (best_dir / "experiment.txt").write_text(run.info.run_id + "\n", encoding="utf-8")
        for epoch in range(start_epoch, args.epochs + 1):
            train_metrics = train_epoch(model, train_loader, optimizer, device, scaler, args.amp and device.type == "cuda")
            val_metrics = evaluate(model, val_loader, device, args.image_size)
            scheduler.step()
            row = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"], **train_metrics,
                   **{f"val_{k}": v for k, v in val_metrics.items()}}
            history.append(row)
            mlflow.log_metrics({k: float(v) for k, v in row.items() if k != "epoch"}, step=epoch)
            print(json.dumps(row, ensure_ascii=False), flush=True)

            checkpoint = {
                "model_state": model.state_dict(),
                # Checkpoint уже содержит все веса backbone; при инференсе нужно
                # восстановить архитектуру без повторной загрузки весов ImageNet.
                "model_config": {"num_classes": 1, "channels": 128, "backbone": args.backbone,
                                 "pretrained_backbone": False},
                "image_size": args.image_size,
                "epoch": epoch,
                "val_metrics": val_metrics,
                "run_id": run.info.run_id,
                "seed": args.seed,
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "scaler_state": scaler.state_dict(),
                "history": history,
            }
            torch.save(checkpoint, last_dir / "model.pt")
            (best_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

            if val_metrics["map50"] > best_map:
                best_map = val_metrics["map50"]
                torch.save(checkpoint, best_dir / "model.pt")
                (best_dir / "metrics.json").write_text(json.dumps({"best_epoch": epoch, **val_metrics}, indent=2), encoding="utf-8")
        keys = [k for k in history[0] if k.startswith("train_") or k.startswith("val_")]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        xs = [x["epoch"] for x in history]
        for key in keys:
            if "loss" in key:
                axes[0].plot(xs, [x[key] for x in history], label=key)
            elif key in ("val_map50", "val_precision50", "val_recall50"):
                axes[1].plot(xs, [x[key] for x in history], label=key)
        axes[0].set_title("Loss"); axes[1].set_title("Validation metrics")
        for ax in axes: ax.set_xlabel("Epoch"); ax.legend()
        fig.tight_layout(); fig.savefig(best_dir / "curves.png", dpi=150); plt.close(fig)
        mlflow.log_artifacts(str(best_dir), artifact_path="best")
        mlflow.log_metric("best_val_map50", best_map)
    print(f"Best validation mAP@0.5={best_map:.4f}; checkpoint: {best_dir / 'model.pt'}", flush=True)


if __name__ == "__main__":
    main()
