"""Training losses and detection metrics for the educational FCOS model."""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from tqdm import tqdm

from .inference import decode


def make_points(height: int, width: int, stride: int, device: torch.device) -> torch.Tensor:
    y, x = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device), indexing="ij")
    return torch.stack(((x.reshape(-1) + 0.5) * stride, (y.reshape(-1) + 0.5) * stride), dim=-1)


def assign_level(points: torch.Tensor, boxes: torch.Tensor, size_range: tuple[float, float]):
    n = points.shape[0]
    labels = torch.zeros((n,), dtype=torch.float32, device=points.device)
    distances = torch.zeros((n, 4), dtype=torch.float32, device=points.device)
    center_target = torch.zeros((n,), dtype=torch.float32, device=points.device)
    if boxes.numel() == 0:
        return labels, distances, center_target
    x, y = points[:, 0:1], points[:, 1:2]
    l = x - boxes[None, :, 0]
    t = y - boxes[None, :, 1]
    r = boxes[None, :, 2] - x
    b = boxes[None, :, 3] - y
    ltrb = torch.stack((l, t, r, b), dim=-1)
    max_dist = ltrb.max(dim=-1).values
    inside = ltrb.min(dim=-1).values > 0
    eligible = inside & (max_dist >= size_range[0]) & (max_dist < size_range[1])
    area = ((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])).unsqueeze(0).expand(n, -1).clone()
    area[~eligible] = float("inf")
    best_area, best_gt = area.min(dim=1)
    positive = torch.isfinite(best_area)
    if positive.any():
        selected = ltrb[torch.arange(n, device=points.device), best_gt]
        distances[positive] = selected[positive]
        labels[positive] = 1.0
        pos_d = distances[positive]
        lr = pos_d[:, [0, 2]]
        tb = pos_d[:, [1, 3]]
        center_target[positive] = ((lr.min(1).values / lr.max(1).values.clamp(min=1e-6)) *
                                   (tb.min(1).values / tb.max(1).values.clamp(min=1e-6))).sqrt()
    return labels, distances, center_target


def compute_losses(outputs: list[dict[str, torch.Tensor]], targets: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    device = outputs[0]["cls"].device
    cls_loss = torch.zeros((), device=device)
    box_loss = torch.zeros((), device=device)
    center_loss = torch.zeros((), device=device)
    num_pos = 0
    strides = (8, 16, 32, 64, 128)
    ranges = ((0, 64), (64, 128), (128, 256), (256, 512), (512, 1e8))
    for level, output in enumerate(outputs):
        batch, _, h, w = output["cls"].shape
        points = make_points(h, w, strides[level], device)
        pred_cls = output["cls"].permute(0, 2, 3, 1).reshape(batch, -1)
        pred_box = output["ltrb"].permute(0, 2, 3, 1).reshape(batch, -1, 4) * strides[level]
        pred_ctr = output["center"].permute(0, 2, 3, 1).reshape(batch, -1)
        for i, target in enumerate(targets):
            boxes = target["boxes"].to(device)
            labels, gt_box, gt_ctr = assign_level(points, boxes, ranges[level])
            prob = pred_cls[i].sigmoid()
            ce = F.binary_cross_entropy_with_logits(pred_cls[i], labels, reduction="none")
            p_t = prob * labels + (1 - prob) * (1 - labels)
            alpha = 0.25 * labels + 0.75 * (1 - labels)
            cls_loss += (ce * alpha * (1 - p_t).pow(2)).sum()
            pos = labels.bool()
            count = int(pos.sum())
            num_pos += count
            if count:
                p = pred_box[i, pos]
                g = gt_box[pos]
                inter_w = (torch.minimum(p[:, 0], g[:, 0]) + torch.minimum(p[:, 2], g[:, 2])).clamp(min=0)
                inter_h = (torch.minimum(p[:, 1], g[:, 1]) + torch.minimum(p[:, 3], g[:, 3])).clamp(min=0)
                inter = inter_w * inter_h
                area_p = (p[:, 0] + p[:, 2]) * (p[:, 1] + p[:, 3])
                area_g = (g[:, 0] + g[:, 2]) * (g[:, 1] + g[:, 3])
                iou = inter / (area_p + area_g - inter).clamp(min=1e-6)
                weights = gt_ctr[pos]
                box_loss += ((1 - iou) * weights).sum()
                center_loss += F.binary_cross_entropy_with_logits(pred_ctr[i, pos], weights, reduction="sum")
    normalizer = max(num_pos, 1)
    return {"classification": cls_loss / normalizer, "box": box_loss / normalizer,
            "centerness": center_loss / normalizer}


def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    if boxes1.numel() == 0 or boxes2.numel() == 0:
        return torch.zeros((boxes1.shape[0], boxes2.shape[0]), device=boxes1.device)
    lt = torch.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0)
    return inter / (area1[:, None] + area2[None, :] - inter).clamp(min=1e-6)


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader, device: torch.device, image_size: int,
             score_threshold: float = 0.05) -> dict[str, float]:
    model.eval()
    records: list[tuple[float, bool]] = []
    total_gt = 0
    count_abs_error = 0.0
    for images, targets in tqdm(loader, desc="Validation", unit="batch", dynamic_ncols=True):
        images = images.to(device)
        pred_batch = decode(model(images), image_size, score_threshold=score_threshold)
        for pred, target in zip(pred_batch, targets):
            gt = target["boxes"].to(device)
            boxes, scores = pred["boxes"], pred["scores"]
            total_gt += len(gt)
            count_abs_error += abs(len(boxes) - len(gt))
            order = scores.argsort(descending=True)
            matched = torch.zeros((len(gt),), dtype=torch.bool, device=device)
            if len(boxes) and len(gt):
                overlaps = box_iou(boxes[order], gt)
            else:
                overlaps = torch.zeros((len(order), len(gt)), device=device)
            for rank, box_idx in enumerate(order.tolist()):
                score = float(scores[box_idx].item())
                if len(gt):
                    iou, gt_idx = overlaps[rank].max(0)
                    tp = bool(iou >= 0.5 and not matched[gt_idx])
                    if tp:
                        matched[gt_idx] = True
                else:
                    tp = False
                records.append((score, tp))
    records.sort(key=lambda x: x[0], reverse=True)
    if total_gt == 0:
        return {"map50": 0.0, "precision50": 0.0, "recall50": 0.0, "count_mae": 0.0}
    tp = torch.tensor([int(ok) for _, ok in records], dtype=torch.float32)
    fp = 1 - tp
    cum_tp, cum_fp = tp.cumsum(0), fp.cumsum(0)
    recall = cum_tp / total_gt
    precision = cum_tp / (cum_tp + cum_fp).clamp(min=1)
    if len(recall):
        recall_points = torch.linspace(0, 1, 101)
        ap = torch.stack([precision[recall >= point].max() if (recall >= point).any() else torch.tensor(0.)
                          for point in recall_points]).mean().item()
        final_precision = precision[-1].item()
        final_recall = recall[-1].item()
    else:
        ap = final_precision = final_recall = 0.0
    image_count = len(loader.dataset)
    return {"map50": ap, "precision50": final_precision, "recall50": final_recall,
            "count_mae": count_abs_error / max(image_count, 1)}


def train_epoch(model, loader, optimizer, device, scaler=None, amp: bool = False):
    model.train()
    sums = {"classification": 0.0, "box": 0.0, "centerness": 0.0}
    batches = 0
    progress = tqdm(loader, desc="Train", unit="batch", dynamic_ncols=True)
    for images, targets in progress:
        images = images.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp):
            losses = compute_losses(model(images), targets)
            loss = sum(losses.values())
        if scaler is not None and amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
        for key, value in losses.items():
            sums[key] += float(value.detach())
        batches += 1
        progress.set_postfix(
            loss=f"{sum(sums.values()) / batches:.4f}",
            cls=f"{sums['classification'] / batches:.4f}",
            box=f"{sums['box'] / batches:.4f}",
            ctr=f"{sums['centerness'] / batches:.4f}",
        )
    return {f"train_{key}_loss": value / max(batches, 1) for key, value in sums.items()}
