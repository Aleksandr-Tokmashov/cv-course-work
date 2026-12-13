"""Декодирование FCOS, облегчённый NMS без разделения по классам и инференс."""
from __future__ import annotations

import torch
from PIL import Image

from .transforms import image_to_tensor


def nms(boxes: torch.Tensor, scores: torch.Tensor, threshold: float = 0.6) -> torch.Tensor:
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)
    order = scores.argsort(descending=True)
    keep = []
    while order.numel() > 0:
        idx = order[0]
        keep.append(idx)
        if order.numel() == 1:
            break
        rest = order[1:]
        lt = torch.maximum(boxes[idx, :2], boxes[rest, :2])
        rb = torch.minimum(boxes[idx, 2:], boxes[rest, 2:])
        wh = (rb - lt).clamp(min=0)
        inter = wh[:, 0] * wh[:, 1]
        area_a = (boxes[idx, 2] - boxes[idx, 0]).clamp(min=0) * (boxes[idx, 3] - boxes[idx, 1]).clamp(min=0)
        area_b = (boxes[rest, 2] - boxes[rest, 0]).clamp(min=0) * (boxes[rest, 3] - boxes[rest, 1]).clamp(min=0)
        iou = inter / (area_a + area_b - inter).clamp(min=1e-6)
        order = rest[iou <= threshold]
    return torch.stack(keep)


@torch.no_grad()
def decode(outputs: list[dict[str, torch.Tensor]], image_size: int, score_threshold: float = 0.05,
           nms_threshold: float = 0.6, max_detections: int = 300) -> list[dict[str, torch.Tensor]]:
    batch = outputs[0]["cls"].shape[0]
    device = outputs[0]["cls"].device
    all_boxes, all_scores = [[] for _ in range(batch)], [[] for _ in range(batch)]
    for level, output in enumerate(outputs):
        stride = (8, 16, 32, 64, 128)[level]
        cls = output["cls"].sigmoid().permute(0, 2, 3, 1).reshape(batch, -1)
        ctr = output["center"].sigmoid().permute(0, 2, 3, 1).reshape(batch, -1)
        score = cls * ctr
        reg = output["ltrb"].permute(0, 2, 3, 1).reshape(batch, -1, 4) * stride
        h, w = output["cls"].shape[-2:]
        ys, xs = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
        points = torch.stack(((xs.reshape(-1) + 0.5) * stride, (ys.reshape(-1) + 0.5) * stride), dim=-1)
        for b in range(batch):
            scores = score[b]
            mask = scores >= score_threshold
            if mask.any():
                candidate_scores = scores[mask]
                candidate_reg = reg[b, mask]
                candidate_points = points[mask]
                top = candidate_scores.topk(min(1000, candidate_scores.numel())).indices
                candidate_scores, candidate_reg, candidate_points = candidate_scores[top], candidate_reg[top], candidate_points[top]
                boxes = torch.stack((candidate_points[:, 0] - candidate_reg[:, 0],
                                     candidate_points[:, 1] - candidate_reg[:, 1],
                                     candidate_points[:, 0] + candidate_reg[:, 2],
                                     candidate_points[:, 1] + candidate_reg[:, 3]), dim=1)
                all_boxes[b].append(boxes.clamp(0, image_size))
                all_scores[b].append(candidate_scores)
    result = []
    for boxes_parts, score_parts in zip(all_boxes, all_scores):
        if not boxes_parts:
            result.append({"boxes": torch.zeros((0, 4), device=device), "scores": torch.zeros((0,), device=device)})
            continue
        boxes, scores = torch.cat(boxes_parts), torch.cat(score_parts)
        if scores.numel() > 1000:
            top = scores.topk(1000).indices
            boxes, scores = boxes[top], scores[top]
        keep = nms(boxes, scores, nms_threshold)[:max_detections]
        result.append({"boxes": boxes[keep], "scores": scores[keep]})
    return result


def preprocess_image(image: Image.Image, image_size: int) -> tuple[torch.Tensor, tuple[int, int]]:
    image = image.convert("RGB")
    width, height = image.size
    tensor = image_to_tensor(image, image_size)
    return tensor, (width, height)
