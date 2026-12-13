"""Minimal image conversion used by the project; no torchvision model/transforms API."""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image


_MEAN = torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32)[:, None, None]
_STD = torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32)[:, None, None]


def image_to_tensor(image: Image.Image, image_size: int) -> torch.Tensor:
    image = image.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.uint8).copy()
    tensor = torch.from_numpy(array).permute(2, 0, 1).to(dtype=torch.float32).div_(255.0)
    return (tensor - _MEAN) / _STD
