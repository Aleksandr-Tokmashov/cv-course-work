"""HTTP inference service for a trained FCOS checkpoint."""
from __future__ import annotations

import io
import os

import torch
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from PIL import Image, UnidentifiedImageError

from .inference import decode, preprocess_image
from .model import FCOS

app = FastAPI(title="Wheat head FCOS inference", version="1.0.0")
model: FCOS | None = None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
image_size = int(os.getenv("IMAGE_SIZE", "512"))
checkpoint_run_id: str | None = None


@app.on_event("startup")
def load_model() -> None:
    global model, image_size, checkpoint_run_id
    checkpoint_path = os.getenv("CHECKPOINT", "artifacts/best/model.pt")
    if not os.path.isfile(checkpoint_path):
        raise RuntimeError(f"Model checkpoint not found: {checkpoint_path}. Train the model first.")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = FCOS(**checkpoint.get("model_config", {})).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    image_size = int(checkpoint.get("image_size", image_size))
    checkpoint_run_id = checkpoint.get("run_id")


@app.get("/health")
def health():
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    return {"status": "ready", "device": str(device), "image_size": image_size,
            "experiment_run_id": checkpoint_run_id}


@app.post("/predict")
async def predict(file: UploadFile = File(...), score_threshold: float = Query(0.25, ge=0.0, le=1.0),
                  max_detections: int = Query(300, ge=1, le=1000)):
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    if file.content_type not in ("image/png", "image/jpeg", "image/jpg", "image/webp"):
        raise HTTPException(status_code=415, detail="Upload a PNG, JPEG, or WEBP image")
    raw = await file.read(20 * 1024 * 1024 + 1)
    if len(raw) > 20 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image is larger than 20 MiB")
    try:
        image = Image.open(io.BytesIO(raw)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="File is not a valid image")
    width, height = image.size
    tensor, _ = preprocess_image(image, image_size)
    with torch.inference_mode():
        prediction = decode(model(tensor.unsqueeze(0).to(device)), image_size,
                            score_threshold=score_threshold, max_detections=max_detections)[0]
    sx, sy = width / image_size, height / image_size
    detections = []
    for box, score in zip(prediction["boxes"].cpu().tolist(), prediction["scores"].cpu().tolist()):
        x1, y1, x2, y2 = box
        detections.append({"class_id": 1, "class_name": "wheat_head", "confidence": round(score, 6),
                           "bbox_xyxy": [round(x1 * sx, 2), round(y1 * sy, 2),
                                         round(x2 * sx, 2), round(y2 * sy, 2)]})
    return {"image_width": width, "image_height": height, "detections": detections,
            "experiment_run_id": checkpoint_run_id}
