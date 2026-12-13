"""HTTP-сервис для инференса с обученным checkpoint модели FCOS."""
from __future__ import annotations

import io
import os

import torch
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import StreamingResponse
from PIL import Image, ImageDraw, UnidentifiedImageError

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
        raise RuntimeError(f"Файл весов модели не найден: {checkpoint_path}. Сначала обучите модель.")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = FCOS(**checkpoint.get("model_config", {})).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    image_size = int(checkpoint.get("image_size", image_size))
    checkpoint_run_id = checkpoint.get("run_id")


async def _read_image(file: UploadFile) -> Image.Image:
    if file.content_type not in ("image/png", "image/jpeg", "image/jpg", "image/webp"):
        raise HTTPException(status_code=415, detail="Загрузите изображение в формате PNG, JPEG или WEBP")
    raw = await file.read(20 * 1024 * 1024 + 1)
    if len(raw) > 20 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Размер изображения превышает 20 МиБ")
    try:
        return Image.open(io.BytesIO(raw)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="Файл не является корректным изображением")


def _predict_image(image: Image.Image, score_threshold: float, max_detections: int):
    if model is None:
        raise HTTPException(status_code=503, detail="Модель не загружена")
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
    return detections


@app.get("/health")
def health():
    if model is None:
        raise HTTPException(status_code=503, detail="Модель не загружена")
    return {"status": "ready", "device": str(device), "image_size": image_size,
            "experiment_run_id": checkpoint_run_id}


@app.post("/predict")
async def predict(file: UploadFile = File(...), score_threshold: float = Query(0.25, ge=0.0, le=1.0),
                  max_detections: int = Query(300, ge=1, le=1000)):
    if model is None:
        raise HTTPException(status_code=503, detail="Модель не загружена")
    image = await _read_image(file)
    width, height = image.size
    detections = _predict_image(image, score_threshold, max_detections)
    return {"image_width": width, "image_height": height, "detections": detections,
            "experiment_run_id": checkpoint_run_id}


@app.post("/predict/visualize")
async def predict_visualization(
    file: UploadFile = File(...),
    score_threshold: float = Query(0.25, ge=0.0, le=1.0),
    max_detections: int = Query(300, ge=1, le=1000),
):
    image = await _read_image(file)
    detections = _predict_image(image, score_threshold, max_detections)

    draw = ImageDraw.Draw(image)
    line_width = max(2, round(min(image.size) / 512 * 2))
    for detection in detections:
        x1, y1, x2, y2 = detection["bbox_xyxy"]
        color = (0, 220, 80)
        draw.rectangle((x1, y1, x2, y2), outline=color, width=line_width)
        label = f"wheat_head {detection['confidence']:.2f}"
        text_box = draw.textbbox((x1, y1), label)
        text_height = text_box[3] - text_box[1]
        label_top = max(0, y1 - text_height - 4)
        text_box = draw.textbbox((x1, label_top), label)
        draw.rectangle(text_box, fill=color)
        draw.text((x1, label_top), label, fill=(0, 0, 0))

    output = io.BytesIO()
    image.save(output, format="JPEG", quality=92)
    output.seek(0)
    return StreamingResponse(
        output,
        media_type="image/jpeg",
        headers={"Content-Disposition": 'inline; filename="wheat-detections.jpg"'},
    )
