from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageOps
from io import BytesIO


def decode_image(data: bytes, max_pixels=24_000_000) -> np.ndarray:
    with Image.open(BytesIO(data)) as image:
        if image.width * image.height > max_pixels:
            raise ValueError("Ảnh vượt giới hạn số điểm ảnh cho phép.")
        image = ImageOps.exif_transpose(image).convert("RGB")
        return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def check_quality(image: np.ndarray, config: dict) -> dict:
    if image is None or image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
        raise ValueError("Ảnh phải có 3 kênh màu BGR và không được rỗng.")
    h, w = image.shape[:2]
    # Normalize blur measurement to reduce dependence on input resolution.
    ratio = min(1.0, 640 / max(h, w))
    small = cv2.resize(image, (max(1, round(w * ratio)), max(1, round(h * ratio))))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blur, brightness = float(cv2.Laplacian(gray, cv2.CV_64F).var()), float(gray.mean())
    reasons = []
    if min(h, w) < config["min_side"]:
        reasons.append("Ảnh quá nhỏ")
    if h * w > config["max_pixels"]:
        reasons.append("Ảnh quá lớn")
    if blur < config["blur_min"]:
        reasons.append("Ảnh mờ")
    if not config["brightness_min"] <= brightness <= config["brightness_max"]:
        reasons.append("Ánh sáng không phù hợp")
    return {"ok": not reasons, "reasons": reasons, "blur": blur,
            "brightness": brightness, "width": w, "height": h}


def square_pad(image: np.ndarray, size: int = 224) -> np.ndarray:
    h, w = image.shape[:2]
    scale = size / max(h, w)
    resized = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))))
    output = np.full((size, size, 3), 114, np.uint8)
    y, x = (size - resized.shape[0]) // 2, (size - resized.shape[1]) // 2
    output[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    return output


def annotate(image: np.ndarray, result: dict) -> np.ndarray:
    out = image.copy()
    color = {"PASS": (74, 160, 20), "FAIL": (30, 40, 220), "REVIEW": (0, 160, 230)}[result["inspection_status"]]
    for defect in result["defects"]:
        x1, y1, x2, y2 = map(int, defect["bbox"])
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        text = f'{defect["name"]} {defect["confidence"]:.2f}'
        cv2.putText(out, text, (x1, max(18, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1, cv2.LINE_AA)
    cv2.rectangle(out, (0, 0), (out.shape[1], 38), (245, 245, 245), -1)
    title = f'{result["inspection_status"]} | {result["brand"]} {result["brand_confidence"]:.2f}'
    cv2.putText(out, title, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, .6, color, 2, cv2.LINE_AA)
    return out
