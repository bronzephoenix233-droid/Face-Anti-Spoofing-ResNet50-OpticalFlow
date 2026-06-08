"""Image preprocessing and lightweight face alignment helpers."""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image


def center_crop(image: Image.Image, size: int = 224) -> Image.Image:
    width, height = image.size
    side = min(width, height)
    left = (width - side) // 2
    top = (height - side) // 2
    return image.crop((left, top, left + side, top + side)).resize((size, size), Image.BICUBIC)


def align_by_eyes(
    image: Image.Image,
    left_eye: tuple[float, float],
    right_eye: tuple[float, float],
    size: int = 224,
) -> Image.Image:
    dx = right_eye[0] - left_eye[0]
    dy = right_eye[1] - left_eye[1]
    angle = math.degrees(math.atan2(dy, dx))
    eye_center = ((left_eye[0] + right_eye[0]) / 2.0, (left_eye[1] + right_eye[1]) / 2.0)
    rotated = image.rotate(angle, center=eye_center, resample=Image.BICUBIC)
    crop_size = int(max(abs(dx) * 2.8, size))
    left = int(eye_center[0] - crop_size / 2)
    top = int(eye_center[1] - crop_size * 0.38)
    crop = rotated.crop((left, top, left + crop_size, top + crop_size))
    return crop.resize((size, size), Image.BICUBIC)


def preprocess_file(input_path: Path, output_path: Path, size: int = 224) -> None:
    image = Image.open(input_path).convert("RGB")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    center_crop(image, size=size).save(output_path)
