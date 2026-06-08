#!/usr/bin/env python3
"""Align or center-crop a face image."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from face_antispoofing.preprocessing import align_by_eyes, center_crop


def parse_eye(value: str) -> tuple[float, float]:
    x, y = value.split(",", 1)
    return float(x), float(y)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--left-eye", type=parse_eye, help="Left eye coordinate, for example 86,104.")
    parser.add_argument("--right-eye", type=parse_eye, help="Right eye coordinate, for example 138,103.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image = Image.open(args.input).convert("RGB")
    aligned = align_by_eyes(image, args.left_eye, args.right_eye, args.size) if args.left_eye and args.right_eye else center_crop(image, args.size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    aligned.save(args.output)
    print(f"Saved aligned image to {args.output}")


if __name__ == "__main__":
    main()
