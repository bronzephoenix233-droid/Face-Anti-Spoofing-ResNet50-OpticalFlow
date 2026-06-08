#!/usr/bin/env python3
"""Train a ResNet50 RGB + optical-flow fusion anti-spoofing model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from face_antispoofing.trainer import train_from_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--no-pretrained", action="store_true", help="Disable ImageNet pretrained weights.")
    parser.add_argument("--no-class-weights", action="store_true", help="Disable weighted cross entropy.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_from_manifest(
        manifest_path=args.manifest,
        output_path=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        image_size=args.image_size,
        pretrained=not args.no_pretrained,
        use_class_weights=not args.no_class_weights,
    )


if __name__ == "__main__":
    main()
