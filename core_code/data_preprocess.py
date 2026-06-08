#!/usr/bin/env python3
"""Build a dataset manifest for face anti-spoofing experiments."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from face_antispoofing.data import build_manifest, write_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Dataset root containing train/val/test folders.")
    parser.add_argument("--output", type=Path, help="Optional processed dataset root.")
    parser.add_argument("--manifest", required=True, type=Path, help="Output CSV manifest path.")
    parser.add_argument("--copy-files", action="store_true", help="Copy images into the processed dataset root.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    samples = build_manifest(args.input, output_dir=args.output, copy_files=args.copy_files)
    write_manifest(samples, args.manifest)
    print(f"Saved {len(samples)} samples to {args.manifest}")


if __name__ == "__main__":
    main()
