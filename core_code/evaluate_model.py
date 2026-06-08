#!/usr/bin/env python3
"""Evaluate face anti-spoofing predictions and export metrics."""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from face_antispoofing.metrics import evaluate_binary_scores


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, help="CSV with label and score columns.")
    parser.add_argument("--manifest", type=Path, help="Manifest CSV for model-based evaluation.")
    parser.add_argument("--checkpoint", type=Path, help="Trained checkpoint for model-based evaluation.")
    parser.add_argument("--split", default="test", help="Manifest split to evaluate.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output", required=True, type=Path, help="Output directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    labels: list[int] = []
    scores: list[float] = []
    if args.predictions:
        with args.predictions.open(encoding="utf-8") as file:
            for row in csv.DictReader(file):
                labels.append(int(row["label"]))
                scores.append(float(row["score"]))
    elif args.manifest and args.checkpoint:
        from face_antispoofing.evaluation import score_manifest, write_predictions

        labels, scores = score_manifest(
            checkpoint_path=args.checkpoint,
            manifest_path=args.manifest,
            split=args.split,
            batch_size=args.batch_size,
            image_size=args.image_size,
            device=args.device,
        )
        write_predictions(labels, scores, args.output / "predictions.csv")
    else:
        raise SystemExit("Provide either --predictions or both --manifest and --checkpoint.")

    metrics = evaluate_binary_scores(labels, scores, threshold=args.threshold)
    args.output.mkdir(parents=True, exist_ok=True)
    metrics_dict = dataclasses.asdict(metrics)
    (args.output / "metrics.json").write_text(json.dumps(metrics_dict, indent=2), encoding="utf-8")
    with (args.output / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(metrics_dict.keys()))
        writer.writeheader()
        writer.writerow(metrics_dict)
    print(json.dumps(metrics_dict, indent=2))


if __name__ == "__main__":
    main()
