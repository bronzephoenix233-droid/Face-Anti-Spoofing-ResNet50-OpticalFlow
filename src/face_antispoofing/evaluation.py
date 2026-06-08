"""Model-based evaluation helpers."""

from __future__ import annotations

import csv
from pathlib import Path

from .data import AntiSpoofDataset, read_manifest
from .model import load_model


def score_manifest(
    checkpoint_path: Path,
    manifest_path: Path,
    split: str = "test",
    batch_size: int = 16,
    image_size: int = 224,
    device: str = "cpu",
) -> tuple[list[int], list[float]]:
    import torch
    from torch.utils.data import DataLoader

    samples = read_manifest(manifest_path, split=split)
    if not samples:
        raise ValueError(f"No samples found for split={split!r}.")

    dataset = AntiSpoofDataset(samples, image_size=image_size)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    model = load_model(checkpoint_path, device=device, pretrained=False)
    labels: list[int] = []
    scores: list[float] = []
    with torch.no_grad():
        for rgb, flow, batch_labels in loader:
            logits = model(rgb.to(device), flow.to(device))
            probabilities = torch.softmax(logits, dim=1)[:, 1].cpu().tolist()
            labels.extend(int(label) for label in batch_labels.tolist())
            scores.extend(float(score) for score in probabilities)
    return labels, scores


def write_predictions(labels: list[int], scores: list[float], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["label", "score"])
        writer.writeheader()
        for label, score in zip(labels, scores):
            writer.writerow({"label": label, "score": score})
