"""Dataset discovery, manifest handling, and PyTorch dataset utilities."""

from __future__ import annotations

import csv
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
LABEL_ALIASES = {"spoof": 0, "fake": 0, "attack": 0, "live": 1, "real": 1}
SPLITS = {"train", "val", "valid", "validation", "test"}


@dataclass(frozen=True)
class Sample:
    path: Path
    label: int
    split: str = "train"
    previous_path: Path | None = None


def normalize_split(split: str) -> str:
    split = split.lower()
    if split in {"valid", "validation"}:
        return "val"
    if split not in {"train", "val", "test"}:
        return "train"
    return split


def infer_label(path: Path) -> int:
    for part in path.parts:
        key = part.lower()
        if key in LABEL_ALIASES:
            return LABEL_ALIASES[key]
    raise ValueError(f"Cannot infer label from path: {path}. Expected a live/real or spoof/fake/attack folder.")


def infer_split(path: Path) -> str:
    for part in path.parts:
        key = part.lower()
        if key in SPLITS:
            return normalize_split(key)
    return "train"


def collect_images(input_dir: Path) -> list[Path]:
    if not input_dir.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {input_dir}")
    return sorted(path for path in input_dir.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES)


def build_manifest(input_dir: Path, output_dir: Path | None = None, copy_files: bool = False) -> list[Sample]:
    samples: list[Sample] = []
    for image_path in collect_images(input_dir):
        label = infer_label(image_path)
        split = infer_split(image_path)
        final_path = image_path
        if output_dir is not None and copy_files:
            target_dir = output_dir / split / ("live" if label == 1 else "spoof")
            target_dir.mkdir(parents=True, exist_ok=True)
            final_path = target_dir / image_path.name
            if final_path.resolve() != image_path.resolve():
                shutil.copy2(image_path, final_path)
        samples.append(Sample(path=final_path, label=label, split=split))
    return samples


def write_manifest(samples: Iterable[Sample], manifest_path: Path) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["path", "label", "split", "previous_path"])
        writer.writeheader()
        for sample in samples:
            writer.writerow(
                {
                    "path": str(sample.path),
                    "label": sample.label,
                    "split": sample.split,
                    "previous_path": str(sample.previous_path) if sample.previous_path else "",
                }
            )


def read_manifest(manifest_path: Path, split: str | None = None) -> list[Sample]:
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest file does not exist: {manifest_path}")
    requested_split = normalize_split(split) if split else None
    samples: list[Sample] = []
    with manifest_path.open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            row_split = normalize_split(row.get("split") or "train")
            if requested_split and row_split != requested_split:
                continue
            previous = row.get("previous_path") or ""
            samples.append(
                Sample(
                    path=Path(row["path"]),
                    label=int(row["label"]),
                    split=row_split,
                    previous_path=Path(previous) if previous else None,
                )
            )
    return samples


class AntiSpoofDataset:
    """PyTorch dataset returning RGB tensors, optical-flow tensors, and labels."""

    def __init__(
        self,
        samples: list[Sample],
        image_transform: Callable | None = None,
        flow_transform: Callable | None = None,
        image_size: int = 224,
    ) -> None:
        try:
            import torch
            from PIL import Image
            from torchvision import transforms
        except ImportError as exc:
            raise RuntimeError("AntiSpoofDataset requires torch, torchvision, and pillow.") from exc

        self.torch = torch
        self.image_cls = Image
        self.samples = samples
        self.image_size = image_size
        self.image_transform = image_transform or transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
        self.flow_transform = flow_transform or self.image_transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        rgb_image = self.image_cls.open(sample.path).convert("RGB")
        rgb = self.image_transform(rgb_image)
        if sample.previous_path and sample.previous_path.exists():
            from .optical_flow import optical_flow_image

            previous = self.image_cls.open(sample.previous_path).convert("RGB")
            flow_image = optical_flow_image(previous, rgb_image)
            flow = self.flow_transform(flow_image)
        else:
            flow = self.torch.zeros_like(rgb)
        label = self.torch.tensor(sample.label, dtype=self.torch.long)
        return rgb, flow, label


def class_counts(samples: Iterable[Sample]) -> dict[int, int]:
    counts = {0: 0, 1: 0}
    for sample in samples:
        counts[sample.label] = counts.get(sample.label, 0) + 1
    return counts
