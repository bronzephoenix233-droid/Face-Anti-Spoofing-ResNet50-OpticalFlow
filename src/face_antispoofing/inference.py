"""Inference helpers for trained anti-spoofing checkpoints."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from .model import load_model
from .optical_flow import optical_flow_image


def default_transform(image_size: int = 224):
    try:
        from torchvision import transforms
    except ImportError as exc:
        raise RuntimeError("Inference requires torchvision.") from exc

    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )


def predict_image(
    checkpoint_path: Path,
    image_path: Path,
    previous_image_path: Path | None = None,
    threshold: float = 0.5,
    image_size: int = 224,
    device: str = "cpu",
) -> dict[str, float | str]:
    import torch

    transform = default_transform(image_size)
    current = Image.open(image_path).convert("RGB")
    rgb = transform(current).unsqueeze(0).to(device)
    if previous_image_path:
        previous = Image.open(previous_image_path).convert("RGB")
        flow_image = optical_flow_image(previous, current)
        flow = transform(flow_image).unsqueeze(0).to(device)
    else:
        flow = torch.zeros_like(rgb)

    model = load_model(checkpoint_path, device=device, pretrained=False)
    with torch.no_grad():
        probabilities = torch.softmax(model(rgb, flow), dim=1)[0]
    live_score = float(probabilities[1].cpu().item())
    return {
        "image": str(image_path),
        "score": live_score,
        "prediction": "live" if live_score >= threshold else "spoof",
    }
