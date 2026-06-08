"""Training and validation loops."""

from __future__ import annotations

from pathlib import Path

from .data import AntiSpoofDataset, class_counts, read_manifest
from .model import create_fusion_resnet50


def class_weight_tensor(samples, device: str):
    import torch

    counts = class_counts(samples)
    total = max(sum(counts.values()), 1)
    weights = [total / max(counts.get(label, 0), 1) for label in [0, 1]]
    return torch.tensor(weights, dtype=torch.float32, device=device)


def train_from_manifest(
    manifest_path: Path,
    output_path: Path,
    epochs: int = 30,
    batch_size: int = 16,
    learning_rate: float = 1e-4,
    image_size: int = 224,
    pretrained: bool = True,
    use_class_weights: bool = True,
) -> None:
    import torch
    from torch.utils.data import DataLoader

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_samples = read_manifest(manifest_path, split="train")
    val_samples = read_manifest(manifest_path, split="val")
    if not train_samples:
        raise ValueError("No training samples were found in the manifest.")

    model = create_fusion_resnet50(pretrained=pretrained).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    weights = class_weight_tensor(train_samples, device) if use_class_weights else None
    criterion = torch.nn.CrossEntropyLoss(weight=weights)

    train_loader = DataLoader(AntiSpoofDataset(train_samples, image_size=image_size), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(AntiSpoofDataset(val_samples, image_size=image_size), batch_size=batch_size) if val_samples else None

    best_acc = -1.0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for rgb, flow, labels in train_loader:
            rgb, flow, labels = rgb.to(device), flow.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(rgb, flow), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * labels.size(0)

        val_acc = validate(model, val_loader, device) if val_loader else 0.0
        train_loss = running_loss / max(len(train_samples), 1)
        print(f"epoch={epoch:03d} train_loss={train_loss:.4f} val_acc={val_acc:.4f}")
        if val_acc >= best_acc:
            best_acc = val_acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_acc": val_acc,
                    "image_size": image_size,
                    "classes": {"spoof": 0, "live": 1},
                },
                output_path,
            )


def validate(model, data_loader, device: str) -> float:
    import torch

    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for rgb, flow, labels in data_loader:
            logits = model(rgb.to(device), flow.to(device))
            predictions = logits.argmax(dim=1).cpu()
            correct += (predictions == labels).sum().item()
            total += labels.numel()
    return correct / max(total, 1)
