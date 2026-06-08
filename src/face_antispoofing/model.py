"""Model definitions and checkpoint helpers."""

from __future__ import annotations

from pathlib import Path


def build_resnet50_encoder(pretrained: bool = True):
    try:
        from torch import nn
        from torchvision import models
    except ImportError as exc:
        raise RuntimeError("Model construction requires torch and torchvision.") from exc

    if pretrained:
        weights = models.ResNet50_Weights.DEFAULT
        encoder = models.resnet50(weights=weights)
    else:
        encoder = models.resnet50(weights=None)
    features = encoder.fc.in_features
    encoder.fc = nn.Identity()
    return encoder, features


def create_fusion_resnet50(pretrained: bool = True, dropout: float = 0.4):
    try:
        from torch import cat, nn
    except ImportError as exc:
        raise RuntimeError("Model construction requires torch.") from exc

    class FusionResNet50(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.rgb_encoder, rgb_features = build_resnet50_encoder(pretrained=pretrained)
            self.flow_encoder, flow_features = build_resnet50_encoder(pretrained=pretrained)
            self.classifier = nn.Sequential(
                nn.Linear(rgb_features + flow_features, 512),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(512, 2),
            )

        def forward(self, rgb, flow):
            features = cat([self.rgb_encoder(rgb), self.flow_encoder(flow)], dim=1)
            return self.classifier(features)

    return FusionResNet50()


def load_model(checkpoint_path: Path, device: str = "cpu", pretrained: bool = False):
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Loading a checkpoint requires torch.") from exc

    model = create_fusion_resnet50(pretrained=pretrained).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint.get("model_state_dict") or checkpoint.get("model") or checkpoint
    model.load_state_dict(state_dict)
    model.eval()
    return model
