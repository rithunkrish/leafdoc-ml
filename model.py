import torch
import torch.nn as nn
from torchvision import models

NUM_CLASSES = 38


def build_model(num_classes: int = NUM_CLASSES, dropout: float = 0.3) -> nn.Module:
    # Load MobileNetV2 with ImageNet pretrained weights
    weights = models.MobileNet_V2_Weights.IMAGENET1K_V1
    model = models.mobilenet_v2(weights=weights)

    # Replace the 1000-class head with our own
    in_features = model.classifier[1].in_features  # 1280
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


def freeze_backbone(model: nn.Module) -> None:
    """Phase 1: train only the classifier head."""
    for param in model.features.parameters():
        param.requires_grad = False


def unfreeze_last_blocks(model: nn.Module, num_blocks: int = 4) -> None:
    """Phase 2: also train the last few backbone blocks (fine-tuning)."""
    for block in model.features[-num_blocks:]:
        for param in block.parameters():
            param.requires_grad = True


def count_params(model: nn.Module):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    model = build_model().to(device)

    total, trainable = count_params(model)
    print(f"Before freezing -> total: {total:,} | trainable: {trainable:,}")

    freeze_backbone(model)
    total, trainable = count_params(model)
    print(f"Frozen backbone -> total: {total:,} | trainable: {trainable:,}")

    unfreeze_last_blocks(model, num_blocks=4)
    total, trainable = count_params(model)
    print(f"Last 4 blocks unfrozen -> total: {total:,} | trainable: {trainable:,}")

    # Sanity check: push a fake batch through the model
    dummy = torch.randn(32, 3, 224, 224, device=device)
    model.eval()
    with torch.no_grad():
        out = model(dummy)
    print("Output shape:", out.shape)  # expect [32, 38]