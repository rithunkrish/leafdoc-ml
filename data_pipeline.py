import json
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

DATA_DIR = Path(r"C:\Users\MITHUN\Downloads\archive\plantvillage dataset\color")
IMG_SIZE = 224
BATCH_SIZE = 32
SEED = 42

# ImageNet statistics (the pretrained model expects these)
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

train_tfms = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.6, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(25),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

eval_tfms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def get_dataloaders():
    # Two views of the same folder: one augmented, one clean
    train_view = datasets.ImageFolder(DATA_DIR, transform=train_tfms)
    eval_view = datasets.ImageFolder(DATA_DIR, transform=eval_tfms)

    targets = np.array(train_view.targets)
    indices = np.arange(len(targets))

    # 70% train, then split the remaining 30% evenly into val and test
    train_idx, temp_idx = train_test_split(
        indices, test_size=0.30, stratify=targets, random_state=SEED
    )
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.50, stratify=targets[temp_idx], random_state=SEED
    )

    train_ds = Subset(train_view, train_idx)
    val_ds = Subset(eval_view, val_idx)
    test_ds = Subset(eval_view, test_idx)

    # Class weights: rarer class -> bigger weight
    counts = np.bincount(targets[train_idx], minlength=len(train_view.classes))
    weights = len(train_idx) / (len(counts) * counts)
    class_weights = torch.tensor(weights, dtype=torch.float32)

    loader_args = dict(batch_size=BATCH_SIZE, num_workers=4, pin_memory=True)
    train_loader = DataLoader(train_ds, shuffle=True, **loader_args)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_args)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_args)

    return train_loader, val_loader, test_loader, train_view.classes, class_weights


if __name__ == "__main__":  # required on Windows when using num_workers > 0
    train_loader, val_loader, test_loader, classes, class_weights = get_dataloaders()

    print("Classes:", len(classes))
    print("Train / Val / Test images:",
          len(train_loader.dataset), len(val_loader.dataset), len(test_loader.dataset))

    images, labels = next(iter(train_loader))
    print("Batch images shape:", images.shape)  # [32, 3, 224, 224]
    print("Batch labels shape:", labels.shape)  # [32]
    print("Weight range:", class_weights.min().item(), "to", class_weights.max().item())

    # Save the class names, we'll need them later in the Flutter app
    with open("labels.json", "w") as f:
        json.dump(classes, f, indent=2)
    print("Saved labels.json")