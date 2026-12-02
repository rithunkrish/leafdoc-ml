import json
import time

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from tqdm import tqdm

from data_pipeline import get_dataloaders
from model import build_model, freeze_backbone, unfreeze_last_blocks, count_params

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PHASE1_EPOCHS, PHASE1_LR = 3, 1e-3
PHASE2_EPOCHS, PHASE2_LR = 7, 1e-4


def run_epoch(model, loader, criterion, optimizer=None, scaler=None, backbone_frozen=False):
    """One pass over the loader. Trains if an optimizer is given, otherwise evaluates."""
    training = optimizer is not None
    model.train() if training else model.eval()
    if training and backbone_frozen:
        model.features.eval()  # keep frozen backbone's batch-norm stats fixed

    total_loss, correct, seen = 0.0, 0, 0

    with torch.set_grad_enabled(training):
        for images, labels in tqdm(loader, leave=False):
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            with torch.autocast(device_type="cuda", enabled=DEVICE.type == "cuda"):
                outputs = model(images)
                loss = criterion(outputs, labels)

            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            total_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            seen += images.size(0)

    return total_loss / seen, correct / seen


def train_phase(name, model, train_loader, val_loader, criterion,
                epochs, lr, history, state, backbone_frozen):
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")

    total, trainable = count_params(model)
    print(f"\n=== {name} | trainable params: {trainable:,} / {total:,} ===")

    for epoch in range(1, epochs + 1):
        start = time.time()
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion,
                                    optimizer, scaler, backbone_frozen)
        va_loss, va_acc = run_epoch(model, val_loader, criterion)
        scheduler.step()

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)

        saved = ""
        if va_acc > state["best_acc"]:
            state["best_acc"] = va_acc
            torch.save(model.state_dict(), "best_model.pth")
            saved = "  <- saved best"

        print(f"[{name}] epoch {epoch}/{epochs} | "
              f"train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
              f"val loss {va_loss:.4f} acc {va_acc:.4f} | "
              f"{time.time() - start:.0f}s{saved}")


def plot_history(history):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(epochs, history["train_loss"], label="train")
    ax1.plot(epochs, history["val_loss"], label="val")
    ax1.set_title("Loss")
    ax1.set_xlabel("Epoch")
    ax1.legend()

    ax2.plot(epochs, history["train_acc"], label="train")
    ax2.plot(epochs, history["val_acc"], label="val")
    ax2.set_title("Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.legend()

    plt.tight_layout()
    plt.savefig("training_curves.png", dpi=150)
    plt.show()


def main():
    print("Device:", DEVICE)
    train_loader, val_loader, test_loader, classes, class_weights = get_dataloaders()

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(DEVICE))
    model = build_model(num_classes=len(classes)).to(DEVICE)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    state = {"best_acc": 0.0}

    # Phase 1: train only the new head
    freeze_backbone(model)
    train_phase("Phase 1: head only", model, train_loader, val_loader, criterion,
                PHASE1_EPOCHS, PHASE1_LR, history, state, backbone_frozen=True)

    # Phase 2: fine-tune the last 4 backbone blocks
    unfreeze_last_blocks(model, num_blocks=4)
    train_phase("Phase 2: fine-tune", model, train_loader, val_loader, criterion,
                PHASE2_EPOCHS, PHASE2_LR, history, state, backbone_frozen=False)

    with open("history.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nBest val accuracy: {state['best_acc']:.4f}")
    plot_history(history)


if __name__ == "__main__":  # required on Windows because of DataLoader workers
    main()