import json
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from tqdm import tqdm

from data_pipeline_v2 import get_loaders_v2
from model import build_model, freeze_backbone, unfreeze_last_blocks, count_params

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EPOCHS = 8
LR = 3e-4
UNFREEZE_BLOCKS = 8
MIN_LAB_VAL_ACC = 0.95   # guard against forgetting the lab data


@torch.no_grad()
def predict(model, loader):
    model.eval()
    ys, preds, confs, top3s = [], [], [], []
    for x, y in loader:
        x = x.to(DEVICE, non_blocking=True)
        with torch.autocast(device_type="cuda", enabled=DEVICE.type == "cuda"):
            logits = model(x)
        probs = torch.softmax(logits.float(), dim=1)
        conf, pred = probs.max(dim=1)
        ys.append(y.numpy())
        preds.append(pred.cpu().numpy())
        confs.append(conf.cpu().numpy())
        top3s.append(probs.topk(3, dim=1).indices.cpu().numpy())
    return (np.concatenate(ys), np.concatenate(preds),
            np.concatenate(confs), np.concatenate(top3s))


def metrics(y, p):
    acc = (y == p).mean()
    f1 = f1_score(y, p, average="macro", labels=np.unique(y), zero_division=0)
    return acc, f1


def train_epoch(model, loader, criterion, optimizer, scaler):
    model.train()
    total, seen = 0.0, 0
    for x, y in tqdm(loader, leave=False):
        x = x.to(DEVICE, non_blocking=True)
        y = y.to(DEVICE, non_blocking=True)
        with torch.autocast(device_type="cuda", enabled=DEVICE.type == "cuda"):
            loss = criterion(model(x), y)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total += loss.item() * x.size(0)
        seen += x.size(0)
    return total / seen


def final_report(name, model, loaders, classes):
    print(f"\n########## {name} ##########")
    for split in ("field_test", "lab_test"):
        y, p, conf, top3 = predict(model, loaders[split])
        acc, f1 = metrics(y, p)
        t3 = np.mean([t in row for t, row in zip(y, top3)])
        right = y == p
        print(f"\n[{split}] top-1 {acc:.4f} | top-3 {t3:.4f} | macro-F1 {f1:.4f}")
        print(f"  confidence when correct {conf[right].mean():.3f} | when wrong {conf[~right].mean():.3f}")
        if split == "field_test":
            for thr in (0.5, 0.7, 0.8, 0.9):
                keep = conf >= thr
                a = right[keep].mean() if keep.any() else float("nan")
                print(f"  >= {thr}: keeps {keep.mean():.1%}, accuracy on kept {a:.4f}")


def main():
    print("Device:", DEVICE)
    loaders, classes, class_weights, _, _ = get_loaders_v2()
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(DEVICE), label_smoothing=0.1)

    # Warm start from the lab-trained model
    model = build_model(num_classes=len(classes)).to(DEVICE)
    model.load_state_dict(torch.load("best_model.pth", map_location=DEVICE))
    freeze_backbone(model)
    unfreeze_last_blocks(model, num_blocks=UNFREEZE_BLOCKS)
    total, trainable = count_params(model)
    print(f"Trainable params: {trainable:,} / {total:,}")

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")

    hist = {"train_loss": [], "lab_val_acc": [], "field_val_acc": [], "field_val_f1": []}
    best_f1 = -1.0

    for epoch in range(1, EPOCHS + 1):
        start = time.time()
        tr_loss = train_epoch(model, loaders["train"], criterion, optimizer, scaler)
        scheduler.step()

        yl, pl, _, _ = predict(model, loaders["lab_val"])
        yf, pf, _, _ = predict(model, loaders["field_val"])
        lab_acc, _ = metrics(yl, pl)
        field_acc, field_f1 = metrics(yf, pf)

        hist["train_loss"].append(tr_loss)
        hist["lab_val_acc"].append(float(lab_acc))
        hist["field_val_acc"].append(float(field_acc))
        hist["field_val_f1"].append(float(field_f1))

        saved = ""
        if field_f1 > best_f1 and lab_acc >= MIN_LAB_VAL_ACC:
            best_f1 = field_f1
            torch.save(model.state_dict(), "best_model_v2.pth")
            saved = "  <- saved best"

        print(f"epoch {epoch}/{EPOCHS} | loss {tr_loss:.4f} | lab val acc {lab_acc:.4f} | "
              f"field val acc {field_acc:.4f} F1 {field_f1:.4f} | {time.time() - start:.0f}s{saved}")

    with open("history_v2.json", "w") as f:
        json.dump(hist, f, indent=2)

    # Curves
    ep = range(1, EPOCHS + 1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
    a1.plot(ep, hist["train_loss"])
    a1.set_title("Train loss")
    a1.set_xlabel("Epoch")
    a2.plot(ep, hist["lab_val_acc"], label="lab val acc")
    a2.plot(ep, hist["field_val_acc"], label="field val acc")
    a2.plot(ep, hist["field_val_f1"], label="field val macro-F1")
    a2.set_title("Validation")
    a2.set_xlabel("Epoch")
    a2.legend()
    plt.tight_layout()
    plt.savefig("training_curves_v2.png", dpi=150)
    plt.show()

    # Fair before/after on the untouched test sets
    old = build_model(num_classes=len(classes)).to(DEVICE)
    old.load_state_dict(torch.load("best_model.pth", map_location=DEVICE))
    new = build_model(num_classes=len(classes)).to(DEVICE)
    new.load_state_dict(torch.load("best_model_v2.pth", map_location=DEVICE))

    final_report("OLD model (lab only)", old, loaders, classes)
    final_report("NEW model (lab + field)", new, loaders, classes)


if __name__ == "__main__":  # required on Windows because of DataLoader workers
    main()