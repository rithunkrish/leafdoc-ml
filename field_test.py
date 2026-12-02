import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

from data_pipeline import DATA_DIR, eval_tfms
from model import build_model

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---- change this to the extracted PlantDoc folder (contains train/ and test/) ----
FIELD_ROOT = Path(r"C:\datasets\PlantDoc_clean")

# PlantDoc folder name -> PlantVillage class name
MAPPING = {

}


def norm(s: str) -> str:
    return re.sub(r"[\s_]+", " ", s.strip().lower())


MAP_NORM = {norm(k): v for k, v in MAPPING.items()}
classes = sorted(p.name for p in DATA_DIR.iterdir() if p.is_dir())  # same order as ImageFolder

# ---- collect images and their mapped labels ----
samples, skipped = [], Counter()
for split in ("train", "test"):
    split_dir = FIELD_ROOT / split
    if not split_dir.exists():
        continue
    for cls_dir in sorted(split_dir.iterdir()):
        if not cls_dir.is_dir():
            continue
        files = [f for f in cls_dir.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png")]
        target = MAP_NORM.get(norm(cls_dir.name))
        if target is None:
            skipped[cls_dir.name] += len(files)
        else:
            samples.extend((f, classes.index(target)) for f in files)

print(f"Images used: {len(samples)}")
print("Skipped folders (no mapping):", dict(skipped) or "none")


@torch.no_grad()
def predict(model, samples, batch_size=64):
    top1, top3, confs = [], [], []
    for i in tqdm(range(0, len(samples), batch_size)):
        batch = samples[i:i + batch_size]
        x = torch.stack([eval_tfms(Image.open(p).convert("RGB")) for p, _ in batch]).to(DEVICE)
        probs = torch.softmax(model(x), dim=1)
        conf, _ = probs.max(dim=1)
        top = probs.topk(3, dim=1).indices.cpu().numpy()
        top1.extend(top[:, 0])
        top3.extend(top.tolist())
        confs.extend(conf.cpu().numpy())
    return np.array(top1), top3, np.array(confs)


def main():
    model = build_model(num_classes=len(classes)).to(DEVICE)
    model.load_state_dict(torch.load("best_model.pth", map_location=DEVICE))
    model.eval()

    y_true = np.array([label for _, label in samples])
    y_pred, top3, conf = predict(model, samples)
    right = y_true == y_pred

    print(f"\nField top-1 accuracy: {right.mean():.4f}   (lab test was 0.9838)")
    print(f"Field top-3 accuracy: {np.mean([t in p for t, p in zip(y_true, top3)]):.4f}")
    print(f"Mean confidence when correct: {conf[right].mean():.3f}")
    print(f"Mean confidence when wrong:   {conf[~right].mean():.3f}")

    print("\nConfidence threshold trade-off:")
    for thr in (0.5, 0.7, 0.8, 0.9):
        keep = conf >= thr
        acc = right[keep].mean() if keep.any() else float("nan")
        print(f"  >= {thr}: keeps {keep.mean():.1%} of photos, accuracy on kept = {acc:.4f}")

    # Per-class accuracy
    rows = []
    for c in np.unique(y_true):
        m = y_true == c
        rows.append((classes[c], int(m.sum()), right[m].mean()))
    df = pd.DataFrame(rows, columns=["class", "n_images", "accuracy"]).sort_values("accuracy")
    df.to_csv("field_per_class.csv", index=False)
    print("\nPer-class field accuracy (worst first):")
    print(df.to_string(index=False))

    # Most common mistakes
    errs = Counter((classes[t], classes[p]) for t, p in zip(y_true[~right], y_pred[~right]))
    print("\nTop 10 field confusions (true -> predicted : count):")
    for (t, p), n in errs.most_common(10):
        print(f"  {t}  ->  {p} : {n}")


if __name__ == "__main__":
    main()