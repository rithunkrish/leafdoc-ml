import random
from collections import defaultdict

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import datasets, transforms

from data_pipeline import DATA_DIR, IMG_SIZE, BATCH_SIZE, SEED, MEAN, STD, eval_tfms
from plantdoc_utils import collect

DOC_SHARE = 0.25     # fraction of each training epoch drawn from field photos
FIELD_VAL_FRAC = 0.15

train_tfms = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.35, 1.0), ratio=(0.75, 1.33)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(30),
    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.08),
    transforms.RandomApply([transforms.GaussianBlur(5, sigma=(0.1, 2.0))], p=0.3),
    transforms.RandomGrayscale(p=0.05),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
    transforms.RandomErasing(p=0.25, scale=(0.02, 0.2)),
])


class ListDataset(Dataset):
    """Dataset built from a list of (image_path, label) pairs."""

    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        return self.transform(Image.open(path).convert("RGB")), label


def split_field_train(samples, val_frac=FIELD_VAL_FRAC, seed=SEED):
    """Per-class split (some PlantDoc classes are tiny, so sklearn's stratify would fail)."""
    rng = random.Random(seed)
    by_class = defaultdict(list)
    for s in samples:
        by_class[s[1]].append(s)
    train, val = [], []
    for label in sorted(by_class):
        items = by_class[label]
        rng.shuffle(items)
        n_val = int(round(len(items) * val_frac)) if len(items) >= 4 else 0
        val += items[:n_val]
        train += items[n_val:]
    return train, val


def get_loaders_v2():
    # ---- lab data: identical split to Step 3 ----
    lab = datasets.ImageFolder(DATA_DIR)
    classes = lab.classes
    targets = np.array(lab.targets)
    idx = np.arange(len(targets))
    tr, tmp = train_test_split(idx, test_size=0.30, stratify=targets, random_state=SEED)
    va, te = train_test_split(tmp, test_size=0.50, stratify=targets[tmp], random_state=SEED)
    lab_train = [lab.samples[i] for i in tr]
    lab_val = [lab.samples[i] for i in va]
    lab_test = [lab.samples[i] for i in te]

    # ---- field data: PlantDoc ----
    doc_train_all, skipped = collect("train", classes)
    doc_test, _ = collect("test", classes)
    doc_train, doc_val = split_field_train(doc_train_all)
    if skipped:
        print("Skipped PlantDoc folders (no mapping):", skipped)

    # ---- mixed training set + sampler ----
    train_samples = lab_train + doc_train
    w_lab = (1 - DOC_SHARE) / len(lab_train)
    w_doc = DOC_SHARE / len(doc_train)
    weights = np.array([w_lab] * len(lab_train) + [w_doc] * len(doc_train))

    sampler = WeightedRandomSampler(
        torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(lab_train),   # keep epoch length the same as before
        replacement=True,
    )

    # Class weights from the *effective* (sampled) class frequencies
    labels = np.array([l for _, l in train_samples])
    freq = np.bincount(labels, weights=weights, minlength=len(classes))
    freq = freq / freq.sum()
    class_weights = torch.tensor(1.0 / (len(classes) * freq), dtype=torch.float32)

    args = dict(batch_size=BATCH_SIZE, num_workers=4, pin_memory=True)
    loaders = {
        "train": DataLoader(ListDataset(train_samples, train_tfms), sampler=sampler, **args),
        "lab_val": DataLoader(ListDataset(lab_val, eval_tfms), shuffle=False, **args),
        "lab_test": DataLoader(ListDataset(lab_test, eval_tfms), shuffle=False, **args),
        "field_val": DataLoader(ListDataset(doc_val, eval_tfms), shuffle=False, **args),
        "field_test": DataLoader(ListDataset(doc_test, eval_tfms), shuffle=False, **args),
    }
    return loaders, classes, class_weights, sampler, len(lab_train)


if __name__ == "__main__":  # required on Windows because of DataLoader workers
    loaders, classes, class_weights, sampler, n_lab = get_loaders_v2()

    for name, loader in loaders.items():
        print(f"{name:11s}: {len(loader.dataset):6d} images")

    draws = np.array(list(iter(sampler)))
    print(f"\nField share in one sampled epoch: {np.mean(draws >= n_lab):.1%} (target {DOC_SHARE:.0%})")
    print(f"Class weight range: {class_weights.min():.2f} to {class_weights.max():.2f}")

    images, labels = next(iter(loaders["train"]))
    print("Batch shape:", images.shape)