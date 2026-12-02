import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from tqdm import tqdm

from data_pipeline import get_dataloaders
from model import build_model

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def short(name: str) -> str:
    return name.replace("___", " - ").replace("_", " ")


@torch.no_grad()
def predict(model, loader):
    all_true, all_pred, all_conf = [], [], []
    for images, labels in tqdm(loader):
        images = images.to(DEVICE, non_blocking=True)
        probs = torch.softmax(model(images), dim=1)
        conf, pred = probs.max(dim=1)
        all_true.append(labels.numpy())
        all_pred.append(pred.cpu().numpy())
        all_conf.append(conf.cpu().numpy())
    return np.concatenate(all_true), np.concatenate(all_pred), np.concatenate(all_conf)


def main():
    _, _, test_loader, classes, _ = get_dataloaders()
    names = [short(c) for c in classes]

    model = build_model(num_classes=len(classes)).to(DEVICE)
    model.load_state_dict(torch.load("best_model.pth", map_location=DEVICE))
    model.eval()

    y_true, y_pred, conf = predict(model, test_loader)

    # 1) Headline numbers
    acc = (y_true == y_pred).mean()
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    print(f"\nTest accuracy: {acc:.4f}")
    print(f"Macro F1:      {macro_f1:.4f}")

    # 2) Per-class report
    print("\n" + classification_report(y_true, y_pred, target_names=names, digits=3))
    report = classification_report(y_true, y_pred, target_names=names,
                                   output_dict=True, digits=3)
    df = pd.DataFrame(report).T.iloc[:len(classes)]
    df.to_csv("per_class_report.csv")

    print("5 weakest classes by F1:")
    print(df.sort_values("f1-score").head(5)[["precision", "recall", "f1-score", "support"]])

    # 3) Confusion matrix (row-normalized)
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm / cm.sum(axis=1, keepdims=True)

    plt.figure(figsize=(16, 14))
    sns.heatmap(cm_norm, cmap="Greens", xticklabels=names, yticklabels=names,
                square=True, cbar_kws={"label": "Fraction of true class"})
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion matrix (test set, row-normalized)")
    plt.xticks(rotation=90, fontsize=7)
    plt.yticks(fontsize=7)
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    plt.show()

    # 4) Most common mistakes
    errors = cm.copy()
    np.fill_diagonal(errors, 0)
    top = np.dstack(np.unravel_index(np.argsort(errors.ravel())[::-1], errors.shape))[0][:10]
    print("\nTop 10 confusions (true -> predicted : count):")
    for t, p in top:
        if errors[t, p] > 0:
            print(f"  {names[t]}  ->  {names[p]} : {errors[t, p]}")

    # 5) Confidence: right vs wrong
    right = y_true == y_pred
    print(f"\nMean confidence when correct: {conf[right].mean():.3f}")
    print(f"Mean confidence when wrong:   {conf[~right].mean():.3f}")
    print(f"Wrong predictions: {(~right).sum()} of {len(y_true)}")
    for thr in (0.7, 0.8, 0.9):
        keep = conf >= thr
        print(f"Threshold {thr}: keeps {keep.mean():.1%} of images, "
              f"accuracy on kept = {(y_true[keep] == y_pred[keep]).mean():.4f}")


if __name__ == "__main__":
    main()