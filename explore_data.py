from pathlib import Path
import random

import matplotlib.pyplot as plt
from PIL import Image

# ---- change this to your color folder ----
DATA_DIR = Path(r"C:\Users\MITHUN\Downloads\archive\plantvillage dataset\color")

# 1) Count images per class (each subfolder = one class)
class_counts = {}
for class_dir in sorted(DATA_DIR.iterdir()):
    if class_dir.is_dir():
        class_counts[class_dir.name] = len(list(class_dir.glob("*.*")))

print(f"Total classes: {len(class_counts)}")
print(f"Total images:  {sum(class_counts.values())}")
print(f"Smallest class: {min(class_counts, key=class_counts.get)} -> {min(class_counts.values())}")
print(f"Largest class:  {max(class_counts, key=class_counts.get)} -> {max(class_counts.values())}")

# 2) Bar chart of class distribution
names = list(class_counts.keys())
counts = list(class_counts.values())

plt.figure(figsize=(12, 9))
plt.barh(names, counts, color="#2e7d32")
plt.xlabel("Number of images")
plt.title("PlantVillage: images per class")
plt.tight_layout()
plt.savefig("class_distribution.png", dpi=150)
plt.show()

# 3) Grid of random sample images
random.seed(42)
chosen = random.sample(names, 8)

fig, axes = plt.subplots(2, 4, figsize=(14, 7))
for ax, cls in zip(axes.flat, chosen):
    img_path = random.choice(list((DATA_DIR / cls).glob("*.*")))
    img = Image.open(img_path)
    ax.imshow(img)
    ax.set_title(cls.replace("___", "\n"), fontsize=9)
    ax.axis("off")
plt.tight_layout()
plt.savefig("sample_images.png", dpi=150)
plt.show()

print("Image size example:", img.size)