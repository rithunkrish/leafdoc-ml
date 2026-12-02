import time

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from ai_edge_litert.interpreter import Interpreter

from data_pipeline import DATA_DIR, eval_tfms
from model import build_model
from plantdoc_utils import collect

TFLITE = "leafdoc_v2.tflite"

classes = sorted(p.name for p in DATA_DIR.iterdir() if p.is_dir())
samples, _ = collect("test", classes)   # the same field_test set as before
print("Field test images:", len(samples))

# ---- TFLite model (what the phone will run) ----
interp = Interpreter(model_path=TFLITE)
interp.allocate_tensors()
inp_idx = interp.get_input_details()[0]["index"]
out_idx = interp.get_output_details()[0]["index"]


def run_tflite(x):
    interp.set_tensor(inp_idx, x)
    interp.invoke()
    return interp.get_tensor(out_idx)[0].copy()


def prep(path, resample):
    """What the app must do: resize, RGB, scale to 0-1, channels first."""
    img = Image.open(path).convert("RGB").resize((224, 224), resample)
    arr = np.asarray(img, dtype=np.float32) / 255.0   # (224, 224, 3)
    return arr.transpose(2, 0, 1)[None]                # (1, 3, 224, 224)


# ---- PyTorch reference (CPU) ----
model = build_model(num_classes=len(classes))
model.load_state_dict(torch.load("best_model_v2.pth", map_location="cpu"))
model.eval()


@torch.no_grad()
def run_torch(path):
    x = eval_tfms(Image.open(path).convert("RGB")).unsqueeze(0)
    return torch.softmax(model(x), dim=1)[0].numpy()


y_true, p_torch, p_bilinear, p_nearest, p_probs_t, p_probs_b = [], [], [], [], [], []
times = []

for path, label in tqdm(samples):
    y_true.append(label)

    probs_t = run_torch(path)
    p_torch.append(probs_t.argmax())

    start = time.perf_counter()
    probs_b = run_tflite(prep(path, Image.BILINEAR))
    times.append((time.perf_counter() - start) * 1000)
    p_bilinear.append(probs_b.argmax())

    probs_n = run_tflite(prep(path, Image.NEAREST))
    p_nearest.append(probs_n.argmax())

    p_probs_t.append(probs_t)
    p_probs_b.append(probs_b)

y_true = np.array(y_true)
p_torch, p_bilinear, p_nearest = map(np.array, (p_torch, p_bilinear, p_nearest))

print(f"\nPyTorch top-1:                  {(p_torch == y_true).mean():.4f}")
print(f"TFLite top-1 (bilinear resize): {(p_bilinear == y_true).mean():.4f}")
print(f"TFLite top-1 (nearest resize):  {(p_nearest == y_true).mean():.4f}")
print(f"\nPredictions agree (PyTorch vs TFLite bilinear): {(p_torch == p_bilinear).mean():.4f}")
print(f"Mean abs probability difference: "
      f"{np.abs(np.array(p_probs_t) - np.array(p_probs_b)).mean():.2e}")
print(f"TFLite speed on this PC (CPU): {np.mean(times):.1f} ms/image "
      f"(phone speed will differ)")