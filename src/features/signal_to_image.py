import numpy as np
import matplotlib.pyplot as plt
import os

X = np.load("data/processed/X.npy")
y = np.load("data/processed/y.npy")

IMG_SIZE = (128, 128)

BASE_DIR = "data/images"
NORMAL_DIR = os.path.join(BASE_DIR, "normal")
ANOMALY_DIR = os.path.join(BASE_DIR, "anomaly")

os.makedirs(NORMAL_DIR, exist_ok=True)
os.makedirs(ANOMALY_DIR, exist_ok=True)

for i in range(len(X)):
    signal = X[i].squeeze()
    label = y[i]

    plt.figure(figsize=(2, 2))
    plt.plot(signal, color="black", linewidth=1)
    plt.axis("off")

    save_path = NORMAL_DIR if label == 0 else ANOMALY_DIR
    plt.savefig(
        os.path.join(save_path, f"{i}.png"),
        dpi=64,
        bbox_inches="tight",
        pad_inches=0
    )
    plt.close()

print("✅ Signal images generated for CNN")
