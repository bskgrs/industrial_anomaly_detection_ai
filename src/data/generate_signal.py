import numpy as np
import os

# -----------------------------
# CONFIG
# -----------------------------
N_SAMPLES = 500
TIME_STEPS = 100
ANOMALY_RATIO = 0.3

np.random.seed(42)

signals = []
labels = []

for i in range(N_SAMPLES):
    t = np.linspace(0, 10, TIME_STEPS)

    # -----------------------------
    # NORMAL SIGNAL
    # -----------------------------
    signal = np.sin(t)
    signal += np.random.normal(0, 0.05, TIME_STEPS)

    label = 0

    # -----------------------------
    # ANOMALY INJECTION
    # -----------------------------
    if np.random.rand() < ANOMALY_RATIO:
        anomaly_type = np.random.choice(["spike", "drift"])

        if anomaly_type == "spike":
            idx = np.random.randint(20, 80)
            signal[idx:idx+3] += np.random.uniform(1.5, 2.5)

        elif anomaly_type == "drift":
            drift = np.linspace(0, np.random.uniform(0.5, 1.0), TIME_STEPS)
            signal += drift

        label = 1

    signals.append(signal)
    labels.append(label)

signals = np.array(signals)
labels = np.array(labels)

# -----------------------------
# LSTM FORMAT
# -----------------------------
X = signals[..., np.newaxis]  # (N, T, 1)
y = labels

os.makedirs("data/processed", exist_ok=True)

np.save("data/processed/X.npy", X)
np.save("data/processed/y.npy", y)

print("✅ Synthetic signal dataset created")
print("X shape:", X.shape)
print("y distribution:", np.bincount(y))
