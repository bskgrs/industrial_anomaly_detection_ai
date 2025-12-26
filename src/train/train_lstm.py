import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import os

EPOCHS = 20
BATCH_SIZE = 32

X = np.load("data/processed/X.npy")
y = np.load("data/processed/y.npy")

split = int(0.8 * len(X))

X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

model = Sequential([
    LSTM(64, input_shape=(X.shape[1], 1)),
    Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["precision", "recall"]
)

model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE
)

os.makedirs("models", exist_ok=True)
model.save("models/lstm_anomaly_model.h5")

np.save("data/processed/X_test.npy", X_test)
np.save("data/processed/y_test.npy", y_test)
