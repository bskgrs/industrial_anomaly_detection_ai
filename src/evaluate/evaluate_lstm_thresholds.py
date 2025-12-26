import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

model = tf.keras.models.load_model("models/lstm_anomaly_model.h5")

X_test = np.load("data/processed/X_test.npy")
y_test = np.load("data/processed/y_test.npy")

probs = model.predict(X_test).ravel()

for t in [0.3, 0.4, 0.5, 0.6]:
    preds = (probs > t).astype(int)

    print(f"\n===== LSTM RESULTS (threshold={t}) =====")
    print(classification_report(y_test, preds))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, preds))
