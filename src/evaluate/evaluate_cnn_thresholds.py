import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# -----------------------------
# LOAD MODEL
# -----------------------------
cnn_model = tf.keras.models.load_model("models/cnn_anomaly_model.h5")

datagen = ImageDataGenerator(rescale=1./255)

cnn_data = datagen.flow_from_directory(
    "data/images",
    target_size=(128, 128),
    batch_size=32,
    class_mode="binary",
    shuffle=False
)

# -----------------------------
# PREDICTIONS
# -----------------------------
cnn_probs = cnn_model.predict(cnn_data).ravel()
cnn_true = cnn_data.classes

# -----------------------------
# THRESHOLD ANALYSIS
# -----------------------------
for t in [0.3, 0.4, 0.5, 0.6]:
    preds = (cnn_probs > t).astype(int)

    print(f"\n===== CNN RESULTS (threshold={t}) =====")
    print(classification_report(cnn_true, preds))
    print("Confusion Matrix:")
    print(confusion_matrix(cnn_true, preds))
