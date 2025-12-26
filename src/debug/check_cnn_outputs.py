import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np

model = tf.keras.models.load_model("models/cnn_anomaly_model.h5")

datagen = ImageDataGenerator(rescale=1./255)

data = datagen.flow_from_directory(
    "data/images",
    target_size=(128,128),
    batch_size=32,
    class_mode="binary",
    shuffle=False
)

preds = model.predict(data).ravel()

print("🔹 Prediction stats")
print("Min:", preds.min())
print("Max:", preds.max())
print("Mean:", preds.mean())
print("First 20 predictions:", preds[:20])
