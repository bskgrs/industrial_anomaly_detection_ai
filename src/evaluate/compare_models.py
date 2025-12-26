import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib.pyplot as plt


# ===== CNN =====
cnn_model = tf.keras.models.load_model("models/cnn_anomaly_model.h5")

datagen = ImageDataGenerator(rescale=1./255)

cnn_data = datagen.flow_from_directory(
    "data/images",
    target_size=(128,128),
    batch_size=32,
    class_mode="binary",
    shuffle=False
)

cnn_probs = cnn_model.predict(cnn_data).ravel()
cnn_preds = (cnn_probs > 0.5).astype(int)
cnn_true = cnn_data.classes

print("\n===== CNN RESULTS (threshold=0.5) =====")
print(classification_report(cnn_true, cnn_preds))
print("Confusion Matrix:")
print(confusion_matrix(cnn_true, cnn_preds))

auc = roc_auc_score(cnn_true, cnn_probs)
print("CNN ROC-AUC:", auc)

fpr, tpr, _ = roc_curve(cnn_true, cnn_probs)

plt.figure()
plt.plot(fpr, tpr, label=f"CNN AUC = {auc:.2f}")
plt.plot([0,1], [0,1], "--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.title("CNN ROC Curve")
plt.show()



# ===== LSTM =====
from sklearn.metrics import roc_curve, roc_auc_score

lstm_probs = lstm_model.predict(X_test).ravel()

fpr, tpr, thresholds = roc_curve(y_test, lstm_probs)
best_idx = np.argmax(tpr - fpr)
best_threshold = thresholds[best_idx]

print("Best LSTM threshold:", best_threshold)
print("LSTM AUC:", roc_auc_score(y_test, lstm_probs))

lstm_preds = (lstm_probs > best_threshold).astype(int)

print("\n===== LSTM RESULTS =====")
print(classification_report(y_test, lstm_preds))
print("Confusion Matrix:")
print(confusion_matrix(y_test, lstm_preds))
