# Industrial Anomaly Detection (CNN vs LSTM)

Anomaly detection on industrial signals using deep learning.  
This project compares **CNN (image-based)** and **LSTM (time-series)** approaches on the same synthetic dataset.

---

## What’s the idea?

Industrial sensor data often contains:
- sudden **spikes**
- slow **drifts**
- noisy but mostly normal behavior

This project answers one question:

> **Which model detects anomalies better: CNN or LSTM?**

---

## Models

### 🧠 CNN – Image-Based Detection
- Signals are converted into images
- Model learns spatial patterns

**Behavior**
- Detects **all anomalies**
- Very sensitive
- Higher false alarms

---

### ⏱️ LSTM – Time-Series Detection
- Raw signal windows as input
- Learns temporal dependencies

**Behavior**
- Very stable
- Almost no false alarms
- Can miss short spike anomalies

---

## Results (Threshold-based)

| Model | Recall (Anomaly) | False Positives | Style |
|-----|------------------|----------------|------|
| CNN | **1.00** | High | Aggressive |
| LSTM | ~0.65–0.72 | **0** | Conservative |

> CNN = “Don’t miss anything”  
> LSTM = “Don’t cry wolf”

---

## Key Takeaway

- **CNN** is ideal when missing an anomaly is unacceptable  
- **LSTM** is ideal when false alarms are costly  

👉 Best solution: **CNN + LSTM ensemble**

---

## How to Run

```bash
pip install -r requirements.txt
python src/data/generate_signal.py
python src/train/train_cnn.py
python src/train/train_lstm.py
python src/evaluate/evaluate_cnn_thresholds.py
python src/evaluate/evaluate_lstm_thresholds.py
