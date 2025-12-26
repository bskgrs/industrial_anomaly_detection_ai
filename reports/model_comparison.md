## Model Comparison: CNN vs LSTM for Anomaly Detection

This study compares two deep learning approaches for industrial anomaly detection:
a Convolutional Neural Network (CNN) trained on signal images, and a Long Short-Term Memory (LSTM) network trained on raw time-series signals.

Both models were evaluated using multiple decision thresholds to analyze their sensitivity–specificity trade-offs.

---

### CNN Results

The CNN model exhibits **high sensitivity to anomaly patterns**, particularly short-duration spike anomalies that are visually distinguishable in signal images.

At lower thresholds (0.3–0.4), the CNN classifies nearly all samples as anomalies, resulting in very high recall but zero precision for the normal class. This behavior indicates over-sensitivity and makes these thresholds unsuitable for practical use.

At threshold **0.5**, the CNN achieves its most balanced performance:

- **Anomaly recall: 1.00**
- **False negatives: 0**
- **False positives: high**

This means that the CNN successfully detects all anomalies but produces a considerable number of false alarms by misclassifying normal samples as anomalous.

At higher thresholds (0.6), the CNN becomes overly conservative and fails to detect anomalies, classifying all samples as normal.

**Interpretation:**  
The CNN prioritizes safety by avoiding missed anomalies, making it suitable for applications where missing an anomaly is more critical than generating false alerts.

---

### LSTM Results

The LSTM model demonstrates a **more conservative and stable classification behavior** across thresholds.

At threshold **0.5**, the LSTM achieves:

- High overall accuracy
- **Zero false positives**
- Some false negatives for short spike anomalies

This suggests that the LSTM effectively captures long-term temporal dependencies (e.g., gradual drift anomalies) but may miss brief, high-amplitude spikes that do not significantly alter the overall temporal structure.

Unlike the CNN, the LSTM does not collapse into extreme behaviors at different thresholds, indicating more robust probability calibration.

---

### Comparative Analysis

| Model | Anomaly Recall | False Negatives | False Positives | Detection Style |
|------|---------------|----------------|----------------|----------------|
| CNN  | **1.00** | **0** | High | Aggressive, safety-oriented |
| LSTM | Moderate | Some | **0** | Conservative, precision-oriented |

The results indicate that **CNN and LSTM models exhibit complementary strengths**:

- **CNN excels at detecting short-term spike anomalies** through spatial pattern recognition in signal images.
- **LSTM performs better in modeling long-term temporal dependencies**, such as gradual drift anomalies.

---

### Conclusion

The choice between CNN and LSTM depends on the application requirements:

- If the priority is to **avoid missing any anomaly**, the CNN is more suitable.
- If the priority is to **reduce false alarms**, the LSTM provides more reliable predictions.

These findings suggest that a hybrid or ensemble approach combining CNN and LSTM predictions could further improve anomaly detection performance in industrial settings.
