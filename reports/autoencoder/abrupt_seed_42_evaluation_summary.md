# Autoencoder Evaluation Summary: `abrupt_seed_42.csv`

> **Scope & Integrity Notice:** Reuses precomputed reconstruction scores from Module 4.3, the frozen checkpoint from Module 4.2, and the fixed calibration threshold. Predictions depend solely on `reconstruction_error > threshold`. Ground-truth `anomaly_label` was used strictly for offline evaluation and visual overlays. Classification metrics are reported only for `pre_drift` and `post_drift`.

## 1. Inputs & Fixed Decision Rule

- **Dataset CSV:** `data/synthetic/abrupt_seed_42.csv` (read-only)
- **Precomputed scores CSV:** `reports/autoencoder/abrupt_seed_42_reconstruction_scores.csv`
- **Checkpoint metadata:** `artifacts/autoencoder/abrupt_seed_42_checkpoint.pt` (`Autoencoder(4, 8, 2)`)
- **Threshold JSON:** `artifacts/autoencoder/abrupt_seed_42_threshold.json`
- **Fixed threshold:** **`1.664577`** (unchanged across both evaluation windows)
- **Prediction rule:** `reconstruction_error > threshold → 1 (anomaly)`, else `0 (normal)`
- **Ranking metric:** `sklearn.metrics.average_precision_score(y_true, reconstruction_error)` (Average Precision; not trapezoidal PR-AUC)

## 2. Classification Metrics (Measured)

| Metric | Pre-drift (`1500–1999`) | Post-drift (`2000–5999`) |
| :--- | ---: | ---: |
| Observations | 500 | 4000 |
| Actual anomalies | 8 | 39 |
| Actual normal | 492 | 3961 |
| Predicted anomalies | 16 | 3543 |
| True negatives (TN) | 483 | 453 |
| False positives (FP) | 9 | 3508 |
| False negatives (FN) | 1 | 4 |
| True positives (TP) | 7 | 35 |
| Precision | 0.4375 | 0.0099 |
| Recall | 0.8750 | 0.8974 |
| F1-score | 0.5833 | 0.0195 |
| False-positive rate (FPR) | 0.0183 | 0.8856 |
| Average Precision | 0.8660 | 0.5167 |

## 3. Diagnostic Threshold Analysis (Measured)

| Diagnostic | Pre-drift | Post-drift |
| :--- | ---: | ---: |
| Normal observations above threshold | 1.83% (9/492) | 88.56% (3508/3961) |
| Actual anomalies at or below threshold (missed) | 12.50% (1/8) | 10.26% (4/39) |
| Actual anomalies above threshold (detected) | 87.50% (7/8) | 89.74% (35/39) |

## 4. Reliability Under Drift (Measurement vs Interpretation)

- **Measurement:** False-positive rate rose from **`0.0183`** to **`0.8856`** (Δ = `+0.8673`, `48.4×`). Precision fell from **`0.4375`** to **`0.0099`**, and Average Precision fell from **`0.8660`** to **`0.5167`**.
- **Interpretation:** High post-drift recall reflects the fact that almost the entire shifted normal regime crossed the frozen calibration threshold — not improved anomaly detection. Precision collapses to near the anomaly base rate, showing severe alarm fatigue and loss of reliability when a static Autoencoder operates past an abrupt drift.

## 5. Saved Artifacts

- Metrics CSV: `reports/autoencoder/abrupt_seed_42_evaluation_metrics.csv`
- Predictions CSV: `reports/autoencoder/abrupt_seed_42_predictions.csv`
- Score evaluation plot: `reports/autoencoder/abrupt_seed_42_evaluation.png`
- Confusion matrices plot: `reports/autoencoder/abrupt_seed_42_confusion_matrices.png`

## 6. Environment

- Python executable: `C:\Program Files\Python312\python.exe` (3.12.2)
- `torch`: `2.16.0+cpu`, `scikit-learn`: `1.10.0`, `numpy`: `2.5.1`, `pandas`: `3.0.5`
