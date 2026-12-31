# Fair Detector Comparison Summary: `abrupt_seed_42.csv`

> **Scope & Integrity Notice:** Both detectors were evaluated under identical chronological splits, identical pre-fitted `StandardScaler` parameters, and identical unsupervised 99th-percentile linear calibration (`1200–1499`). `anomaly_label` was used exclusively during offline evaluation; `regime_id` was never used. The original Module 3 Isolation Forest baseline outputs were not modified.

## 1. Shared Experimental Protocol

- **Dataset:** `data/synthetic/abrupt_seed_42.csv` (read-only, chronological order preserved)
- **Metadata JSON:** `data/synthetic/abrupt_seed_42_metadata.json` (drift boundary validated at `t = 2000`)
- **Features (4):** `sensor_1`, `sensor_2`, `sensor_3`, `sensor_4`
- **Shared scaler:** `artifacts/autoencoder/abrupt_seed_42_scaler.npz` (restored without refitting)
- **Training window:** `0–1199` (1,200 obs; contains `12` unremoved synthetic anomalies)
- **Calibration window:** `1200–1499` (300 obs; unfiltered; `np.quantile(..., 0.99, method="linear")`)
- **Pre-drift evaluation:** `1500–1999` (500 obs)
- **Post-drift evaluation:** `2000–5999` (4,000 obs)

### Model Configurations & Separate Thresholds

- **Isolation Forest:** `IsolationForest(n_estimators=300, contamination="auto", random_state=42, n_jobs=-1)` trained on standardized rows `0–1199`. Score = `-model.score_samples(X_scaled)`. Fixed threshold = **`0.564308`**.
- **Autoencoder:** frozen checkpoint `artifacts/autoencoder/abrupt_seed_42_checkpoint.pt` (`Autoencoder(4, 8, 2)`, CPU, `eval()`, `torch.no_grad()`). Score = `model.reconstruction_error(X_scaled)` (MSE). Fixed threshold = **`1.664577`**.
- **Why thresholds differ numerically:** Isolation Forest outputs negative average normalized tree path lengths (`~0.35–0.85` after negation), whereas the Autoencoder outputs mean squared reconstruction errors (`~0.001–44.5`). Comparing their raw thresholds directly would be meaningless; each model must be calibrated at the same quantile (`p99`) on its own native score scale.

## 2. Pre-Drift Comparison (`1500–1999`, n=500, 8 actual anomalies)

| Model | Pred. Anom. | TN / FP / FN / TP | Precision | Recall | F1-score | FPR | Average Precision |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| Isolation Forest | 6 | 488 / 4 / 6 / 2 | 0.3333 | 0.2500 | 0.2857 | 0.0081 | 0.3865 |
| Autoencoder | 16 | 483 / 9 / 1 / 7 | 0.4375 | 0.8750 | 0.5833 | 0.0183 | 0.8660 |

## 3. Post-Drift Comparison (`2000–5999`, n=4,000, 39 actual anomalies)

| Model | Pred. Anom. | TN / FP / FN / TP | Precision | Recall | F1-score | FPR | Average Precision |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| Isolation Forest | 3121 | 876 / 3085 / 3 / 36 | 0.0115 | 0.9231 | 0.0228 | 0.7788 | 0.0414 |
| Autoencoder | 3543 | 453 / 3508 / 4 / 35 | 0.0099 | 0.8974 | 0.0195 | 0.8856 | 0.5167 |

## 4. Measured Findings vs. Interpretation

- **Measurement (thresholded detection):** Both static models suffer severe post-drift false-alarm inflation: Isolation Forest FPR rises from `0.0081` to `0.7788`, while Autoencoder FPR rises from `0.0183` to `0.8856`. Both collapse to precision near the `0.0098` base rate (`IF=0.0115`, `AE=0.0099`).
- **Measurement (ranking):** In continuous anomaly ranking (Average Precision), the Autoencoder leads both pre-drift (`0.8660` vs `0.3865`) and post-drift (`0.5167` vs `0.0414`).
- **Interpretation:** Under this specific synthetic abrupt-drift protocol, *neither* static detector remains operationally trustworthy with a frozen threshold — both flood operators with false alarms. However, Isolation Forest's bounded tree-path scores saturate once shifted points leave the training box (erasing ranking differences between normal shifted points and true spikes), whereas the Autoencoder's unbounded quadratic MSE grows sharply with distance from the learned subspace, preserving partial outlier ranking even after its static threshold fails.

## 5. Limitations

- Single synthetic abrupt-drift stream and single seed (`seed=42`); results do not generalise directly to real industrial sensors or other drift types (`gradual`, `incremental`, `recurring`).
- Only `8` anomalies exist in the pre-drift evaluation window, so pre-drift point estimates carry notable sampling variability.
- Both models remain completely static after training; no drift detector or adaptation strategy is evaluated here.

## 6. Saved Artifacts

- Metrics CSV: `reports/model_comparison/abrupt_seed_42_comparison_metrics.csv`
- Predictions CSV: `reports/model_comparison/abrupt_seed_42_comparison_predictions.csv`
- Metric comparison chart: `reports/model_comparison/abrupt_seed_42_metric_comparison.png`
- Score comparison plot: `reports/model_comparison/abrupt_seed_42_score_comparison.png`
- Confusion matrices grid: `reports/model_comparison/abrupt_seed_42_confusion_matrices.png`
- Aligned IF checkpoint: `artifacts/model_comparison/abrupt_seed_42_if_checkpoint.joblib`
- Frozen thresholds JSON: `artifacts/model_comparison/abrupt_seed_42_thresholds.json`

## 7. Environment

- Python executable: `D:\Installed_softwares\envs\driftlab\python.exe` (3.11.18)
- `torch`: `2.16.0+cpu`, `scikit-learn`: `1.9.1`, `numpy`: `2.4.6`, `pandas`: `3.1.2`
