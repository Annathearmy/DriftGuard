# Autoencoder Reconstruction Error Analysis: `abrupt_seed_42.csv`

> **Scope & Integrity Notice:** The trained Autoencoder and `StandardScaler` from Module 4.2 were loaded frozen on CPU without retraining or refitting. Neither `anomaly_label` nor `regime_id` was used for scaling, scoring, calibration, or plotting. No classification metrics (precision, recall, F1, FPR, Average Precision) are computed in this module.

## 1. Model, Scaler & Input Configuration

- **Input CSV:** `data/synthetic/abrupt_seed_42.csv` (read-only, chronological order preserved)
- **Sensor features (4):** `sensor_1`, `sensor_2`, `sensor_3`, `sensor_4`
- **Model checkpoint:** `artifacts/autoencoder/abrupt_seed_42_checkpoint.pt` (`Autoencoder(4, 8, 2)`, frozen `eval()` mode)
- **Scaler archive:** `artifacts/autoencoder/abrupt_seed_42_scaler.npz` (restored without refitting)
- **Scoring function:** `model.reconstruction_error(X)` (per-observation MSE across 4 standardized sensors, `torch.no_grad()`, CPU)

## 2. Calibration Method & Fixed Threshold

- **Calibration window:** observations `1200–1499` (300 observations; unfiltered)
- **Quantile:** `0.99` (99th percentile)
- **Method:** NumPy `np.quantile(..., 0.99, method="linear")`
- **Calibrated threshold:** **`1.664577`**
- **Threshold artifact:** `artifacts/autoencoder/abrupt_seed_42_threshold.json`
- Evaluation observations (`1500–5999`) and labels were not inspected when setting this threshold.

## 3. Descriptive Reconstruction Error Statistics

| Split | Range | Count | Mean | Median | Std | Min | Max | p95 | p99 | > Threshold |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `training` | `0–1199` | 1200 | 0.3888 | 0.2567 | 0.5371 | 0.0017 | 8.4432 | 1.1122 | 2.0726 | 16 (1.3%) |
| `calibration` | `1200–1499` | 300 | 0.3908 | 0.2404 | 0.4879 | 0.0035 | 5.7278 | 1.1575 | 1.6646 | 3 (1.0%) |
| `pre_drift` | `1500–1999` | 500 | 0.4758 | 0.2663 | 0.8940 | 0.0013 | 9.7832 | 1.3745 | 5.7501 | 16 (3.2%) |
| `post_drift` | `2000–5999` | 4000 | 4.0486 | 3.6549 | 2.5823 | 0.0223 | 44.5010 | 7.8733 | 10.8846 | 3543 (88.6%) |

## 4. Measured Shift (Descriptive Only)

- **Pre-drift → Post-drift mean error:** `0.4758` → `4.0486` (**8.51×**)
- **Pre-drift → Post-drift median error:** `0.2663` → `3.6549` (**13.73×**)
- **Observations exceeding calibrated threshold (`1.6646`):** pre-drift `16/500` (3.2%) vs. post-drift `3543/4000` (88.6%)

## 5. Saved Artifacts

- Per-observation scores CSV: `reports/autoencoder/abrupt_seed_42_reconstruction_scores.csv`
- Threshold JSON: `artifacts/autoencoder/abrupt_seed_42_threshold.json`
- Reconstruction score figure: `reports/autoencoder/abrupt_seed_42_reconstruction_scores.png`

## 6. Deferred Work

- Ground-truth classification evaluation (precision, recall, F1, FPR, Average Precision) against `anomaly_label` is deferred to the next module.
