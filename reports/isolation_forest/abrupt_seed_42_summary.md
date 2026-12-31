# Isolation Forest Baseline Summary: `abrupt_seed_42.csv`

> **Scope & Integrity Notice:** This is a static, unsupervised baseline experiment (not a proposed new algorithm). `time_index`, `anomaly_label`, and `regime_id` were excluded from model inputs. `anomaly_label` was used strictly for offline evaluation and plot overlays — never for training, filtering training data, threshold selection, or hyperparameter tuning.

## 1. Training Configuration

- **Input CSV:** `data/synthetic/abrupt_seed_42.csv` (read-only, chronological order preserved)
- **Metadata JSON:** `data/synthetic/abrupt_seed_42_metadata.json`
- **Sensor features used (4):** `sensor_1`, `sensor_2`, `sensor_3`, `sensor_4`
- **Training window:** observations `0–1499` (1500 observations)
- **Training contamination (offline diagnostic only):** 13 synthetic anomalies (0.87%) were present in the training window and were **not** removed before fitting.
- **Model:** `sklearn.ensemble.IsolationForest(n_estimators=300, contamination=0.01, random_state=42, n_jobs=-1)`
- **Fitted `offset_`:** `-0.574912`
- **Fixed decision threshold (negated score space):** `0.0` (`anomaly_score = -model.decision_function(X)`; values `> 0.0` predict anomaly `1`).
- **Model updates after drift:** None (static detector).

## 2. Evaluation Methodology

- **Pre-drift evaluation:** observations `1500–1999` (500 observations)
- **Post-drift evaluation:** observations `2000–5999` (4000 observations)
- **Drift boundary (from metadata):** `t = 2000`
- **Prediction mapping:** scikit-learn `-1` → `1` (anomaly), `+1` → `0` (normal).
- **PR-AUC definition:** computed via `sklearn.metrics.average_precision_score` using the continuous `anomaly_score`.
- **Undefined metrics:** recorded as `NaN` in the CSV (`N/A` in tables) when a denominator is zero or only one true class is present.

## 3. Measured Results

| Metric | Pre-drift | Post-drift |
| :--- | ---: | ---: |
| Observations | 500 | 4000 |
| Actual anomalies | 8 | 39 |
| Predicted anomalies | 4 | 3011 |
| Precision | 0.2500 | 0.0120 |
| Recall | 0.1250 | 0.9231 |
| F1-score | 0.1667 | 0.0236 |
| False-positive rate (FPR) | 0.0061 | 0.7511 |
| PR-AUC (Average Precision) | 0.3871 | 0.0344 |

### Confusion Matrices (`rows = actual [0, 1]`, `cols = predicted [0, 1]`)

- **Pre-drift:** TN = 489, FP = 3, FN = 7, TP = 1
- **Post-drift:** TN = 986, FP = 2975, FN = 3, TP = 36

### Distribution of Predicted Anomalies

- **Pre-drift (4 predicted anomalies):** 3 occurred on normal observations (75.0%) and 1 occurred on actual anomalies (25.0%).
- **Post-drift (3011 predicted anomalies):** 2975 occurred on normal observations (98.8%) and 36 occurred on actual anomalies (1.2%).

## 4. Did False Alarms Increase After Drift? (Measurement vs Interpretation)

- **Measurement:** Yes — false-positive rate increased from **0.0061** (3/492 normal obs) to **0.7511** (2975/3961 normal obs), an increase of **+0.7450** (123.2×).
- **Interpretation:** Because the Isolation Forest was fitted solely on the initial normal regime, the shifted post-drift operating state lies far from the training distribution's dense core. Tree splits isolate those shifted points near the root, elevating their anomaly scores across the board and driving false alarms upward (severely degrading precision even when recall looks high).

## 5. Limitations of This Static Detector

- **No concept-drift awareness:** Cannot distinguish a new legitimate operating state from genuine point anomalies.
- **Fixed threshold & trees:** Both the isolation trees and `contamination=0.01` offset stay frozen at the initial regime.
- **Unlabelled training contamination:** Real or synthetic anomalies present in the initial training window are absorbed into the baseline model without filtering.
- **Single synthetic benchmark:** Results describe controlled synthetic data and must not be generalised as real industrial deployment performance.

## Artifacts

- Metrics CSV: `reports/isolation_forest/abrupt_seed_42_metrics.csv`
- Score figure: `reports/isolation_forest/abrupt_seed_42_scores.png`
