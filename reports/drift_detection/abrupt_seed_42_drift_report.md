# Statistical Drift Detection Report: `abrupt_seed_42.csv`

> **Streaming Integrity Notice:** All observations (`0–5999`) were processed strictly in chronological order using four independent detector instances per algorithm (one per sensor). `anomaly_label` and `regime_id` were never used, anomalies were not removed, and ground-truth drift metadata (`t = 2000`) was read **only after** detection finished for retrospective evaluation.

## 1. Preprocessing & Bounded Signal Transformation

- **Input CSV:** `data/synthetic/abrupt_seed_42.csv` (read-only)
- **Pre-fitted scaler:** `artifacts/autoencoder/abrupt_seed_42_scaler.npz` (fitted on `0–1199`, restored without refitting)
- **Sensors (4):** `sensor_1`, `sensor_2`, `sensor_3`, `sensor_4`
- **Transformation:** `u = 0.5 + arctan(z) / pi`, where `z` is the standardized sensor value.
- **Properties & limitations:** Maps all finite values smoothly into `(0, 1)` while preserving order and sign symmetry around `u = 0.5` (`z = 0`). Prevents extreme point anomalies from unboundedly dominating drift statistics, **but** compresses large shifts in the tails (e.g., `z = 5` and `z = 10` lie close together near `1.0`) and introduces a nonlinear scale. Both detectors monitor each sensor marginally (univariate means), so they cannot directly detect pure correlation/covariance changes whose per-sensor means stay constant.

## 2. Detector Configurations (Effective Installed Defaults)

- **River version:** `0.28.0`
- **ADWIN (×4 independent instances):** `{"delta": 0.002, "clock": 32, "max_buckets": 5, "min_window_length": 5, "grace_period": 10}`
- **Page-Hinkley (×4 independent instances):** `{"min_instances": 30, "delta": 0.005, "threshold": 50.0, "alpha": 0.9999, "mode": "both"}`
- **Config artifact:** `artifacts/drift_detection/abrupt_seed_42_detector_config.json`

## 3. System-Level Retrospective Evaluation (Measured, Drift at `t = 2000`)

| Detector | Total Events | Pre-drift False Alarms | Post-drift Detections | First System Alert | First Post-drift Alert | Detection Delay (obs) | Drift Missed? | Sensors Detecting Drift |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| `ADWIN` | 4 | 0 | 4 | 2047 | 2047 | 47 | No | sensor_1,sensor_2,sensor_3,sensor_4 |
| `PageHinkley` | 4 | 0 | 4 | 2137 | 2137 | 137 | No | sensor_1,sensor_2,sensor_3,sensor_4 |

## 4. Sensor-Level Detection Breakdown (Measured)

| Detector | Sensor | Total Events | Pre-drift False Alarms | Post-drift Detections | First Post-drift Alert | Delay (obs) | Event Indices |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `ADWIN` | `sensor_1` | 1 | 0 | 1 | 2047 | 47 | 2047 |
| `ADWIN` | `sensor_2` | 1 | 0 | 1 | 2047 | 47 | 2047 |
| `ADWIN` | `sensor_3` | 1 | 0 | 1 | 2047 | 47 | 2047 |
| `ADWIN` | `sensor_4` | 1 | 0 | 1 | 2079 | 79 | 2079 |
| `PageHinkley` | `sensor_1` | 1 | 0 | 1 | 2179 | 179 | 2179 |
| `PageHinkley` | `sensor_2` | 1 | 0 | 1 | 2166 | 166 | 2166 |
| `PageHinkley` | `sensor_3` | 1 | 0 | 1 | 2137 | 137 | 2137 |
| `PageHinkley` | `sensor_4` | 1 | 0 | 1 | 2150 | 150 | 2150 |

## 5. Measurement vs. Interpretation

- **Measurement:** After drift at `t = 2000`, ADWIN raised its first system-level post-drift alert at `t = 2047` (delay = `47` obs; pre-drift false alarms = `0`), while Page-Hinkley raised its first post-drift alert at `t = 2137` (delay = `137` obs; pre-drift false alarms = `0`).
- **Interpretation:** Both detectors monitor *mean shifts* in the bounded signals. Because the abrupt shift moves all four sensors substantially away from `u = 0.5` (some upward, some downward), both algorithms are sensitive to the regime transition once enough post-drift observations accumulate to exceed their statistical stopping criteria. Any difference in delay and false alarms reflects the trade-off between ADWIN's adaptive window Hoeffding-bound test and Page-Hinkley's cumulative-sum change test with default `threshold=50.0`.

## 6. Saved Artifacts

- Events CSV: `reports/drift_detection/abrupt_seed_42_drift_events.csv`
- Detection summary CSV: `reports/drift_detection/abrupt_seed_42_detection_summary.csv`
- Detection plot: `reports/drift_detection/abrupt_seed_42_detection_plot.png`
- Detector config JSON: `artifacts/drift_detection/abrupt_seed_42_detector_config.json`

## 7. Environment

- Python executable: `D:\Installed_softwares\envs\driftlab\python.exe` (3.11.18)
- `river`: `0.28.0`, `scikit-learn`: `1.9.1`, `numpy`: `2.4.6`, `pandas`: `3.1.2`
