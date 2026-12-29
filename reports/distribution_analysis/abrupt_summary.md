# Distribution Analysis Summary: `abrupt_seed_42.csv`

> **Offline diagnostic notice:** `anomaly_label == 0` and `regime_id` are used strictly to inspect normal-state distribution shifts offline. Neither column is a predictive feature or input to any anomaly detector, drift detector, or adaptation procedure.

## Dataset Overview

- **Input file:** `data/synthetic/abrupt_seed_42.csv` (read-only, chronological order preserved)
- **Total observations:** 6000
- **Normal observations analysed:** 5940 (60 labelled anomalies excluded)
- **Normal observations per regime:** `regime 0`: 1979 normal obs, `regime 1`: 3961 normal obs
- **Regime pairs compared:** 1
- **Statistics table:** `reports/distribution_analysis/abrupt_statistics.csv`
- **Statistical backend:** exact NumPy fallback (`scipy` was not installed in this environment)

## Largest Distribution Changes

- **Largest Wasserstein distance:** `sensor_4` (regime 0 vs 1) — **2.4454** (mean -0.0318 → -2.4770, std 1.0221 → 1.5279)
- **Largest KS statistic:** `sensor_3` (regime 0 vs 1) — **0.6773** (p = 0.000e+00)
- **Largest absolute mean shift:** `sensor_4` (regime 0 vs 1) — **2.4452**
- **Smallest Wasserstein distance:** `sensor_1` (regime 0 vs 1) — **1.4900** (KS = 0.6294, p = 0.000e+00)

## Ranking by Wasserstein Distance

| Rank | Sensor | Regimes | Abs mean diff | Std A → B | KS stat | KS p-value | Wasserstein |
| ---: | :--- | :--- | ---: | :--- | ---: | ---: | ---: |
| 1 | `sensor_4` | 0 vs 1 | 2.4452 | 1.0221 → 1.5279 | 0.6745 | 0.000e+00 | 2.4454 |
| 2 | `sensor_3` | 0 vs 1 | 2.2023 | 0.9948 → 1.2559 | 0.6773 | 0.000e+00 | 2.2023 |
| 3 | `sensor_2` | 0 vs 1 | 1.7993 | 1.0050 → 0.9970 | 0.6419 | 0.000e+00 | 1.7993 |
| 4 | `sensor_1` | 0 vs 1 | 1.4900 | 0.9859 → 0.7369 | 0.6294 | 0.000e+00 | 1.4900 |

## Interpretation Caveat

A very small KS p-value only indicates strong statistical evidence that two samples were not drawn from the exact same distribution. With large sample sizes (thousands of observations per regime), even tiny, operationally negligible shifts can produce extremely small p-values. Always evaluate **effect sizes** (Wasserstein distance, KS statistic, and changes in mean and standard deviation) alongside downstream anomaly-detection impact rather than relying on p-values alone.
