# Autoencoder Training Summary: `abrupt_seed_42.csv`

> **Scope & Integrity Notice:** This module performs *training only* on the initial chronological training window (`0–1199`). `time_index`, `anomaly_label`, and `regime_id` were excluded from scaling and model fitting. Calibration, anomaly-threshold selection, and pre-/post-drift evaluation are deliberately deferred to later modules.

## 1. Dataset & Chronological Split

- **Input CSV:** `data/synthetic/abrupt_seed_42.csv` (read-only, chronological order preserved)
- **Metadata JSON:** `data/synthetic/abrupt_seed_42_metadata.json`
- **Sensor features (4):** `sensor_1`, `sensor_2`, `sensor_3`, `sensor_4`
- **Training window:** `0–1199` (1200 observations) — **used for StandardScaler fit & model training**
- **Calibration window:** `1200–1499` — untouched in this module
- **Pre-drift evaluation window:** `1500–1999` — untouched in this module
- **Post-drift evaluation window:** `2000–5999` — untouched in this module
- **Validated drift boundary (metadata):** `t = 2000`
- **Training contamination (offline diagnostic only):** 12 synthetic anomalies (1.00%) were present in the training window and were **not** removed before fitting.

## 2. Preprocessing (`StandardScaler`)

- Fitted exclusively on training observations (feature order preserved).
- Fitted means: `sensor_1`: 0.0003, `sensor_2`: 0.0241, `sensor_3`: -0.0557, `sensor_4`: -0.0159
- Fitted standard deviations: `sensor_1`: 1.0175, `sensor_2`: 1.1089, `sensor_3`: 1.0496, `sensor_4`: 1.0737

## 3. Model & Training Configuration

- **Model:** `driftguard.models.Autoencoder(input_dim=4, hidden_dim=8, latent_dim=2)` (118 trainable parameters)
- **Encoder:** `Linear(4, 8) → ReLU → Linear(8, 2)`
- **Decoder:** `Linear(2, 8) → ReLU → Linear(8, 4)` (linear output layer)
- **Epochs:** 100 (no early stopping)
- **Batch size:** 64 (training DataLoader shuffled with fixed seed)
- **Optimizer:** Adam (`lr=0.001`)
- **Loss:** MSELoss
- **Device:** `cpu`
- **Random seed:** `42` (Python, NumPy, PyTorch, DataLoader generator)

## 4. Training Loss Summary (Measured)

- **Epoch 1 average MSE:** `1.018698`
- **Final epoch (100) average MSE:** `0.389168`
- **Minimum average MSE observed:** `0.389168`
- **Relative reduction (epoch 1 → final):** `61.8%`

## 5. Saved Artifacts

- Checkpoint: `artifacts/autoencoder/abrupt_seed_42_checkpoint.pt`
- Scaler parameters: `artifacts/autoencoder/abrupt_seed_42_scaler.npz`
- Run config JSON: `artifacts/autoencoder/abrupt_seed_42_config.json`
- Training history CSV: `reports/autoencoder/abrupt_seed_42_training_history.csv`
- Training loss plot: `reports/autoencoder/abrupt_seed_42_training_loss.png`

## 6. Deferred Steps

- Anomaly threshold calibration using window `1200–1499`.
- Pre-drift (`1500–1999`) and post-drift (`2000–5999`) anomaly evaluation.
