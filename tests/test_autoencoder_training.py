"""Automated tests for scripts/train_autoencoder.py (Module 4.2)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("sklearn")

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import train_autoencoder as ta  # noqa: E402
from driftguard.models import Autoencoder  # noqa: E402


def _write_synthetic_dataset(
    base_dir: Path,
    n_samples: int = 300,
    drift_start: int = 200,
    post_shift: float = 5.0,
    seed: int = 13,
) -> tuple[Path, Path]:
    rng = np.random.default_rng(seed)
    X = rng.normal(loc=0.0, scale=1.0, size=(n_samples, 4))
    # Correlated structure so the 2D bottleneck genuinely compresses and reduces loss.
    X[:, 2] = 0.8 * X[:, 0] + 0.2 * rng.normal(size=n_samples)
    X[:, 3] = -0.8 * X[:, 1] + 0.2 * rng.normal(size=n_samples)
    X[drift_start:] += post_shift

    labels = np.zeros(n_samples, dtype=int)
    labels[[10, 175, min(drift_start + 10, n_samples - 1)]] = 1
    regimes = np.where(np.arange(n_samples) < drift_start, 0, 1)

    df = pd.DataFrame(
        {
            "time_index": np.arange(n_samples, dtype=int),
            "sensor_1": X[:, 0],
            "sensor_2": X[:, 1],
            "sensor_3": X[:, 2],
            "sensor_4": X[:, 3],
            "anomaly_label": labels,
            "regime_id": regimes,
        }
    )
    base_dir.mkdir(parents=True, exist_ok=True)
    csv_path = base_dir / "toy_seed_13.csv"
    metadata_path = base_dir / "toy_seed_13_metadata.json"
    df.to_csv(csv_path, index=False)

    metadata = {
        "drift_type": "abrupt",
        "seed": seed,
        "drift_events": [
            {
                "drift_type": "abrupt",
                "start": drift_start,
                "end": drift_start,
                "from_state": 0,
                "to_state": 1,
            }
        ],
    }
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    return csv_path, metadata_path


def test_chronological_boundaries_and_feature_selection(tmp_path: Path) -> None:
    csv_path, meta_path = _write_synthetic_dataset(tmp_path, n_samples=300, drift_start=200)
    df = ta.load_stream_csv(csv_path)
    sensors = ta.identify_sensor_columns(df)
    assert sensors == ["sensor_1", "sensor_2", "sensor_3", "sensor_4"]

    _, drift_start, drift_end = ta.load_drift_metadata(meta_path)
    X_train_df, bounds, train_anom_count = ta.validate_and_extract_training_window(
        df=df,
        sensor_columns=sensors,
        train_end_exclusive=120,
        calibration_end_exclusive=150,
        drift_start=drift_start,
        drift_end=drift_end,
    )

    assert len(X_train_df) == 120
    assert list(X_train_df.columns) == sensors
    assert bounds.train_start == 0
    assert bounds.train_end_exclusive == 120
    assert bounds.calibration_end_exclusive == 150
    assert bounds.drift_start == 200
    assert train_anom_count == 1  # index 10; NOT removed from X_train_df

    # Reject drift occurring inside training or calibration windows.
    with pytest.raises(ValueError, match="strictly after training"):
        ta.validate_and_extract_training_window(df, sensors, 120, 150, drift_start=140, drift_end=140)
    with pytest.raises(ValueError, match="strictly after training"):
        ta.validate_and_extract_training_window(df, sensors, 120, 150, drift_start=150, drift_end=150)


def test_scaler_fitted_exclusively_on_training_data(tmp_path: Path) -> None:
    csv_a, meta_a = _write_synthetic_dataset(tmp_path / "a", post_shift=5.0, seed=19)
    csv_b, meta_b = _write_synthetic_dataset(tmp_path / "b", post_shift=500.0, seed=19)

    df_a = ta.load_stream_csv(csv_a)
    df_b = ta.load_stream_csv(csv_b)
    sensors = ta.identify_sensor_columns(df_a)
    _, ds_a, de_a = ta.load_drift_metadata(meta_a)
    _, ds_b, de_b = ta.load_drift_metadata(meta_b)

    X_train_a, _, _ = ta.validate_and_extract_training_window(df_a, sensors, 120, 150, ds_a, de_a)
    X_train_b, _, _ = ta.validate_and_extract_training_window(df_b, sensors, 120, 150, ds_b, de_b)

    scaler_a, scaled_a = ta.fit_and_transform_training_scaler(X_train_a, sensors)
    scaler_b, scaled_b = ta.fit_and_transform_training_scaler(X_train_b, sensors)

    np.testing.assert_allclose(scaler_a.mean_, scaler_b.mean_)
    np.testing.assert_allclose(scaler_a.scale_, scaler_b.scale_)
    np.testing.assert_allclose(scaled_a, scaled_b)
    np.testing.assert_allclose(scaler_a.mean_, X_train_a.to_numpy().mean(axis=0))

    with pytest.raises(ValueError, match="Non-sensor column"):
        ta.fit_and_transform_training_scaler(
            df_a.iloc[:120][[*sensors, "anomaly_label"]], [*sensors, "anomaly_label"]
        )


def test_training_loss_eval_mode_and_saved_artifacts(tmp_path: Path) -> None:
    csv_path, meta_path = _write_synthetic_dataset(tmp_path, n_samples=300, drift_start=200)
    artifacts_dir = tmp_path / "artifacts"
    reports_dir = tmp_path / "reports"

    result = ta.run_training_pipeline(
        csv_path=csv_path,
        metadata_path=meta_path,
        artifacts_dir=artifacts_dir,
        reports_dir=reports_dir,
        train_end=120,
        calibration_end=150,
        epochs=15,
        batch_size=32,
        learning_rate=0.01,
        seed=42,
    )

    assert result["checkpoint_path"].exists()
    assert result["scaler_path"].exists()
    assert result["config_path"].exists()
    assert result["history_path"].exists()
    assert result["loss_plot_path"].exists()
    assert result["summary_path"].exists()

    history_df = pd.read_csv(result["history_path"])
    assert len(history_df) == 15
    assert np.isfinite(history_df["train_loss"]).all()
    assert (history_df["train_loss"] >= 0.0).all()
    assert history_df["train_loss"].iloc[-1] < history_df["train_loss"].iloc[0]

    checkpoint = torch.load(result["checkpoint_path"], weights_only=True)
    for key in (
        "model_state_dict",
        "architecture",
        "feature_names",
        "training_config",
        "seed",
        "scaler_path",
        "scaler_params",
        "split_boundaries",
        "final_train_loss",
    ):
        assert key in checkpoint

    arch = checkpoint["architecture"]
    reloaded = Autoencoder(
        input_dim=arch["input_dim"],
        hidden_dim=arch["hidden_dim"],
        latent_dim=arch["latent_dim"],
    )
    reloaded.load_state_dict(checkpoint["model_state_dict"])
    reloaded.eval()
    sample = torch.randn(5, arch["input_dim"])
    assert reloaded(sample).shape == (5, arch["input_dim"])

    scaler_npz = np.load(result["scaler_path"])
    assert list(scaler_npz["feature_names"]) == ["sensor_1", "sensor_2", "sensor_3", "sensor_4"]
    assert scaler_npz["mean"].shape == (4,)
    assert scaler_npz["scale"].shape == (4,)


def test_training_is_reproducible_with_fixed_seed() -> None:
    rng = np.random.default_rng(99)
    X_scaled = rng.normal(size=(128, 4))

    model_1, hist_1 = ta.train_autoencoder(
        X_scaled, epochs=5, batch_size=32, learning_rate=0.001, seed=42
    )
    model_2, hist_2 = ta.train_autoencoder(
        X_scaled, epochs=5, batch_size=32, learning_rate=0.001, seed=42
    )

    assert not model_1.training
    assert not model_2.training
    assert hist_1 == hist_2
    for key in model_1.state_dict():
        assert torch.equal(model_1.state_dict()[key], model_2.state_dict()[key])


def test_invalid_inputs_raise_clear_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        ta.load_stream_csv(tmp_path / "missing.csv")

    unsorted = tmp_path / "unsorted.csv"
    unsorted.write_text(
        "time_index,sensor_1,anomaly_label,regime_id\n"
        "5,0.1,0,0\n"
        "2,0.2,0,0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="strictly increasing"):
        ta.load_stream_csv(unsorted)

    with pytest.raises(ValueError, match="epochs"):
        ta.validate_training_config(epochs=0, batch_size=64, learning_rate=0.001)
    with pytest.raises(ValueError, match="batch_size"):
        ta.validate_training_config(epochs=10, batch_size=0, learning_rate=0.001)
    with pytest.raises(ValueError, match="learning_rate"):
        ta.validate_training_config(epochs=10, batch_size=64, learning_rate=-0.01)
