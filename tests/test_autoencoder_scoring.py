"""Automated tests for scripts/score_autoencoder.py (Module 4.3)."""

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

import score_autoencoder as sa  # noqa: E402
import train_autoencoder as ta  # noqa: E402


def _build_trained_fixture(
    base_dir: Path,
    n_samples: int = 300,
    drift_start: int = 200,
    seed: int = 23,
) -> dict[str, Path]:
    base_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    X = rng.normal(loc=0.0, scale=1.0, size=(n_samples, 4))
    X[:, 2] = 0.7 * X[:, 0] + 0.3 * rng.normal(size=n_samples)
    X[:, 3] = -0.7 * X[:, 1] + 0.3 * rng.normal(size=n_samples)
    X[drift_start:] += 3.5

    labels = np.zeros(n_samples, dtype=int)
    labels[[15, 130, 175, 230]] = 1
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
    csv_path = base_dir / "toy_seed_23.csv"
    meta_path = base_dir / "toy_seed_23_metadata.json"
    df.to_csv(csv_path, index=False)
    meta_path.write_text(
        json.dumps(
            {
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
        ),
        encoding="utf-8",
    )

    artifacts_dir = base_dir / "artifacts"
    reports_dir = base_dir / "reports"
    train_res = ta.run_training_pipeline(
        csv_path=csv_path,
        metadata_path=meta_path,
        artifacts_dir=artifacts_dir,
        reports_dir=reports_dir,
        train_end=120,
        calibration_end=150,
        epochs=6,
        batch_size=32,
        learning_rate=0.005,
        seed=42,
    )
    return {
        "csv": csv_path,
        "checkpoint": train_res["checkpoint_path"],
        "scaler": train_res["scaler_path"],
        "threshold": artifacts_dir / "toy_seed_23_threshold.json",
        "reports": reports_dir,
    }


def test_checkpoint_loading_and_scaler_restoration(tmp_path: Path) -> None:
    fx = _build_trained_fixture(tmp_path)
    model, checkpoint = sa.load_autoencoder_checkpoint(fx["checkpoint"])
    assert not model.training
    assert checkpoint["feature_names"] == ["sensor_1", "sensor_2", "sensor_3", "sensor_4"]

    scaler = sa.restore_standard_scaler(fx["scaler"], checkpoint["feature_names"])
    saved = np.load(fx["scaler"], allow_pickle=False)
    np.testing.assert_allclose(scaler.mean_, saved["mean"])
    np.testing.assert_allclose(scaler.scale_, saved["scale"])
    assert scaler.n_features_in_ == 4

    with pytest.raises(ValueError, match="does not match checkpoint features"):
        sa.restore_standard_scaler(fx["scaler"], ["sensor_2", "sensor_1", "sensor_3", "sensor_4"])


def test_feature_selection_and_chronological_splitting(tmp_path: Path) -> None:
    fx = _build_trained_fixture(tmp_path)
    df = sa.load_stream_csv(fx["csv"])
    _, checkpoint = sa.load_autoencoder_checkpoint(fx["checkpoint"])
    features = sa.select_sensor_features(df, checkpoint["feature_names"])
    assert list(features.columns) == ["sensor_1", "sensor_2", "sensor_3", "sensor_4"]

    splits = sa.assign_chronological_splits(
        df["time_index"].to_numpy(dtype=np.int64),
        checkpoint["split_boundaries"],
    )
    assert int(np.sum(splits == "training")) == 120
    assert int(np.sum(splits == "calibration")) == 30
    assert int(np.sum(splits == "pre_drift")) == 50
    assert int(np.sum(splits == "post_drift")) == 100

    bad_bounds = dict(checkpoint["split_boundaries"])
    bad_bounds["calibration_start"] = bad_bounds["train_end_inclusive"]  # overlap
    with pytest.raises(ValueError, match="overlapping"):
        sa.assign_chronological_splits(df["time_index"].to_numpy(dtype=np.int64), bad_bounds)


def test_scores_threshold_and_label_invariance(tmp_path: Path) -> None:
    fx = _build_trained_fixture(tmp_path / "orig")
    res_orig = sa.run_scoring_pipeline(
        csv_path=fx["csv"],
        checkpoint_path=fx["checkpoint"],
        scaler_path=fx["scaler"],
        threshold_output_path=fx["threshold"],
        reports_dir=fx["reports"],
    )

    scores = res_orig["scores"]
    splits = res_orig["splits"]
    assert scores.shape == (300,)
    assert np.isfinite(scores).all()
    assert (scores >= 0.0).all()

    expected_threshold = float(np.quantile(scores[splits == "calibration"], 0.99, method="linear"))
    assert res_orig["threshold"] == pytest.approx(expected_threshold)

    # Flip anomaly_label and regime_id everywhere -> scores & threshold must be identical.
    modified_csv = tmp_path / "flipped_labels.csv"
    df_flipped = pd.read_csv(fx["csv"])
    df_flipped["anomaly_label"] = 1 - df_flipped["anomaly_label"]
    df_flipped["regime_id"] = 42
    df_flipped.to_csv(modified_csv, index=False)

    res_flipped = sa.run_scoring_pipeline(
        csv_path=modified_csv,
        checkpoint_path=fx["checkpoint"],
        scaler_path=fx["scaler"],
        threshold_output_path=tmp_path / "flipped_threshold.json",
        reports_dir=tmp_path / "flipped_reports",
    )

    np.testing.assert_array_equal(res_orig["scores"], res_flipped["scores"])
    assert res_orig["threshold"] == res_flipped["threshold"]

    # Saved CSV has exact required schema and one row per observation.
    scores_df = pd.read_csv(res_orig["scores_csv_path"])
    assert list(scores_df.columns) == ["time_index", "reconstruction_error", "split"]
    assert len(scores_df) == 300
    assert res_orig["figure_path"].exists()
    assert res_orig["summary_path"].exists()
    assert res_orig["threshold_output_path"].exists()


def test_reproducibility_across_runs(tmp_path: Path) -> None:
    fx = _build_trained_fixture(tmp_path)
    run_1 = sa.run_scoring_pipeline(
        fx["csv"], fx["checkpoint"], fx["scaler"], tmp_path / "t1.json", tmp_path / "r1"
    )
    run_2 = sa.run_scoring_pipeline(
        fx["csv"], fx["checkpoint"], fx["scaler"], tmp_path / "t2.json", tmp_path / "r2"
    )

    np.testing.assert_array_equal(run_1["scores"], run_2["scores"])
    assert run_1["threshold"] == run_2["threshold"]


def test_invalid_inputs_raise_clear_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        sa.load_stream_csv(tmp_path / "missing.csv")
    with pytest.raises(FileNotFoundError):
        sa.load_autoencoder_checkpoint(tmp_path / "missing.pt")
    with pytest.raises(FileNotFoundError):
        sa.restore_standard_scaler(tmp_path / "missing.npz", ["sensor_1"])

    unsorted = tmp_path / "unsorted.csv"
    unsorted.write_text("time_index,sensor_1\n2,0.1\n1,0.2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="strictly increasing"):
        sa.load_stream_csv(unsorted)

    with pytest.raises(ValueError, match="non-empty"):
        sa.calibrate_threshold(np.array([]))
    with pytest.raises(ValueError, match="Quantile"):
        sa.calibrate_threshold(np.array([0.1, 0.2]), quantile=1.5)

    # Zero/negative scaler scale must be rejected.
    bad_scaler = tmp_path / "bad_scaler.npz"
    np.savez(
        bad_scaler,
        mean=np.array([0.0]),
        scale=np.array([0.0]),
        var=np.array([0.0]),
        n_samples_seen=np.array([10]),
        feature_names=np.array(["sensor_1"]),
    )
    with pytest.raises(ValueError, match="strictly positive"):
        sa.restore_standard_scaler(bad_scaler, ["sensor_1"])
