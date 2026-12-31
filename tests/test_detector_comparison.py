"""Automated tests for scripts/compare_detectors.py (Module 4.5)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

torch = pytest.importorskip("torch")
pytest.importorskip("sklearn")

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import compare_detectors as cd  # noqa: E402
import train_autoencoder as ta  # noqa: E402


def _build_fixture(base_dir: Path, n_samples: int = 300, drift_start: int = 200, seed: int = 31) -> dict[str, Path]:
    base_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    X = rng.normal(loc=0.0, scale=1.0, size=(n_samples, 4))
    X[:, 2] = 0.75 * X[:, 0] + 0.25 * rng.normal(size=n_samples)
    X[:, 3] = -0.75 * X[:, 1] + 0.25 * rng.normal(size=n_samples)
    X[drift_start:] += np.array([2.0, -2.0, 2.5, -2.5])

    labels = np.zeros(n_samples, dtype=int)
    for idx in (12, 165, 185, 220, 260):
        labels[idx] = 1
        X[idx] += 8.0
    regimes = np.where(np.arange(n_samples) < drift_start, 0, 1)

    csv_path = base_dir / "toy_seed_31.csv"
    meta_path = base_dir / "toy_seed_31_metadata.json"
    pd.DataFrame(
        {
            "time_index": np.arange(n_samples, dtype=int),
            "sensor_1": X[:, 0],
            "sensor_2": X[:, 1],
            "sensor_3": X[:, 2],
            "sensor_4": X[:, 3],
            "anomaly_label": labels,
            "regime_id": regimes,
        }
    ).to_csv(csv_path, index=False)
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

    train_res = ta.run_training_pipeline(
        csv_path=csv_path,
        metadata_path=meta_path,
        artifacts_dir=base_dir / "ae_artifacts",
        reports_dir=base_dir / "ae_reports",
        train_end=120,
        calibration_end=150,
        epochs=6,
        batch_size=32,
        learning_rate=0.005,
        seed=42,
    )
    return {
        "csv": csv_path,
        "meta": meta_path,
        "ae_checkpoint": train_res["checkpoint_path"],
        "scaler": train_res["scaler_path"],
        "artifacts": base_dir / "cmp_artifacts",
        "reports": base_dir / "cmp_reports",
    }


def test_full_comparison_pipeline_outputs_and_schema(tmp_path: Path) -> None:
    fx = _build_fixture(tmp_path)
    res = cd.run_comparison_pipeline(
        csv_path=fx["csv"],
        metadata_path=fx["meta"],
        ae_checkpoint_path=fx["ae_checkpoint"],
        scaler_path=fx["scaler"],
        artifacts_dir=fx["artifacts"],
        reports_dir=fx["reports"],
    )

    for key in (
        "if_checkpoint_path",
        "thresholds_path",
        "metrics_csv_path",
        "predictions_csv_path",
        "metric_plot_path",
        "score_plot_path",
        "cm_plot_path",
        "summary_path",
    ):
        assert res[key].exists(), f"Missing artifact: {key}"

    preds_df = pd.read_csv(res["predictions_csv_path"])
    assert list(preds_df.columns) == [
        "time_index",
        "split",
        "actual_label",
        "isolation_forest_score",
        "isolation_forest_threshold",
        "isolation_forest_prediction",
        "autoencoder_score",
        "autoencoder_threshold",
        "autoencoder_prediction",
    ]
    assert len(preds_df) == 300
    assert int((preds_df["split"] == "training").sum()) == 120
    assert int((preds_df["split"] == "calibration").sum()) == 30
    assert int((preds_df["split"] == "pre_drift").sum()) == 50
    assert int((preds_df["split"] == "post_drift").sum()) == 100

    # Verify both thresholds match p99 linear quantile on calibration window exclusively.
    cal = preds_df.loc[preds_df["split"] == "calibration"]
    assert res["if_threshold"] == pytest.approx(
        float(np.quantile(cal["isolation_forest_score"], 0.99, method="linear"))
    )
    assert res["ae_threshold"] == pytest.approx(
        float(np.quantile(cal["autoencoder_score"], 0.99, method="linear"))
    )

    # Verify Average Precision matches sklearn directly on continuous scores.
    metrics_df = pd.read_csv(res["metrics_csv_path"])
    assert len(metrics_df) == 4
    for model_key, score_col in (
        ("isolation_forest", "isolation_forest_score"),
        ("autoencoder", "autoencoder_score"),
    ):
        for split_name in ("pre_drift", "post_drift"):
            sub = preds_df.loc[preds_df["split"] == split_name]
            expected_ap = average_precision_score(sub["actual_label"], sub[score_col])
            actual_ap = metrics_df.loc[
                (metrics_df["model"] == model_key) & (metrics_df["split"] == split_name),
                "average_precision",
            ].iloc[0]
            assert actual_ap == pytest.approx(expected_ap)

    # Verify saved IF checkpoint reloads cleanly.
    if_bundle = joblib.load(res["if_checkpoint_path"])
    assert "model" in if_bundle
    assert if_bundle["feature_names"] == ["sensor_1", "sensor_2", "sensor_3", "sensor_4"]


def test_scores_and_predictions_are_invariant_to_labels_and_reproducible(tmp_path: Path) -> None:
    fx = _build_fixture(tmp_path / "orig")
    res_1 = cd.run_comparison_pipeline(
        fx["csv"], fx["meta"], fx["ae_checkpoint"], fx["scaler"], tmp_path / "a1", tmp_path / "r1"
    )
    res_2 = cd.run_comparison_pipeline(
        fx["csv"], fx["meta"], fx["ae_checkpoint"], fx["scaler"], tmp_path / "a2", tmp_path / "r2"
    )

    # Reproducibility check.
    pd.testing.assert_frame_equal(res_1["predictions_df"], res_2["predictions_df"])
    assert res_1["if_threshold"] == res_2["if_threshold"]
    assert res_1["ae_threshold"] == res_2["ae_threshold"]

    # Flip anomaly_label and regime_id completely -> scores, thresholds, predictions unchanged.
    flipped_csv = tmp_path / "flipped.csv"
    df_flip = pd.read_csv(fx["csv"])
    df_flip["anomaly_label"] = 1 - df_flip["anomaly_label"]
    df_flip["regime_id"] = 77
    df_flip.to_csv(flipped_csv, index=False)

    res_flip = cd.run_comparison_pipeline(
        flipped_csv, fx["meta"], fx["ae_checkpoint"], fx["scaler"], tmp_path / "af", tmp_path / "rf"
    )
    for col in (
        "isolation_forest_score",
        "isolation_forest_threshold",
        "isolation_forest_prediction",
        "autoencoder_score",
        "autoencoder_threshold",
        "autoencoder_prediction",
    ):
        np.testing.assert_allclose(res_1["predictions_df"][col], res_flip["predictions_df"][col])


def test_if_trained_only_on_training_window_and_scaler_not_refitted(tmp_path: Path) -> None:
    fx_a = _build_fixture(tmp_path / "a", seed=41)
    res_a = cd.run_comparison_pipeline(
        fx_a["csv"], fx_a["meta"], fx_a["ae_checkpoint"], fx_a["scaler"], tmp_path / "aa", tmp_path / "ra"
    )

    # Alter post-drift sensor values wildly; IF model trained on 0-1199 must be identical
    # and produce identical scores on rows 0-199.
    altered_csv = tmp_path / "altered.csv"
    df_alt = pd.read_csv(fx_a["csv"])
    df_alt.loc[df_alt["time_index"] >= 200, "sensor_1"] += 500.0
    df_alt.to_csv(altered_csv, index=False)

    res_b = cd.run_comparison_pipeline(
        altered_csv, fx_a["meta"], fx_a["ae_checkpoint"], fx_a["scaler"], tmp_path / "ab", tmp_path / "rb"
    )
    np.testing.assert_allclose(
        res_a["predictions_df"]["isolation_forest_score"].iloc[:200],
        res_b["predictions_df"]["isolation_forest_score"].iloc[:200],
    )
    np.testing.assert_allclose(
        res_a["predictions_df"]["autoencoder_score"].iloc[:200],
        res_b["predictions_df"]["autoencoder_score"].iloc[:200],
    )
    assert res_a["if_threshold"] == res_b["if_threshold"]
    assert res_a["ae_threshold"] == res_b["ae_threshold"]


def test_invalid_inputs_and_drift_boundary_mismatch(tmp_path: Path) -> None:
    fx = _build_fixture(tmp_path)
    meta = json.loads(fx["meta"].read_text(encoding="utf-8"))
    ckpt = torch.load(fx["ae_checkpoint"], weights_only=True)

    with pytest.raises(ValueError, match="does not match checkpoint"):
        cd.validate_drift_boundary(meta, drift_start=999, split_boundaries=ckpt["split_boundaries"])

    bad_csv = tmp_path / "bad.csv"
    df_bad = pd.read_csv(fx["csv"])
    df_bad.loc[0, "anomaly_label"] = 3
    df_bad.to_csv(bad_csv, index=False)
    with pytest.raises(ValueError, match="only 0 and 1"):
        cd.run_comparison_pipeline(
            bad_csv, fx["meta"], fx["ae_checkpoint"], fx["scaler"], tmp_path / "ba", tmp_path / "br"
        )

    with pytest.raises(FileNotFoundError):
        cd.run_comparison_pipeline(
            tmp_path / "missing.csv", fx["meta"], fx["ae_checkpoint"], fx["scaler"], tmp_path / "ma", tmp_path / "mr"
        )
