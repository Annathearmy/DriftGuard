"""Automated tests for scripts/evaluate_autoencoder.py (Module 4.4)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

torch = pytest.importorskip("torch")
pytest.importorskip("sklearn")

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import evaluate_autoencoder as ea  # noqa: E402


def _make_eval_fixture(base_dir: Path, threshold: float = 1.5) -> dict[str, Path]:
    base_dir.mkdir(parents=True, exist_ok=True)
    n_samples = 20
    time_index = np.arange(n_samples, dtype=int)
    # train: 0-4, cal: 5-9, pre_drift: 10-14, post_drift: 15-19
    splits = (
        ["training"] * 5
        + ["calibration"] * 5
        + ["pre_drift"] * 5
        + ["post_drift"] * 5
    )
    scores = np.array(
        [
            0.2, 0.3, 0.4, 0.5, 0.6,          # training
            0.3, 0.4, 0.5, 0.6, 1.5,          # calibration (exact equality test)
            0.2, 0.5, 1.5, 2.0, 3.0,          # pre_drift (1.5 -> 0, 2.0/3.0 -> 1)
            1.8, 2.2, 0.8, 4.0, 5.0,          # post_drift (0.8 -> 0, rest -> 1)
        ],
        dtype=float,
    )
    labels = np.array(
        [
            0, 0, 0, 0, 0,
            0, 0, 0, 0, 1,
            0, 0, 1, 0, 1,   # pre: TN=2, FP=1, FN=1, TP=1
            0, 0, 0, 0, 1,   # post: TN=1, FP=3, FN=0, TP=1
        ],
        dtype=int,
    )

    data_path = base_dir / "toy_seed_1.csv"
    pd.DataFrame(
        {
            "time_index": time_index,
            "sensor_1": np.zeros(n_samples),
            "anomaly_label": labels,
            "regime_id": np.where(time_index < 15, 0, 1),
        }
    ).to_csv(data_path, index=False)

    scores_path = base_dir / "toy_seed_1_reconstruction_scores.csv"
    pd.DataFrame(
        {
            "time_index": time_index,
            "reconstruction_error": scores,
            "split": splits,
        }
    ).to_csv(scores_path, index=False)

    threshold_path = base_dir / "toy_seed_1_threshold.json"
    threshold_path.write_text(json.dumps({"threshold": threshold}), encoding="utf-8")

    checkpoint_path = base_dir / "toy_seed_1_checkpoint.pt"
    torch.save(
        {
            "architecture": {"input_dim": 4, "hidden_dim": 8, "latent_dim": 2},
            "feature_names": ["sensor_1", "sensor_2", "sensor_3", "sensor_4"],
            "split_boundaries": {
                "train_start": 0,
                "train_end_inclusive": 4,
                "calibration_start": 5,
                "calibration_end_inclusive": 9,
                "pre_drift_eval_start": 10,
                "pre_drift_eval_end_inclusive": 14,
                "post_drift_eval_start": 15,
                "post_drift_eval_end_inclusive": 19,
                "drift_start": 15,
                "drift_end": 15,
            },
        },
        checkpoint_path,
    )

    return {
        "data": data_path,
        "scores": scores_path,
        "threshold": threshold_path,
        "checkpoint": checkpoint_path,
        "reports": base_dir / "reports",
    }


def test_loading_join_and_boundaries(tmp_path: Path) -> None:
    fx = _make_eval_fixture(tmp_path)
    threshold, _ = ea.load_threshold(fx["threshold"])
    assert threshold == pytest.approx(1.5)

    checkpoint = ea.load_checkpoint_metadata(fx["checkpoint"])
    merged = ea.load_and_join_data(
        fx["data"], fx["scores"], checkpoint["split_boundaries"], expected_n_samples=20
    )
    assert len(merged) == 20
    assert list(merged.columns) == ["time_index", "reconstruction_error", "split", "actual_label"]
    assert merged["time_index"].is_monotonic_increasing


def test_prediction_threshold_rule_and_label_invariance(tmp_path: Path) -> None:
    fx = _make_eval_fixture(tmp_path / "orig", threshold=1.5)
    # Exact boundary value 1.5 must predict 0 (<= threshold).
    preds = ea.apply_threshold_predictions(np.array([1.49, 1.5, 1.5001]), threshold=1.5)
    np.testing.assert_array_equal(preds, np.array([0, 0, 1]))

    res_orig = ea.run_evaluation_pipeline(
        fx["data"], fx["scores"], fx["threshold"], fx["checkpoint"], fx["reports"], expected_n_samples=20
    )
    assert list(res_orig["metrics_df"]["split"]) == ["pre_drift", "post_drift"]
    assert list(res_orig["predictions_df"].columns) == [
        "time_index",
        "reconstruction_error",
        "threshold",
        "predicted_label",
        "actual_label",
        "split",
    ]
    assert res_orig["eval_plot_path"].exists()
    assert res_orig["cm_plot_path"].exists()
    assert res_orig["summary_path"].exists()

    # Flip actual labels and regime IDs -> predictions & threshold must remain identical.
    flipped_data = tmp_path / "flipped.csv"
    df_flip = pd.read_csv(fx["data"])
    df_flip["anomaly_label"] = 1 - df_flip["anomaly_label"]
    df_flip["regime_id"] = 99
    df_flip.to_csv(flipped_data, index=False)

    res_flip = ea.run_evaluation_pipeline(
        flipped_data, fx["scores"], fx["threshold"], fx["checkpoint"], tmp_path / "r2", expected_n_samples=20
    )
    np.testing.assert_array_equal(
        res_orig["predictions_df"]["predicted_label"].to_numpy(),
        res_flip["predictions_df"]["predicted_label"].to_numpy(),
    )
    assert res_orig["threshold"] == res_flip["threshold"]


def test_metrics_and_average_precision_calculations(tmp_path: Path) -> None:
    fx = _make_eval_fixture(tmp_path, threshold=1.5)
    res = ea.run_evaluation_pipeline(
        fx["data"], fx["scores"], fx["threshold"], fx["checkpoint"], fx["reports"], expected_n_samples=20
    )
    pre = res["pre_metrics"]
    post = res["post_metrics"]

    assert (pre["tn"], pre["fp"], pre["fn"], pre["tp"]) == (2, 1, 1, 1)
    assert pre["precision"] == pytest.approx(0.5)
    assert pre["recall"] == pytest.approx(0.5)
    assert pre["f1_score"] == pytest.approx(0.5)
    assert pre["false_positive_rate"] == pytest.approx(1.0 / 3.0)
    assert pre["pct_normal_above_threshold"] == pytest.approx(100.0 / 3.0)
    assert pre["pct_anomalies_at_or_below_threshold"] == pytest.approx(50.0)
    assert pre["pct_anomalies_above_threshold"] == pytest.approx(50.0)

    expected_pre_ap = average_precision_score(
        np.array([0, 0, 1, 0, 1]), np.array([0.2, 0.5, 1.5, 2.0, 3.0])
    )
    assert pre["average_precision"] == pytest.approx(expected_pre_ap)

    assert (post["tn"], post["fp"], post["fn"], post["tp"]) == (1, 3, 0, 1)
    assert post["precision"] == pytest.approx(0.25)
    assert post["recall"] == pytest.approx(1.0)
    assert post["false_positive_rate"] == pytest.approx(0.75)


def test_undefined_metrics_handled_with_nan() -> None:
    df_all_zero = pd.DataFrame(
        {
            "time_index": [0, 1, 2, 3],
            "reconstruction_error": [0.1, 0.2, 0.3, 0.4],
            "predicted_label": [0, 0, 0, 0],
            "actual_label": [0, 0, 0, 0],
        }
    )
    m = ea.compute_window_metrics(df_all_zero, "pre_drift", threshold=1.0)
    assert math.isnan(m["precision"])
    assert math.isnan(m["recall"])
    assert math.isnan(m["f1_score"])
    assert math.isnan(m["average_precision"])
    assert math.isnan(m["pct_anomalies_at_or_below_threshold"])
    assert math.isnan(m["pct_anomalies_above_threshold"])
    assert m["false_positive_rate"] == 0.0
    assert m["pct_normal_above_threshold"] == 0.0


def test_invalid_inputs_and_join_errors(tmp_path: Path) -> None:
    fx = _make_eval_fixture(tmp_path)
    checkpoint = ea.load_checkpoint_metadata(fx["checkpoint"])

    with pytest.raises(FileNotFoundError):
        ea.load_threshold(tmp_path / "missing.json")

    bad_threshold = tmp_path / "bad_t.json"
    bad_threshold.write_text(json.dumps({"threshold": -0.5}), encoding="utf-8")
    with pytest.raises(ValueError, match="non-negative"):
        ea.load_threshold(bad_threshold)

    # Mismatched time_index must fail one-to-one validation.
    bad_scores = tmp_path / "bad_scores.csv"
    s_df = pd.read_csv(fx["scores"])
    s_df.loc[0, "time_index"] = 999
    s_df = s_df.sort_values("time_index")
    s_df.to_csv(bad_scores, index=False)
    with pytest.raises(ValueError, match="One-to-one join"):
        ea.load_and_join_data(fx["data"], bad_scores, checkpoint["split_boundaries"], expected_n_samples=20)

    # Duplicate time_index must fail.
    dup_scores = tmp_path / "dup_scores.csv"
    s_dup = pd.read_csv(fx["scores"])
    s_dup.loc[1, "time_index"] = 0
    s_dup.to_csv(dup_scores, index=False)
    with pytest.raises(ValueError, match="duplicate"):
        ea.load_and_join_data(fx["data"], dup_scores, checkpoint["split_boundaries"], expected_n_samples=20)

    # Negative score must fail.
    neg_scores = tmp_path / "neg_scores.csv"
    s_neg = pd.read_csv(fx["scores"])
    s_neg.loc[2, "reconstruction_error"] = -0.1
    s_neg.to_csv(neg_scores, index=False)
    with pytest.raises(ValueError, match="negative"):
        ea.load_and_join_data(fx["data"], neg_scores, checkpoint["split_boundaries"], expected_n_samples=20)
