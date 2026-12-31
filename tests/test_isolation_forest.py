"""Automated tests for scripts/run_isolation_forest.py."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_isolation_forest as rif  # noqa: E402


def _make_synthetic_df(n_samples: int = 300, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    X = rng.normal(loc=0.0, scale=1.0, size=(n_samples, 4))
    # Inject a clear shift after index 200 and a few obvious outliers.
    if n_samples > 200:
        X[200:] += 4.0
    labels = np.zeros(n_samples, dtype=int)
    for idx in (20, 175, 220):
        if idx < n_samples:
            labels[idx] = 1
    for idx in (20, 175):
        if idx < n_samples:
            X[idx] += 10.0
    regimes = np.where(np.arange(n_samples) < 200, 0, 1)
    return pd.DataFrame(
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


def test_identify_sensor_columns_excludes_metadata_and_labels() -> None:
    df = _make_synthetic_df(50)
    assert rif.identify_sensor_columns(df) == [
        "sensor_1",
        "sensor_2",
        "sensor_3",
        "sensor_4",
    ]


def test_identify_sensor_columns_rejects_missing_or_non_numeric_features() -> None:
    only_meta = pd.DataFrame(
        {"time_index": [0, 1], "anomaly_label": [0, 0], "regime_id": [0, 0]}
    )
    with pytest.raises(ValueError, match="No sensor columns"):
        rif.identify_sensor_columns(only_meta)

    non_numeric = _make_synthetic_df(10)
    non_numeric["sensor_2"] = "bad"
    with pytest.raises(ValueError, match="numeric"):
        rif.identify_sensor_columns(non_numeric)

    with_nan = _make_synthetic_df(10)
    with_nan.loc[3, "sensor_1"] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        rif.identify_sensor_columns(with_nan)


def test_chronological_split_boundaries() -> None:
    df = _make_synthetic_df(300)
    split = rif.create_chronological_split(
        df=df,
        train_end_exclusive=150,
        drift_start=200,
        drift_end=200,
    )

    assert len(split.train_df) == 150
    assert int(split.train_df["time_index"].iloc[0]) == 0
    assert int(split.train_df["time_index"].iloc[-1]) == 149

    assert len(split.pre_drift_df) == 50
    assert int(split.pre_drift_df["time_index"].iloc[0]) == 150
    assert int(split.pre_drift_df["time_index"].iloc[-1]) == 199

    assert len(split.post_drift_df) == 100
    assert int(split.post_drift_df["time_index"].iloc[0]) == 200
    assert int(split.post_drift_df["time_index"].iloc[-1]) == 299


def test_chronological_split_rejects_invalid_boundaries() -> None:
    df = _make_synthetic_df(300)
    with pytest.raises(ValueError, match="strictly before drift_start"):
        rif.create_chronological_split(df, train_end_exclusive=200, drift_start=200, drift_end=200)
    with pytest.raises(ValueError, match="strictly before drift_start"):
        rif.create_chronological_split(df, train_end_exclusive=220, drift_start=200, drift_end=200)
    with pytest.raises(ValueError, match="positive"):
        rif.create_chronological_split(df, train_end_exclusive=0, drift_start=200, drift_end=200)
    with pytest.raises(ValueError, match="drift_start"):
        rif.create_chronological_split(df, train_end_exclusive=150, drift_start=350, drift_end=350)


def test_model_fitting_ignores_labels_and_rejects_forbidden_columns() -> None:
    df_a = _make_synthetic_df(250, seed=11)
    df_b = df_a.copy()
    # Flip labels and regime IDs completely in df_b; model output must be identical.
    df_b["anomaly_label"] = 1 - df_b["anomaly_label"]
    df_b["regime_id"] = 99

    sensors = rif.identify_sensor_columns(df_a)
    model_a = rif.fit_isolation_forest(df_a.iloc[:150][sensors], n_estimators=50, random_state=42)
    model_b = rif.fit_isolation_forest(df_b.iloc[:150][sensors], n_estimators=50, random_state=42)

    pred_a, score_a = rif.score_observations(model_a, df_a[sensors])
    pred_b, score_b = rif.score_observations(model_b, df_b[sensors])

    np.testing.assert_array_equal(pred_a, pred_b)
    np.testing.assert_allclose(score_a, score_b)

    with pytest.raises(ValueError, match="Non-sensor column"):
        rif.fit_isolation_forest(df_a.iloc[:150][[*sensors, "anomaly_label"]])
    with pytest.raises(ValueError, match="Non-sensor column"):
        rif.fit_isolation_forest(df_a.iloc[:150][[*sensors, "regime_id"]])
    with pytest.raises(ValueError, match="Non-sensor column"):
        rif.score_observations(model_a, df_a[[*sensors, "anomaly_label"]])


def test_prediction_conversion_and_score_threshold_convention() -> None:
    raw = np.array([1, -1, 1, -1, -1])
    converted = rif.convert_predictions(raw)
    np.testing.assert_array_equal(converted, np.array([0, 1, 0, 1, 1]))

    with pytest.raises(ValueError, match="Expected raw Isolation Forest predictions"):
        rif.convert_predictions(np.array([0, 1]))

    df = _make_synthetic_df(250, seed=5)
    sensors = rif.identify_sensor_columns(df)
    model = rif.fit_isolation_forest(df.iloc[:150][sensors], n_estimators=50, random_state=42)
    y_pred, scores = rif.score_observations(model, df[sensors])

    assert set(np.unique(y_pred)).issubset({0, 1})
    # decision_function(X) < 0  <=>  -decision_function(X) > 0.0  <=>  predicted anomaly (1)
    np.testing.assert_array_equal(y_pred, (scores > 0.0).astype(int))
    assert scores[20] > scores[0]  # Injected extreme outlier scores higher than a typical point.


def test_metric_calculations_and_undefined_cases() -> None:
    y_true = np.array([0, 0, 0, 0, 1, 1])
    y_pred = np.array([0, 0, 0, 1, 1, 0])
    scores = np.array([0.1, 0.2, 0.0, 0.7, 0.9, 0.4])

    metrics = rif.compute_evaluation_metrics(
        y_true=y_true,
        y_pred=y_pred,
        anomaly_scores=scores,
        split_name="pre_drift",
        start_index=0,
        end_index=5,
    )

    assert metrics["tn"] == 3
    assert metrics["fp"] == 1
    assert metrics["fn"] == 1
    assert metrics["tp"] == 1
    assert metrics["n_observations"] == 6
    assert metrics["n_actual_anomalies"] == 2
    assert metrics["n_predicted_anomalies"] == 2
    assert metrics["pred_anomalies_in_normal"] == 1
    assert metrics["pred_anomalies_in_actual_anomalies"] == 1
    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["f1_score"] == pytest.approx(0.5)
    assert metrics["false_positive_rate"] == pytest.approx(0.25)
    assert np.isfinite(metrics["average_precision"])

    # No predicted anomalies and no actual anomalies -> precision, recall, f1, average_precision undefined.
    all_zero = rif.compute_evaluation_metrics(
        y_true=np.zeros(4, dtype=int),
        y_pred=np.zeros(4, dtype=int),
        anomaly_scores=np.array([-0.3, -0.2, -0.1, -0.05]),
        split_name="empty_anom",
        start_index=0,
        end_index=3,
    )
    assert math.isnan(all_zero["precision"])
    assert math.isnan(all_zero["recall"])
    assert math.isnan(all_zero["f1_score"])
    assert math.isnan(all_zero["average_precision"])
    assert all_zero["false_positive_rate"] == 0.0


def test_load_stream_csv_validation(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.csv"
    with pytest.raises(FileNotFoundError):
        rif.load_stream_csv(missing)

    unsorted_path = tmp_path / "unsorted.csv"
    unsorted_path.write_text(
        "time_index,sensor_1,anomaly_label,regime_id\n"
        "1,0.1,0,0\n"
        "0,0.2,0,0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="strictly increasing"):
        rif.load_stream_csv(unsorted_path)

    bad_label_path = tmp_path / "bad_label.csv"
    bad_label_path.write_text(
        "time_index,sensor_1,anomaly_label,regime_id\n"
        "0,0.1,2,0\n"
        "1,0.2,0,0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="only 0 and 1"):
        rif.load_stream_csv(bad_label_path)

    with pytest.raises(ValueError, match="contamination"):
        rif.validate_model_params(n_estimators=100, contamination=0.8)
    with pytest.raises(ValueError, match="n_estimators"):
        rif.validate_model_params(n_estimators=0, contamination=0.01)
