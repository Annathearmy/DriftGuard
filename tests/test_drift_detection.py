"""Automated tests for scripts/run_drift_detection.py (Module 5.1)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("river")
pytest.importorskip("sklearn")

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_drift_detection as rdd  # noqa: E402


def _make_drift_fixture(base_dir: Path, n_samples: int = 800, drift_start: int = 400, seed: int = 17) -> dict[str, Path]:
    base_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    X = rng.normal(loc=0.0, scale=0.5, size=(n_samples, 4))
    X[drift_start:] += np.array([2.5, -2.5, 3.0, -3.0])

    labels = np.zeros(n_samples, dtype=int)
    labels[[50, 200, 500]] = 1
    regimes = np.where(np.arange(n_samples) < drift_start, 0, 1)

    csv_path = base_dir / "toy_seed_17.csv"
    meta_path = base_dir / "toy_seed_17_metadata.json"
    scaler_path = base_dir / "toy_seed_17_scaler.npz"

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

    train_X = X[:300]
    np.savez(
        scaler_path,
        mean=train_X.mean(axis=0),
        scale=train_X.std(axis=0),
        var=train_X.var(axis=0),
        n_samples_seen=np.array([len(train_X)], dtype=np.int64),
        feature_names=np.array(["sensor_1", "sensor_2", "sensor_3", "sensor_4"]),
    )

    return {
        "csv": csv_path,
        "meta": meta_path,
        "scaler": scaler_path,
        "artifacts": base_dir / "artifacts",
        "reports": base_dir / "reports",
    }


def test_bounded_arctan_transformation() -> None:
    z = np.array([-1e6, -1.0, 0.0, 1.0, 1e6])
    u = rdd.bounded_arctan_transform(z)
    assert np.all((u >= 0.0) & (u <= 1.0))
    assert u[1] == pytest.approx(0.25)
    assert u[2] == pytest.approx(0.5)
    assert u[3] == pytest.approx(0.75)
    assert u[0] < u[1] < u[2] < u[3] < u[4]

    with pytest.raises(ValueError, match="NaN or infinite"):
        rdd.bounded_arctan_transform(np.array([0.0, np.nan]))


def test_independent_detector_instances_per_sensor() -> None:
    sensors = ["sensor_1", "sensor_2", "sensor_3", "sensor_4"]
    adwin_map = rdd.create_adwin_detectors(sensors, delta=0.002)
    ph_map = rdd.create_page_hinkley_detectors(sensors, mode="both")

    assert len({id(d) for d in adwin_map.values()}) == 4
    assert len({id(d) for d in ph_map.values()}) == 4

    # Mutating one sensor detector must not mutate another sensor detector.
    adwin_map["sensor_1"].update(0.9)
    assert adwin_map["sensor_2"].estimation == 0.0


def test_system_level_aggregation_delay_and_false_alarms() -> None:
    sensors = ["sensor_1", "sensor_2", "sensor_3", "sensor_4"]
    events_df = pd.DataFrame(
        [
            {"detector": "ADWIN", "sensor": "sensor_2", "time_index": 120, "event_type": "drift_detected"},
            {"detector": "ADWIN", "sensor": "sensor_1", "time_index": 430, "event_type": "drift_detected"},
            {"detector": "ADWIN", "sensor": "sensor_3", "time_index": 450, "event_type": "drift_detected"},
            {"detector": "ADWIN", "sensor": "sensor_1", "time_index": 490, "event_type": "drift_detected"},
        ]
    )

    ev = rdd.evaluate_detector_events(events_df, "ADWIN", sensors, drift_start=400)
    assert ev["total_events"] == 4
    assert ev["pre_drift_false_alarms"] == 1
    assert ev["post_drift_detections"] == 3
    assert ev["first_system_detection"] == 120
    assert ev["first_post_drift_detection"] == 430
    assert ev["detection_delay"] == 30
    assert ev["drift_missed"] is False
    assert ev["sensors_detecting_drift"] == "sensor_1,sensor_3"
    assert ev["per_sensor"]["sensor_2"]["pre_drift_false_alarms"] == 1
    assert ev["per_sensor"]["sensor_4"]["total_events"] == 0

    # Missed drift case.
    missed_ev = rdd.evaluate_detector_events(events_df, "PageHinkley", sensors, drift_start=400)
    assert missed_ev["total_events"] == 0
    assert missed_ev["drift_missed"] is True
    assert missed_ev["detection_delay"] is None
    assert missed_ev["first_post_drift_detection"] is None
    assert missed_ev["sensors_detecting_drift"] == "none"


def test_pipeline_outputs_sequential_integrity_and_label_invariance(tmp_path: Path) -> None:
    fx = _make_drift_fixture(tmp_path / "orig")
    res_orig = rdd.run_drift_detection_pipeline(
        fx["csv"], fx["meta"], fx["scaler"], fx["artifacts"], fx["reports"]
    )

    for key in ("config_path", "events_csv_path", "summary_csv_path", "plot_path", "report_path"):
        assert res_orig[key].exists(), f"Missing output: {key}"

    events_df = pd.read_csv(res_orig["events_csv_path"])
    assert list(events_df.columns) == ["detector", "sensor", "time_index", "event_type"]
    if not events_df.empty:
        assert events_df["time_index"].is_monotonic_increasing

    # Flip anomaly_label and regime_id everywhere -> bounded signals & events must match exactly.
    flipped_csv = tmp_path / "flipped.csv"
    df_flip = pd.read_csv(fx["csv"])
    df_flip["anomaly_label"] = 1 - df_flip["anomaly_label"]
    df_flip["regime_id"] = 99
    df_flip.to_csv(flipped_csv, index=False)

    res_flip = rdd.run_drift_detection_pipeline(
        flipped_csv, fx["meta"], fx["scaler"], tmp_path / "fa", tmp_path / "fr"
    )
    np.testing.assert_array_equal(res_orig["bounded_signals"], res_flip["bounded_signals"])
    pd.testing.assert_frame_equal(res_orig["events_df"], res_flip["events_df"])


def test_invalid_inputs_and_shared_detector_rejection(tmp_path: Path) -> None:
    fx = _make_drift_fixture(tmp_path)

    with pytest.raises(FileNotFoundError):
        rdd.run_drift_detection_pipeline(
            tmp_path / "missing.csv", fx["meta"], fx["scaler"], fx["artifacts"], fx["reports"]
        )
    with pytest.raises(FileNotFoundError):
        rdd.run_drift_detection_pipeline(
            fx["csv"], fx["meta"], tmp_path / "missing.npz", fx["artifacts"], fx["reports"]
        )

    # Sharing one detector instance across sensors must be rejected.
    shared = rdd.create_adwin_detectors(["s1"])["s1"]
    with pytest.raises(ValueError, match="distinct detector instance"):
        rdd.run_streaming_detector(
            "ADWIN",
            {"s1": shared, "s2": shared},
            np.full((10, 2), 0.5),
            np.arange(10),
            ["s1", "s2"],
        )
