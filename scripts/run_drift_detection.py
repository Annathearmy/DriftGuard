"""Module 5.1: Streaming statistical drift detection with River's ADWIN and Page-Hinkley.

Streaming integrity notice:
    - Sensor features are transformed using the existing pre-fitted training
      ``StandardScaler`` (0-1199) without refitting, then mapped into the
      bounded interval (0, 1) via ``u = 0.5 + arctan(z) / pi``.
    - Four independent detector instances per algorithm (one per sensor)
      process observations strictly sequentially in chronological order.
    - ``anomaly_label`` and ``regime_id`` are never passed to detectors, and
      anomalies are never filtered out.
    - Ground-truth ``drift_events`` metadata is read *only after* streaming
      detection finishes, solely for retrospective evaluation and plotting.
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import river
import sklearn
from matplotlib.lines import Line2D
from river.drift import ADWIN, PageHinkley

_SCRIPTS_DIR = Path(__file__).resolve().parent
_SRC_DIR = _SCRIPTS_DIR.parent / "src"
for _path in (str(_SCRIPTS_DIR), str(_SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from score_autoencoder import (  # noqa: E402
    load_stream_csv,
    restore_standard_scaler,
    select_sensor_features,
)
from train_autoencoder import (  # noqa: E402
    load_drift_metadata,
    resolve_metadata_path,
)

DEFAULT_INPUT = Path("data/synthetic/abrupt_seed_42.csv")
DEFAULT_SCALER = Path("artifacts/autoencoder/abrupt_seed_42_scaler.npz")
DEFAULT_ARTIFACTS_DIR = Path("artifacts/drift_detection")
DEFAULT_REPORTS_DIR = Path("reports/drift_detection")

ADWIN_DELTA = 0.002
PAGE_HINKLEY_MODE = "both"
EVENT_COLUMNS = ["detector", "sensor", "time_index", "event_type"]
DETECTOR_NAMES = ("ADWIN", "PageHinkley")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Path to synthetic stream CSV (default: %(default)s).",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=None,
        help="Optional metadata JSON path. Defaults to <input_stem>_metadata.json next to CSV.",
    )
    parser.add_argument(
        "--scaler",
        type=Path,
        default=DEFAULT_SCALER,
        help="Path to existing fitted StandardScaler .npz (default: %(default)s).",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=DEFAULT_ARTIFACTS_DIR,
        help="Directory for detector configuration JSON (default: %(default)s).",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=DEFAULT_REPORTS_DIR,
        help="Directory for events CSV, summary CSV, plot, and report (default: %(default)s).",
    )
    return parser.parse_args(argv)


def bounded_arctan_transform(z: np.ndarray) -> np.ndarray:
    """Map standardized values z onto (0, 1) via u = 0.5 + arctan(z) / pi."""
    arr = np.asarray(z, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Standardized input contains NaN or infinite values.")
    u = 0.5 + np.arctan(arr) / np.pi
    if not np.all(np.isfinite(u)) or np.any(u < 0.0) or np.any(u > 1.0):
        raise ValueError("Bounded transformation produced values outside [0, 1].")
    return u


def get_detector_effective_params(detector: Any) -> dict[str, Any]:
    """Extract effective configuration parameters from a River detector instance."""
    if hasattr(detector, "_get_params"):
        params = detector._get_params()
        return {str(k): v for k, v in params.items()}

    sig = inspect.signature(detector.__class__.__init__)
    params = {}
    for name in sig.parameters:
        if name == "self":
            continue
        if hasattr(detector, name):
            params[name] = getattr(detector, name)
    return params


def create_adwin_detectors(
    sensor_names: list[str],
    delta: float = ADWIN_DELTA,
) -> dict[str, ADWIN]:
    """Create one independent ADWIN instance per sensor."""
    if not sensor_names:
        raise ValueError("sensor_names must be non-empty.")
    return {sensor: ADWIN(delta=delta) for sensor in sensor_names}


def create_page_hinkley_detectors(
    sensor_names: list[str],
    mode: str = PAGE_HINKLEY_MODE,
) -> dict[str, PageHinkley]:
    """Create one independent Page-Hinkley instance per sensor."""
    if not sensor_names:
        raise ValueError("sensor_names must be non-empty.")
    return {sensor: PageHinkley(mode=mode) for sensor in sensor_names}


def run_streaming_detector(
    detector_name: str,
    detectors: dict[str, Any],
    bounded_signals: np.ndarray,
    time_index: np.ndarray,
    sensor_names: list[str],
) -> list[dict[str, Any]]:
    """Process the stream sequentially with one independent detector per sensor."""
    if bounded_signals.ndim != 2:
        raise ValueError(
            f"bounded_signals must be 2D [n_samples, n_sensors]; got {bounded_signals.shape}."
        )
    n_samples, n_sensors = bounded_signals.shape
    if n_sensors != len(sensor_names):
        raise ValueError(
            f"Expected {len(sensor_names)} sensor columns; got {n_sensors}."
        )
    if time_index.shape != (n_samples,):
        raise ValueError(
            f"time_index shape {time_index.shape} does not match n_samples ({n_samples})."
        )
    if set(detectors.keys()) != set(sensor_names):
        raise ValueError("Detector keys must exactly match sensor_names.")
    if len({id(d) for d in detectors.values()}) != len(sensor_names):
        raise ValueError("Each sensor must have its own distinct detector instance.")

    events: list[dict[str, Any]] = []
    for row_idx in range(n_samples):
        t = int(time_index[row_idx])
        for col_idx, sensor in enumerate(sensor_names):
            detector = detectors[sensor]
            detector.update(float(bounded_signals[row_idx, col_idx]))
            if detector.drift_detected:
                events.append(
                    {
                        "detector": detector_name,
                        "sensor": sensor,
                        "time_index": t,
                        "event_type": "drift_detected",
                    }
                )
    return events


def evaluate_detector_events(
    events_df: pd.DataFrame,
    detector_name: str,
    sensor_names: list[str],
    drift_start: int,
) -> dict[str, Any]:
    """Post-hoc evaluation of system-level and sensor-level drift detections."""
    missing = set(EVENT_COLUMNS).difference(events_df.columns)
    if missing:
        raise ValueError(f"events_df missing required column(s): {', '.join(sorted(missing))}")

    det_events = events_df.loc[events_df["detector"] == detector_name].sort_values("time_index")
    pre_events = det_events.loc[det_events["time_index"] < drift_start]
    post_events = det_events.loc[det_events["time_index"] >= drift_start]

    total_events = int(len(det_events))
    pre_false_alarms = int(len(pre_events))
    post_detections = int(len(post_events))

    first_system_detection: int | None = (
        int(det_events["time_index"].iloc[0]) if total_events > 0 else None
    )
    first_post_drift_detection: int | None = (
        int(post_events["time_index"].iloc[0]) if post_detections > 0 else None
    )
    detection_delay: int | None = (
        first_post_drift_detection - drift_start
        if first_post_drift_detection is not None
        else None
    )
    drift_missed = first_post_drift_detection is None

    detecting_sensors = sorted(str(s) for s in post_events["sensor"].unique().tolist())

    per_sensor: dict[str, dict[str, Any]] = {}
    for sensor in sensor_names:
        s_all = det_events.loc[det_events["sensor"] == sensor]
        s_pre = s_all.loc[s_all["time_index"] < drift_start]
        s_post = s_all.loc[s_all["time_index"] >= drift_start]
        first_post = int(s_post["time_index"].iloc[0]) if not s_post.empty else None
        per_sensor[sensor] = {
            "total_events": int(len(s_all)),
            "pre_drift_false_alarms": int(len(s_pre)),
            "post_drift_detections": int(len(s_post)),
            "first_post_drift_detection": first_post,
            "detection_delay": (first_post - drift_start) if first_post is not None else None,
            "all_event_indices": [int(t) for t in s_all["time_index"].tolist()],
        }

    return {
        "detector": detector_name,
        "drift_start": int(drift_start),
        "total_events": total_events,
        "pre_drift_false_alarms": pre_false_alarms,
        "post_drift_detections": post_detections,
        "first_system_detection": first_system_detection,
        "first_post_drift_detection": first_post_drift_detection,
        "detection_delay": detection_delay,
        "drift_missed": bool(drift_missed),
        "n_sensors_detecting_drift": len(detecting_sensors),
        "sensors_detecting_drift": ",".join(detecting_sensors) if detecting_sensors else "none",
        "per_sensor": per_sensor,
    }


def plot_drift_detections(
    time_index: np.ndarray,
    bounded_signals: np.ndarray,
    sensor_names: list[str],
    events_df: pd.DataFrame,
    drift_start: int,
    output_path: Path,
) -> None:
    """Plot bounded sensor signals with ground-truth drift line and both detectors' alerts."""
    n_sensors = len(sensor_names)
    fig, axes = plt.subplots(
        nrows=n_sensors,
        ncols=1,
        sharex=True,
        figsize=(13.5, 2.55 * n_sensors + 1.4),
    )
    if n_sensors == 1:
        axes = [axes]

    x_min, x_max = float(time_index[0]), float(time_index[-1])
    adwin_events = events_df.loc[events_df["detector"] == "ADWIN"]
    ph_events = events_df.loc[events_df["detector"] == "PageHinkley"]

    # Map time_index -> positional index for marker y-placement.
    t_to_pos = {int(t): idx for idx, t in enumerate(time_index)}

    for col_idx, (ax, sensor) in enumerate(zip(axes, sensor_names, strict=True)):
        u = bounded_signals[:, col_idx]
        ax.plot(
            time_index,
            u,
            color="#5c6b73",
            linewidth=0.45,
            alpha=0.58,
            zorder=1,
        )
        ax.axvline(
            drift_start,
            color="#111111",
            linestyle="--",
            linewidth=1.45,
            zorder=2,
        )

        # ADWIN detections: blue upward triangles along the sensor curve + faint vertical ticks.
        s_adwin = adwin_events.loc[adwin_events["sensor"] == sensor, "time_index"].to_numpy(dtype=int)
        if s_adwin.size > 0:
            for t_ev in s_adwin:
                ax.axvline(t_ev, color="#1f77b4", linestyle=":", linewidth=0.95, alpha=0.65, zorder=2)
            y_adwin = [u[t_to_pos[int(t_ev)]] for t_ev in s_adwin]
            ax.scatter(
                s_adwin,
                y_adwin,
                color="#1f77b4",
                marker="^",
                s=52,
                edgecolors="#0b3c5d",
                linewidths=0.6,
                zorder=4,
            )

        # Page-Hinkley detections: orange diamonds along the sensor curve + faint vertical ticks.
        s_ph = ph_events.loc[ph_events["sensor"] == sensor, "time_index"].to_numpy(dtype=int)
        if s_ph.size > 0:
            for t_ev in s_ph:
                ax.axvline(t_ev, color="#e67e22", linestyle="-.", linewidth=0.95, alpha=0.65, zorder=2)
            y_ph = [u[t_to_pos[int(t_ev)]] for t_ev in s_ph]
            ax.scatter(
                s_ph,
                y_ph,
                color="#e67e22",
                marker="D",
                s=46,
                edgecolors="#7e3f05",
                linewidths=0.6,
                zorder=5,
            )

        ax.set_ylabel(f"{sensor}\n(bounded u)", fontsize=9.5)
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlim(x_min, x_max)
        ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)

    axes[-1].set_xlabel("Time index (chronological observation)", fontsize=10.5)

    legend_handles = [
        Line2D([0], [0], color="#5c6b73", linewidth=1.2, alpha=0.8, label="Bounded signal u = 0.5 + arctan(z)/π"),
        Line2D([0], [0], color="#111111", linestyle="--", linewidth=1.45, label=f"Actual drift boundary (t = {drift_start})"),
        Line2D([0], [0], color="#1f77b4", marker="^", linestyle=":", markersize=7.5, markeredgecolor="#0b3c5d", label="ADWIN detection"),
        Line2D([0], [0], color="#e67e22", marker="D", linestyle="-.", markersize=6.8, markeredgecolor="#7e3f05", label="Page-Hinkley detection"),
    ]
    fig.suptitle(
        "Streaming Statistical Drift Detection — ADWIN vs. Page-Hinkley (Abrupt Drift, seed=42)",
        fontsize=12.8,
        fontweight="bold",
        y=0.985,
    )
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.948),
        ncol=4,
        fontsize=8.8,
        frameon=True,
        framealpha=0.94,
    )

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.91))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _fmt_opt(val: int | None) -> str:
    return str(val) if val is not None else "None"


def build_drift_report(
    csv_path: Path,
    metadata_path: Path,
    scaler_path: Path,
    config_path: Path,
    events_csv_path: Path,
    summary_csv_path: Path,
    plot_path: Path,
    sensor_names: list[str],
    drift_start: int,
    adwin_params: dict[str, Any],
    ph_params: dict[str, Any],
    evaluations: list[dict[str, Any]],
) -> str:
    """Create a concise Markdown report distinguishing measured results from interpretation."""
    adwin_eval = next(e for e in evaluations if e["detector"] == "ADWIN")
    ph_eval = next(e for e in evaluations if e["detector"] == "PageHinkley")

    lines = [
        f"# Statistical Drift Detection Report: `{csv_path.name}`",
        "",
        "> **Streaming Integrity Notice:** All observations (`0–5999`) were processed strictly "
        "in chronological order using four independent detector instances per algorithm (one per "
        "sensor). `anomaly_label` and `regime_id` were never used, anomalies were not removed, "
        "and ground-truth drift metadata (`t = "
        f"{drift_start}`) was read **only after** detection finished for retrospective evaluation.",
        "",
        "## 1. Preprocessing & Bounded Signal Transformation",
        "",
        f"- **Input CSV:** `{csv_path.as_posix()}` (read-only)",
        f"- **Pre-fitted scaler:** `{scaler_path.as_posix()}` (fitted on `0–1199`, restored without refitting)",
        f"- **Sensors ({len(sensor_names)}):** {', '.join(f'`{s}`' for s in sensor_names)}",
        "- **Transformation:** `u = 0.5 + arctan(z) / pi`, where `z` is the standardized sensor value.",
        "- **Properties & limitations:** Maps all finite values smoothly into `(0, 1)` while "
        "preserving order and sign symmetry around `u = 0.5` (`z = 0`). Prevents extreme point "
        "anomalies from unboundedly dominating drift statistics, **but** compresses large shifts "
        "in the tails (e.g., `z = 5` and `z = 10` lie close together near `1.0`) and introduces a "
        "nonlinear scale. Both detectors monitor each sensor marginally (univariate means), so "
        "they cannot directly detect pure correlation/covariance changes whose per-sensor means "
        "stay constant.",
        "",
        "## 2. Detector Configurations (Effective Installed Defaults)",
        "",
        f"- **River version:** `{river.__version__}`",
        f"- **ADWIN (×{len(sensor_names)} independent instances):** `{json.dumps(adwin_params)}`",
        f"- **Page-Hinkley (×{len(sensor_names)} independent instances):** `{json.dumps(ph_params)}`",
        f"- **Config artifact:** `{config_path.as_posix()}`",
        "",
        "## 3. System-Level Retrospective Evaluation (Measured, Drift at `t = "
        f"{drift_start}`)",
        "",
        "| Detector | Total Events | Pre-drift False Alarms | Post-drift Detections | First System Alert | First Post-drift Alert | Detection Delay (obs) | Drift Missed? | Sensors Detecting Drift |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |",
    ]

    for ev in evaluations:
        lines.append(
            f"| `{ev['detector']}` | {ev['total_events']} | {ev['pre_drift_false_alarms']} | "
            f"{ev['post_drift_detections']} | {_fmt_opt(ev['first_system_detection'])} | "
            f"{_fmt_opt(ev['first_post_drift_detection'])} | {_fmt_opt(ev['detection_delay'])} | "
            f"{'Yes' if ev['drift_missed'] else 'No'} | {ev['sensors_detecting_drift']} |"
        )

    lines.extend(
        [
            "",
            "## 4. Sensor-Level Detection Breakdown (Measured)",
            "",
            "| Detector | Sensor | Total Events | Pre-drift False Alarms | Post-drift Detections | First Post-drift Alert | Delay (obs) | Event Indices |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
        ]
    )

    for ev in evaluations:
        for sensor in sensor_names:
            se = ev["per_sensor"][sensor]
            idx_list = ", ".join(str(t) for t in se["all_event_indices"]) if se["all_event_indices"] else "—"
            lines.append(
                f"| `{ev['detector']}` | `{sensor}` | {se['total_events']} | "
                f"{se['pre_drift_false_alarms']} | {se['post_drift_detections']} | "
                f"{_fmt_opt(se['first_post_drift_detection'])} | "
                f"{_fmt_opt(se['detection_delay'])} | {idx_list} |"
            )

    lines.extend(
        [
            "",
            "## 5. Measurement vs. Interpretation",
            "",
            f"- **Measurement:** After drift at `t = {drift_start}`, ADWIN raised its first "
            f"system-level post-drift alert at `t = {_fmt_opt(adwin_eval['first_post_drift_detection'])}` "
            f"(delay = `{_fmt_opt(adwin_eval['detection_delay'])}` obs; "
            f"pre-drift false alarms = `{adwin_eval['pre_drift_false_alarms']}`), while "
            f"Page-Hinkley raised its first post-drift alert at "
            f"`t = {_fmt_opt(ph_eval['first_post_drift_detection'])}` "
            f"(delay = `{_fmt_opt(ph_eval['detection_delay'])}` obs; "
            f"pre-drift false alarms = `{ph_eval['pre_drift_false_alarms']}`).",
            "- **Interpretation:** Both detectors monitor *mean shifts* in the bounded signals. "
            "Because the abrupt shift moves all four sensors substantially away from `u = 0.5` "
            "(some upward, some downward), both algorithms are sensitive to the regime transition "
            "once enough post-drift observations accumulate to exceed their statistical stopping "
            "criteria. Any difference in delay and false alarms reflects the trade-off between "
            "ADWIN's adaptive window Hoeffding-bound test and Page-Hinkley's cumulative-sum "
            "change test with default `threshold=50.0`.",
            "",
            "## 6. Saved Artifacts",
            "",
            f"- Events CSV: `{events_csv_path.as_posix()}`",
            f"- Detection summary CSV: `{summary_csv_path.as_posix()}`",
            f"- Detection plot: `{plot_path.as_posix()}`",
            f"- Detector config JSON: `{config_path.as_posix()}`",
            "",
            "## 7. Environment",
            "",
            f"- Python executable: `{sys.executable}` ({sys.version.split()[0]})",
            f"- `river`: `{river.__version__}`, `scikit-learn`: `{sklearn.__version__}`, "
            f"`numpy`: `{np.__version__}`, `pandas`: `{pd.__version__}`",
            "",
        ]
    )
    return "\n".join(lines)


def run_drift_detection_pipeline(
    csv_path: Path,
    metadata_path: Path,
    scaler_path: Path,
    artifacts_dir: Path,
    reports_dir: Path,
) -> dict[str, Any]:
    """Execute Module 5.1 streaming drift detection and post-hoc evaluation."""
    # 1. Load data chronologically without labels or regime IDs influencing detection.
    df = load_stream_csv(csv_path)
    time_index = df["time_index"].to_numpy(dtype=np.int64)

    scaler_preview = np.load(scaler_path, allow_pickle=False)
    if "feature_names" not in scaler_preview.files:
        raise ValueError(f"Scaler archive is missing 'feature_names': {scaler_path}")
    feature_names = [str(name) for name in scaler_preview["feature_names"].tolist()]

    scaler = restore_standard_scaler(scaler_path, feature_names)
    X_features = select_sensor_features(df, feature_names)
    X_standardized = scaler.transform(X_features)
    bounded_signals = bounded_arctan_transform(X_standardized)

    # 2. Create 4 independent instances per detector family and capture effective configs.
    adwin_detectors = create_adwin_detectors(feature_names, delta=ADWIN_DELTA)
    ph_detectors = create_page_hinkley_detectors(feature_names, mode=PAGE_HINKLEY_MODE)

    adwin_params = get_detector_effective_params(next(iter(adwin_detectors.values())))
    ph_params = get_detector_effective_params(next(iter(ph_detectors.values())))

    # 3. Sequential streaming detection (NO metadata, NO labels, NO future lookahead).
    adwin_events = run_streaming_detector(
        "ADWIN", adwin_detectors, bounded_signals, time_index, feature_names
    )
    ph_events = run_streaming_detector(
        "PageHinkley", ph_detectors, bounded_signals, time_index, feature_names
    )

    all_events = adwin_events + ph_events
    events_df = pd.DataFrame(all_events, columns=EVENT_COLUMNS)
    if not events_df.empty:
        events_df = events_df.sort_values(["time_index", "detector", "sensor"]).reset_index(drop=True)

    # 4. Post-hoc evaluation: read drift boundary AFTER streaming finishes.
    _, drift_start, drift_end = load_drift_metadata(metadata_path)
    adwin_eval = evaluate_detector_events(events_df, "ADWIN", feature_names, drift_start)
    ph_eval = evaluate_detector_events(events_df, "PageHinkley", feature_names, drift_start)
    evaluations = [adwin_eval, ph_eval]

    summary_rows = [
        {
            "detector": ev["detector"],
            "drift_start": ev["drift_start"],
            "total_events": ev["total_events"],
            "pre_drift_false_alarms": ev["pre_drift_false_alarms"],
            "post_drift_detections": ev["post_drift_detections"],
            "first_system_detection": ev["first_system_detection"],
            "first_post_drift_detection": ev["first_post_drift_detection"],
            "detection_delay": ev["detection_delay"],
            "drift_missed": ev["drift_missed"],
            "n_sensors_detecting_drift": ev["n_sensors_detecting_drift"],
            "sensors_detecting_drift": ev["sensors_detecting_drift"],
        }
        for ev in evaluations
    ]
    summary_df = pd.DataFrame(summary_rows)

    stem = csv_path.stem
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    config_path = artifacts_dir / f"{stem}_detector_config.json"
    events_csv_path = reports_dir / f"{stem}_drift_events.csv"
    summary_csv_path = reports_dir / f"{stem}_detection_summary.csv"
    plot_path = reports_dir / f"{stem}_detection_plot.png"
    report_path = reports_dir / f"{stem}_drift_report.md"

    events_df.to_csv(events_csv_path, index=False)
    summary_df.to_csv(summary_csv_path, index=False)

    plot_drift_detections(
        time_index=time_index,
        bounded_signals=bounded_signals,
        sensor_names=feature_names,
        events_df=events_df,
        drift_start=drift_start,
        output_path=plot_path,
    )

    config_payload = {
        "input_csv": csv_path.as_posix(),
        "metadata_json": metadata_path.as_posix(),
        "scaler_path": scaler_path.as_posix(),
        "feature_names": feature_names,
        "transformation": "u = 0.5 + arctan(z) / pi",
        "transformation_range": "(0, 1)",
        "detectors": {
            "ADWIN": {
                "class": "river.drift.ADWIN",
                "n_instances": len(feature_names),
                "effective_params": adwin_params,
            },
            "PageHinkley": {
                "class": "river.drift.PageHinkley",
                "n_instances": len(feature_names),
                "effective_params": ph_params,
            },
        },
        "drift_boundary_post_hoc": {
            "start": drift_start,
            "end": drift_end,
        },
        "environment": {
            "python_executable": sys.executable,
            "python_version": sys.version.split()[0],
            "river_version": river.__version__,
            "sklearn_version": sklearn.__version__,
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
        },
        "integrity_note": (
            "anomaly_label and regime_id were never used. Anomalies were not removed. "
            "Metadata drift boundary was read strictly after streaming detection completed."
        ),
    }
    config_path.write_text(json.dumps(config_payload, indent=2), encoding="utf-8")

    report_text = build_drift_report(
        csv_path=csv_path,
        metadata_path=metadata_path,
        scaler_path=scaler_path,
        config_path=config_path,
        events_csv_path=events_csv_path,
        summary_csv_path=summary_csv_path,
        plot_path=plot_path,
        sensor_names=feature_names,
        drift_start=drift_start,
        adwin_params=adwin_params,
        ph_params=ph_params,
        evaluations=evaluations,
    )
    report_path.write_text(report_text, encoding="utf-8")

    return {
        "events_df": events_df,
        "summary_df": summary_df,
        "evaluations": evaluations,
        "bounded_signals": bounded_signals,
        "config_path": config_path,
        "events_csv_path": events_csv_path,
        "summary_csv_path": summary_csv_path,
        "plot_path": plot_path,
        "report_path": report_path,
    }


def main(argv: list[str] | None = None) -> int:
    """Entry point for CLI execution."""
    try:
        args = parse_args(argv)
        csv_path = args.input
        metadata_path = resolve_metadata_path(csv_path, args.metadata)

        result = run_drift_detection_pipeline(
            csv_path=csv_path,
            metadata_path=metadata_path,
            scaler_path=args.scaler,
            artifacts_dir=args.artifacts_dir,
            reports_dir=args.reports_dir,
        )

        print(f"Python executable: {sys.executable}")
        print(f"River version:     {river.__version__}")
        print()
        with pd.option_context("display.max_columns", None, "display.width", 200):
            print(result["summary_df"].to_string(index=False))
        print()
        print(f"Total events recorded: {len(result['events_df'])}")
        print(f"Saved config:          {result['config_path']}")
        print(f"Saved events CSV:      {result['events_csv_path']}")
        print(f"Saved summary CSV:     {result['summary_csv_path']}")
        print(f"Saved plot:            {result['plot_path']}")
        print(f"Saved report:          {result['report_path']}")
        return 0
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
