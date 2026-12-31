"""Module 3: Static Isolation Forest baseline for anomaly detection under concept drift.

Research integrity notice:
    - Sensor features are automatically selected after excluding ``time_index``,
      ``anomaly_label``, and ``regime_id``.
    - The Isolation Forest is fitted strictly on the initial training window
      without labels, without removing synthetic anomalies from training, and
      without any post-drift updates.
    - Ground-truth ``anomaly_label`` is used exclusively for offline evaluation
      and visual overlay, never for training, thresholding, or adaptation.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, confusion_matrix

DEFAULT_INPUT = Path("data/synthetic/abrupt_seed_42.csv")
DEFAULT_OUTPUT_DIR = Path("reports/isolation_forest")
DEFAULT_TRAIN_END = 1500
NON_SENSOR_COLUMNS = frozenset({"time_index", "anomaly_label", "regime_id"})

DEFAULT_N_ESTIMATORS = 300
DEFAULT_CONTAMINATION = 0.01
DEFAULT_RANDOM_STATE = 42
DECISION_THRESHOLD = 0.0  # Because anomaly_score = -model.decision_function(X)


@dataclass(frozen=True)
class ChronologicalSplit:
    """Contiguous chronological train / pre-drift / post-drift splits."""

    train_df: pd.DataFrame
    pre_drift_df: pd.DataFrame
    post_drift_df: pd.DataFrame
    train_start: int
    train_end_exclusive: int
    drift_start: int
    drift_end: int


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
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for figure, metrics CSV, and summary Markdown (default: %(default)s).",
    )
    parser.add_argument(
        "--train-end",
        type=int,
        default=DEFAULT_TRAIN_END,
        help="Exclusive upper bound on time_index for training window (default: %(default)s).",
    )
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=DEFAULT_N_ESTIMATORS,
        help="Number of trees in Isolation Forest (default: %(default)s).",
    )
    parser.add_argument(
        "--contamination",
        type=float,
        default=DEFAULT_CONTAMINATION,
        help="Expected anomaly proportion parameter for Isolation Forest (default: %(default)s).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=DEFAULT_RANDOM_STATE,
        help="Random seed for Isolation Forest (default: %(default)s).",
    )
    return parser.parse_args(argv)


def resolve_metadata_path(csv_path: Path, explicit_metadata: Path | None) -> Path:
    """Return metadata JSON path corresponding to the input CSV."""
    if explicit_metadata is not None:
        return explicit_metadata
    return csv_path.with_name(f"{csv_path.stem}_metadata.json")


def load_stream_csv(csv_path: Path) -> pd.DataFrame:
    """Load the synthetic CSV in read-only mode and validate schema and ordering."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Input CSV file not found: {csv_path}")
    if not csv_path.is_file():
        raise ValueError(f"Input path is not a file: {csv_path}")

    try:
        df = pd.read_csv(csv_path)
    except Exception as exc:
        raise ValueError(f"Failed to read CSV '{csv_path}': {exc}") from exc

    if df.empty:
        raise ValueError(f"Input CSV is empty: {csv_path}")

    required_columns = {"time_index", "anomaly_label", "regime_id"}
    missing = required_columns.difference(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required column(s): {', '.join(sorted(missing))}")

    if df["time_index"].isna().any():
        raise ValueError("Column 'time_index' contains missing values.")
    if not pd.api.types.is_integer_dtype(df["time_index"]):
        raise ValueError("Column 'time_index' must contain integer indices.")
    if not (df["time_index"].is_monotonic_increasing and df["time_index"].is_unique):
        raise ValueError(
            "Column 'time_index' must be strictly increasing to preserve chronological ordering."
        )

    if df["anomaly_label"].isna().any():
        raise ValueError("Column 'anomaly_label' contains missing values.")
    if not pd.api.types.is_numeric_dtype(df["anomaly_label"]):
        raise ValueError("Column 'anomaly_label' must be numeric (binary 0/1).")
    unique_labels = set(df["anomaly_label"].unique())
    if not unique_labels.issubset({0, 1}):
        raise ValueError(
            f"Column 'anomaly_label' must contain only 0 and 1; found {sorted(unique_labels)}."
        )

    return df


def identify_sensor_columns(df: pd.DataFrame) -> list[str]:
    """Identify numeric sensor feature columns, excluding index and ground-truth columns."""
    sensor_columns = [col for col in df.columns if col not in NON_SENSOR_COLUMNS]
    if not sensor_columns:
        raise ValueError(
            f"No sensor columns found after excluding {sorted(NON_SENSOR_COLUMNS)}."
        )

    non_numeric = [col for col in sensor_columns if not pd.api.types.is_numeric_dtype(df[col])]
    if non_numeric:
        raise ValueError(
            f"Sensor column(s) must be numeric; found non-numeric: {', '.join(non_numeric)}"
        )

    for col in sensor_columns:
        if not np.all(np.isfinite(df[col].to_numpy(dtype=float))):
            raise ValueError(f"Sensor column '{col}' contains NaN or infinite values.")

    return sensor_columns


def load_drift_metadata(metadata_path: Path) -> tuple[dict[str, Any], int, int]:
    """Load metadata JSON and extract the first chronological drift event boundary."""
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata JSON file not found: {metadata_path}")
    if not metadata_path.is_file():
        raise ValueError(f"Metadata path is not a file: {metadata_path}")

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in metadata file '{metadata_path}': {exc}") from exc

    if not isinstance(metadata, dict):
        raise ValueError(f"Metadata root must be a JSON object: {metadata_path}")

    drift_events = metadata.get("drift_events")
    if not isinstance(drift_events, list) or not drift_events:
        raise ValueError("Metadata JSON must contain a non-empty 'drift_events' list.")

    for idx, event in enumerate(drift_events):
        if not isinstance(event, dict) or "start" not in event or "end" not in event:
            raise ValueError(f"drift_events[{idx}] must be an object with 'start' and 'end'.")
        if int(event["end"]) < int(event["start"]):
            raise ValueError(f"drift_events[{idx}] has end < start.")

    ordered_events = sorted(drift_events, key=lambda e: (int(e["start"]), int(e["end"])))
    drift_start = int(ordered_events[0]["start"])
    drift_end = int(ordered_events[0]["end"])
    return metadata, drift_start, drift_end


def create_chronological_split(
    df: pd.DataFrame,
    train_end_exclusive: int,
    drift_start: int,
    drift_end: int,
) -> ChronologicalSplit:
    """Split the chronologically ordered stream into train, pre-drift, and post-drift windows."""
    if train_end_exclusive <= 0:
        raise ValueError(f"train_end must be positive; got {train_end_exclusive}.")

    t_min = int(df["time_index"].iloc[0])
    t_max = int(df["time_index"].iloc[-1])

    if train_end_exclusive <= t_min:
        raise ValueError(
            f"train_end ({train_end_exclusive}) must be greater than first time_index ({t_min})."
        )
    if drift_start <= t_min or drift_start > t_max:
        raise ValueError(
            f"drift_start ({drift_start}) must fall strictly inside ({t_min}, {t_max}]."
        )
    if train_end_exclusive >= drift_start:
        raise ValueError(
            f"train_end ({train_end_exclusive}) must be strictly before drift_start ({drift_start}) "
            "to leave a non-empty pre-drift evaluation window and prevent drift leakage."
        )

    train_df = df.loc[df["time_index"] < train_end_exclusive].copy()
    pre_drift_df = df.loc[
        (df["time_index"] >= train_end_exclusive) & (df["time_index"] < drift_start)
    ].copy()
    post_drift_df = df.loc[df["time_index"] >= drift_start].copy()

    if train_df.empty:
        raise ValueError("Training split is empty.")
    if pre_drift_df.empty:
        raise ValueError("Pre-drift evaluation split is empty.")
    if post_drift_df.empty:
        raise ValueError("Post-drift evaluation split is empty.")

    return ChronologicalSplit(
        train_df=train_df,
        pre_drift_df=pre_drift_df,
        post_drift_df=post_drift_df,
        train_start=int(train_df["time_index"].iloc[0]),
        train_end_exclusive=train_end_exclusive,
        drift_start=drift_start,
        drift_end=drift_end,
    )


def validate_model_params(n_estimators: int, contamination: float) -> None:
    """Validate Isolation Forest hyperparameters before fitting."""
    if n_estimators < 1:
        raise ValueError(f"n_estimators must be at least 1; got {n_estimators}.")
    if not (0.0 < contamination <= 0.5):
        raise ValueError(
            f"contamination must be in (0, 0.5]; got {contamination}."
        )


def fit_isolation_forest(
    X_train: pd.DataFrame,
    n_estimators: int = DEFAULT_N_ESTIMATORS,
    contamination: float = DEFAULT_CONTAMINATION,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> IsolationForest:
    """Fit an unsupervised Isolation Forest strictly on sensor features."""
    validate_model_params(n_estimators=n_estimators, contamination=contamination)
    if X_train.empty:
        raise ValueError("X_train must not be empty.")
    forbidden = NON_SENSOR_COLUMNS.intersection(X_train.columns)
    if forbidden:
        raise ValueError(
            f"Non-sensor column(s) must not be passed to model.fit(): {', '.join(sorted(forbidden))}"
        )

    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train)
    return model


def convert_predictions(raw_predictions: np.ndarray) -> np.ndarray:
    """Convert scikit-learn predictions (-1=anomaly, +1=normal) to (1=anomaly, 0=normal)."""
    unique_values = set(np.unique(raw_predictions).tolist())
    if not unique_values.issubset({-1, 1}):
        raise ValueError(
            f"Expected raw Isolation Forest predictions in {{-1, 1}}; got {sorted(unique_values)}."
        )
    return (raw_predictions == -1).astype(int)


def score_observations(
    model: IsolationForest,
    X: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute binary anomaly predictions and continuous anomaly scores (higher = more anomalous)."""
    forbidden = NON_SENSOR_COLUMNS.intersection(X.columns)
    if forbidden:
        raise ValueError(
            f"Non-sensor column(s) must not be passed to scoring: {', '.join(sorted(forbidden))}"
        )

    raw_predictions = model.predict(X)
    y_pred = convert_predictions(raw_predictions)
    anomaly_scores = -model.decision_function(X)
    return y_pred, anomaly_scores


def compute_evaluation_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    anomaly_scores: np.ndarray,
    split_name: str,
    start_index: int,
    end_index: int,
) -> dict[str, Any]:
    """Compute offline evaluation metrics for one evaluation window, handling undefined cases."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    scores_arr = np.asarray(anomaly_scores, dtype=float)

    if not (y_true_arr.shape == y_pred_arr.shape == scores_arr.shape):
        raise ValueError("y_true, y_pred, and anomaly_scores must have identical shapes.")
    if y_true_arr.size == 0:
        raise ValueError(f"Evaluation window '{split_name}' is empty.")

    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1]).ravel())
    n_obs = int(y_true_arr.size)
    n_actual_anomalies = tp + fn
    n_actual_normal = tn + fp
    n_predicted_anomalies = tp + fp

    precision = float(tp / n_predicted_anomalies) if n_predicted_anomalies > 0 else float("nan")
    recall = float(tp / n_actual_anomalies) if n_actual_anomalies > 0 else float("nan")
    if n_actual_anomalies == 0 and n_predicted_anomalies == 0:
        f1_score = float("nan")
    elif tp == 0:
        f1_score = 0.0
    else:
        f1_score = float((2.0 * tp) / (2.0 * tp + fp + fn))

    fpr = float(fp / n_actual_normal) if n_actual_normal > 0 else float("nan")
    average_precision = (
        float(average_precision_score(y_true_arr, scores_arr))
        if len(np.unique(y_true_arr)) == 2
        else float("nan")
    )

    return {
        "split": split_name,
        "start_index": int(start_index),
        "end_index": int(end_index),
        "n_observations": n_obs,
        "n_actual_anomalies": n_actual_anomalies,
        "n_actual_normal": n_actual_normal,
        "n_predicted_anomalies": n_predicted_anomalies,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "pred_anomalies_in_normal": fp,
        "pred_anomalies_in_actual_anomalies": tp,
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
        "false_positive_rate": fpr,
        "average_precision": average_precision,
    }


def _fmt_metric(value: float, decimals: int = 4) -> str:
    """Format floating-point metrics while labelling undefined NaN values clearly."""
    if not np.isfinite(value):
        return "N/A (undefined)"
    return f"{value:.{decimals}f}"


def plot_anomaly_scores(
    time_index: np.ndarray,
    anomaly_scores: np.ndarray,
    anomaly_labels: np.ndarray,
    split: ChronologicalSplit,
    metadata: dict[str, Any],
    output_path: Path,
) -> None:
    """Plot continuous anomaly scores, fitted threshold, drift boundary, and actual anomalies."""
    fig, ax = plt.subplots(figsize=(13.5, 5.6))

    x_min = float(time_index[0])
    x_max = float(time_index[-1])

    ax.axvspan(
        x_min,
        split.train_end_exclusive,
        color="#7f7f7f",
        alpha=0.10,
        linewidth=0,
        label=f"Training ({split.train_start}–{split.train_end_exclusive - 1})",
        zorder=0,
    )
    ax.axvspan(
        split.train_end_exclusive,
        split.drift_start,
        color="#4c78a8",
        alpha=0.12,
        linewidth=0,
        label=f"Pre-drift eval ({split.train_end_exclusive}–{split.drift_start - 1})",
        zorder=0,
    )
    ax.axvspan(
        split.drift_start,
        x_max,
        color="#f28e2b",
        alpha=0.12,
        linewidth=0,
        label=f"Post-drift eval ({split.drift_start}–{int(x_max)})",
        zorder=0,
    )

    ax.plot(
        time_index,
        anomaly_scores,
        color="#1f77b4",
        linewidth=0.65,
        alpha=0.82,
        label="Anomaly score (-decision_function)",
        zorder=2,
    )

    ax.axhline(
        DECISION_THRESHOLD,
        color="#222222",
        linestyle="--",
        linewidth=1.3,
        label="Fitted decision threshold (0.0)",
        zorder=3,
    )
    ax.axvline(
        split.train_end_exclusive,
        color="#555555",
        linestyle=":",
        linewidth=1.2,
        zorder=3,
    )
    ax.axvline(
        split.drift_start,
        color="#111111",
        linestyle="--",
        linewidth=1.5,
        label=f"Drift boundary (t = {split.drift_start})",
        zorder=4,
    )

    anomaly_mask = anomaly_labels == 1
    if np.any(anomaly_mask):
        ax.scatter(
            time_index[anomaly_mask],
            anomaly_scores[anomaly_mask],
            color="#d62728",
            marker="o",
            s=22,
            linewidths=0.4,
            edgecolors="#7a0d0d",
            alpha=0.9,
            label="Actual injected anomalies (overlay only)",
            zorder=5,
        )

    drift_type = str(metadata.get("drift_type", "unknown")).capitalize()
    seed = metadata.get("seed", "unknown")
    ax.set_title(
        f"Static Isolation Forest Anomaly Scores — {drift_type} Drift (seed={seed})",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Time index (chronological observation)", fontsize=10.5)
    ax.set_ylabel("Anomaly score\n(higher = more anomalous)", fontsize=10)
    ax.set_xlim(x_min, x_max)
    ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)
    ax.legend(
        loc="upper left",
        ncol=2,
        fontsize=8.3,
        frameon=True,
        framealpha=0.93,
    )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def build_summary_markdown(
    csv_path: Path,
    metadata_path: Path,
    figure_path: Path,
    metrics_path: Path,
    sensor_columns: list[str],
    split: ChronologicalSplit,
    model: IsolationForest,
    model_params: dict[str, Any],
    train_anomaly_count_diagnostic: int,
    pre_metrics: dict[str, Any],
    post_metrics: dict[str, Any],
) -> str:
    """Build a structured research summary separating measurements from interpretation."""
    pre_fpr = pre_metrics["false_positive_rate"]
    post_fpr = post_metrics["false_positive_rate"]
    if np.isfinite(pre_fpr) and np.isfinite(post_fpr):
        fpr_delta = post_fpr - pre_fpr
        fpr_ratio = f"{post_fpr / pre_fpr:.1f}×" if pre_fpr > 0 else "∞ (pre-drift FPR was 0.0)"
        alarm_statement = (
            f"Yes — false-positive rate increased from **{pre_fpr:.4f}** "
            f"({pre_metrics['fp']}/{pre_metrics['n_actual_normal']} normal obs) to "
            f"**{post_fpr:.4f}** ({post_metrics['fp']}/{post_metrics['n_actual_normal']} normal obs), "
            f"an increase of **+{fpr_delta:.4f}** ({fpr_ratio})."
            if fpr_delta > 0
            else f"No — false-positive rate changed from **{pre_fpr:.4f}** to **{post_fpr:.4f}** "
            f"(Δ = {fpr_delta:.4f})."
        )
    else:
        alarm_statement = "Cannot compare FPR directly because one evaluation window had no normal observations."

    pre_pred_normal_pct = (
        f"{100.0 * pre_metrics['fp'] / pre_metrics['n_predicted_anomalies']:.1f}%"
        if pre_metrics["n_predicted_anomalies"] > 0
        else "N/A"
    )
    pre_pred_anom_pct = (
        f"{100.0 * pre_metrics['tp'] / pre_metrics['n_predicted_anomalies']:.1f}%"
        if pre_metrics["n_predicted_anomalies"] > 0
        else "N/A"
    )
    post_pred_normal_pct = (
        f"{100.0 * post_metrics['fp'] / post_metrics['n_predicted_anomalies']:.1f}%"
        if post_metrics["n_predicted_anomalies"] > 0
        else "N/A"
    )
    post_pred_anom_pct = (
        f"{100.0 * post_metrics['tp'] / post_metrics['n_predicted_anomalies']:.1f}%"
        if post_metrics["n_predicted_anomalies"] > 0
        else "N/A"
    )

    lines = [
        f"# Isolation Forest Baseline Summary: `{csv_path.name}`",
        "",
        "> **Scope & Integrity Notice:** This is a static, unsupervised baseline experiment "
        "(not a proposed new algorithm). `time_index`, `anomaly_label`, and `regime_id` were "
        "excluded from model inputs. `anomaly_label` was used strictly for offline evaluation "
        "and plot overlays — never for training, filtering training data, threshold selection, "
        "or hyperparameter tuning.",
        "",
        "## 1. Training Configuration",
        "",
        f"- **Input CSV:** `{csv_path.as_posix()}` (read-only, chronological order preserved)",
        f"- **Metadata JSON:** `{metadata_path.as_posix()}`",
        f"- **Sensor features used ({len(sensor_columns)}):** {', '.join(f'`{c}`' for c in sensor_columns)}",
        f"- **Training window:** observations `{split.train_start}–{split.train_end_exclusive - 1}` "
        f"({len(split.train_df)} observations)",
        f"- **Training contamination (offline diagnostic only):** {train_anomaly_count_diagnostic} "
        f"synthetic anomalies ({100.0 * train_anomaly_count_diagnostic / len(split.train_df):.2f}%) "
        "were present in the training window and were **not** removed before fitting.",
        f"- **Model:** `sklearn.ensemble.IsolationForest("
        f"n_estimators={model_params['n_estimators']}, "
        f"contamination={model_params['contamination']}, "
        f"random_state={model_params['random_state']}, n_jobs=-1)`",
        f"- **Fitted `offset_`:** `{model.offset_:.6f}`",
        f"- **Fixed decision threshold (negated score space):** `{DECISION_THRESHOLD:.1f}` "
        "(`anomaly_score = -model.decision_function(X)`; values `> 0.0` predict anomaly `1`).",
        "- **Model updates after drift:** None (static detector).",
        "",
        "## 2. Evaluation Methodology",
        "",
        f"- **Pre-drift evaluation:** observations `{pre_metrics['start_index']}–{pre_metrics['end_index']}` "
        f"({pre_metrics['n_observations']} observations)",
        f"- **Post-drift evaluation:** observations `{post_metrics['start_index']}–{post_metrics['end_index']}` "
        f"({post_metrics['n_observations']} observations)",
        f"- **Drift boundary (from metadata):** `t = {split.drift_start}`",
        "- **Prediction mapping:** scikit-learn `-1` → `1` (anomaly), `+1` → `0` (normal).",
        "- **PR-AUC definition:** computed via `sklearn.metrics.average_precision_score` "
        "using the continuous `anomaly_score`.",
        "- **Undefined metrics:** recorded as `NaN` in the CSV (`N/A` in tables) when a "
        "denominator is zero or only one true class is present.",
        "",
        "## 3. Measured Results",
        "",
        "| Metric | Pre-drift | Post-drift |",
        "| :--- | ---: | ---: |",
        f"| Observations | {pre_metrics['n_observations']} | {post_metrics['n_observations']} |",
        f"| Actual anomalies | {pre_metrics['n_actual_anomalies']} | {post_metrics['n_actual_anomalies']} |",
        f"| Predicted anomalies | {pre_metrics['n_predicted_anomalies']} | {post_metrics['n_predicted_anomalies']} |",
        f"| Precision | {_fmt_metric(pre_metrics['precision'])} | {_fmt_metric(post_metrics['precision'])} |",
        f"| Recall | {_fmt_metric(pre_metrics['recall'])} | {_fmt_metric(post_metrics['recall'])} |",
        f"| F1-score | {_fmt_metric(pre_metrics['f1_score'])} | {_fmt_metric(post_metrics['f1_score'])} |",
        f"| False-positive rate (FPR) | {_fmt_metric(pre_metrics['false_positive_rate'])} | {_fmt_metric(post_metrics['false_positive_rate'])} |",
        f"| PR-AUC (Average Precision) | {_fmt_metric(pre_metrics['average_precision'])} | {_fmt_metric(post_metrics['average_precision'])} |",
        "",
        "### Confusion Matrices (`rows = actual [0, 1]`, `cols = predicted [0, 1]`)",
        "",
        f"- **Pre-drift:** TN = {pre_metrics['tn']}, FP = {pre_metrics['fp']}, "
        f"FN = {pre_metrics['fn']}, TP = {pre_metrics['tp']}",
        f"- **Post-drift:** TN = {post_metrics['tn']}, FP = {post_metrics['fp']}, "
        f"FN = {post_metrics['fn']}, TP = {post_metrics['tp']}",
        "",
        "### Distribution of Predicted Anomalies",
        "",
        f"- **Pre-drift ({pre_metrics['n_predicted_anomalies']} predicted anomalies):** "
        f"{pre_metrics['fp']} occurred on normal observations ({pre_pred_normal_pct}) and "
        f"{pre_metrics['tp']} occurred on actual anomalies ({pre_pred_anom_pct}).",
        f"- **Post-drift ({post_metrics['n_predicted_anomalies']} predicted anomalies):** "
        f"{post_metrics['fp']} occurred on normal observations ({post_pred_normal_pct}) and "
        f"{post_metrics['tp']} occurred on actual anomalies ({post_pred_anom_pct}).",
        "",
        "## 4. Did False Alarms Increase After Drift? (Measurement vs Interpretation)",
        "",
        f"- **Measurement:** {alarm_statement}",
        "- **Interpretation:** Because the Isolation Forest was fitted solely on the initial "
        "normal regime, the shifted post-drift operating state lies far from the training "
        "distribution's dense core. Tree splits isolate those shifted points near the root, "
        "elevating their anomaly scores across the board and driving false alarms upward "
        "(severely degrading precision even when recall looks high).",
        "",
        "## 5. Limitations of This Static Detector",
        "",
        "- **No concept-drift awareness:** Cannot distinguish a new legitimate operating state "
        "from genuine point anomalies.",
        "- **Fixed threshold & trees:** Both the isolation trees and `contamination=0.01` "
        "offset stay frozen at the initial regime.",
        "- **Unlabelled training contamination:** Real or synthetic anomalies present in the "
        "initial training window are absorbed into the baseline model without filtering.",
        "- **Single synthetic benchmark:** Results describe controlled synthetic data and must "
        "not be generalised as real industrial deployment performance.",
        "",
        "## Artifacts",
        "",
        f"- Metrics CSV: `{metrics_path.as_posix()}`",
        f"- Score figure: `{figure_path.as_posix()}`",
        "",
    ]

    return "\n".join(lines)


def format_metrics_table(metrics_df: pd.DataFrame) -> str:
    """Format evaluation metrics cleanly for terminal display."""
    cols = [
        "split",
        "n_observations",
        "n_actual_anomalies",
        "n_predicted_anomalies",
        "tn",
        "fp",
        "fn",
        "tp",
        "precision",
        "recall",
        "f1_score",
        "false_positive_rate",
        "average_precision",
    ]
    display_df = metrics_df[cols].copy()
    for col in ("precision", "recall", "f1_score", "false_positive_rate", "average_precision"):
        display_df[col] = display_df[col].map(_fmt_metric)
    with pd.option_context("display.max_columns", None, "display.width", 180):
        return display_df.to_string(index=False)


def main(argv: list[str] | None = None) -> int:
    """Entry point for CLI execution."""
    try:
        args = parse_args(argv)
        csv_path = args.input
        metadata_path = resolve_metadata_path(csv_path, args.metadata)
        output_dir = args.output_dir

        df = load_stream_csv(csv_path)
        sensor_columns = identify_sensor_columns(df)
        metadata, drift_start, drift_end = load_drift_metadata(metadata_path)
        split = create_chronological_split(
            df=df,
            train_end_exclusive=args.train_end,
            drift_start=drift_start,
            drift_end=drift_end,
        )

        # Unsupervised fit: ONLY sensor features from the initial training window.
        X_train = split.train_df[sensor_columns]
        model = fit_isolation_forest(
            X_train=X_train,
            n_estimators=args.n_estimators,
            contamination=args.contamination,
            random_state=args.random_state,
        )

        # Offline diagnostic count of synthetic anomalies inside the training window.
        train_anomaly_count = int(split.train_df["anomaly_label"].sum())

        # Score the entire chronological stream using the frozen model.
        X_all = df[sensor_columns]
        y_pred_all, scores_all = score_observations(model, X_all)

        # Evaluate pre-drift and post-drift windows separately using ground-truth labels.
        pre_mask = (df["time_index"] >= split.train_end_exclusive) & (
            df["time_index"] < split.drift_start
        )
        post_mask = df["time_index"] >= split.drift_start

        pre_metrics = compute_evaluation_metrics(
            y_true=df.loc[pre_mask, "anomaly_label"].to_numpy(dtype=int),
            y_pred=y_pred_all[pre_mask.to_numpy()],
            anomaly_scores=scores_all[pre_mask.to_numpy()],
            split_name="pre_drift",
            start_index=int(split.pre_drift_df["time_index"].iloc[0]),
            end_index=int(split.pre_drift_df["time_index"].iloc[-1]),
        )
        post_metrics = compute_evaluation_metrics(
            y_true=df.loc[post_mask, "anomaly_label"].to_numpy(dtype=int),
            y_pred=y_pred_all[post_mask.to_numpy()],
            anomaly_scores=scores_all[post_mask.to_numpy()],
            split_name="post_drift",
            start_index=int(split.post_drift_df["time_index"].iloc[0]),
            end_index=int(split.post_drift_df["time_index"].iloc[-1]),
        )

        metrics_df = pd.DataFrame([pre_metrics, post_metrics])

        stem = csv_path.stem
        figure_path = output_dir / f"{stem}_scores.png"
        metrics_path = output_dir / f"{stem}_metrics.csv"
        summary_path = output_dir / f"{stem}_summary.md"

        output_dir.mkdir(parents=True, exist_ok=True)
        metrics_df.to_csv(metrics_path, index=False)

        plot_anomaly_scores(
            time_index=df["time_index"].to_numpy(dtype=int),
            anomaly_scores=scores_all,
            anomaly_labels=df["anomaly_label"].to_numpy(dtype=int),
            split=split,
            metadata=metadata,
            output_path=figure_path,
        )

        summary_text = build_summary_markdown(
            csv_path=csv_path,
            metadata_path=metadata_path,
            figure_path=figure_path,
            metrics_path=metrics_path,
            sensor_columns=sensor_columns,
            split=split,
            model=model,
            model_params={
                "n_estimators": args.n_estimators,
                "contamination": args.contamination,
                "random_state": args.random_state,
            },
            train_anomaly_count_diagnostic=train_anomaly_count,
            pre_metrics=pre_metrics,
            post_metrics=post_metrics,
        )
        summary_path.write_text(summary_text, encoding="utf-8")

        print(f"Loaded stream:  {csv_path} ({len(df)} rows, sensors={sensor_columns})")
        print(
            f"Split bounds:   train={split.train_start}-{split.train_end_exclusive - 1}, "
            f"pre={pre_metrics['start_index']}-{pre_metrics['end_index']}, "
            f"post={post_metrics['start_index']}-{post_metrics['end_index']}"
        )
        print(
            f"Model fitted:   IsolationForest(n_estimators={args.n_estimators}, "
            f"contamination={args.contamination}, random_state={args.random_state}); "
            f"offset_={model.offset_:.6f}; training anomalies (not removed)={train_anomaly_count}"
        )
        print()
        print(format_metrics_table(metrics_df))
        print()
        print(f"Saved figure:   {figure_path}")
        print(f"Saved metrics:  {metrics_path}")
        print(f"Saved summary:  {summary_path}")
        return 0
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
