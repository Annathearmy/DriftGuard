"""Module 4.4: Offline classification evaluation for the frozen Autoencoder baseline.

Research integrity notice:
    - Reuses precomputed reconstruction scores, the fixed calibration threshold,
      and checkpoint metadata without retraining the model, modifying weights,
      or recalculating the threshold.
    - ``predicted_label`` is computed strictly from ``reconstruction_error > threshold``.
      Ground-truth ``anomaly_label`` is used exclusively for offline evaluation
      and visual overlays after joining one-to-one on ``time_index``.
    - Classification metrics are computed only for ``pre_drift`` (1500-1999) and
      ``post_drift`` (2000-5999) — never for training or calibration windows.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.metrics import average_precision_score, confusion_matrix

DEFAULT_DATA_CSV = Path("data/synthetic/abrupt_seed_42.csv")
DEFAULT_SCORES_CSV = Path("reports/autoencoder/abrupt_seed_42_reconstruction_scores.csv")
DEFAULT_THRESHOLD_JSON = Path("artifacts/autoencoder/abrupt_seed_42_threshold.json")
DEFAULT_CHECKPOINT_PT = Path("artifacts/autoencoder/abrupt_seed_42_checkpoint.pt")
DEFAULT_REPORTS_DIR = Path("reports/autoencoder")
DEFAULT_EXPECTED_N_SAMPLES = 6000

EVAL_SPLITS = ("pre_drift", "post_drift")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_CSV,
        help="Path to original synthetic stream CSV (default: %(default)s).",
    )
    parser.add_argument(
        "--scores",
        type=Path,
        default=DEFAULT_SCORES_CSV,
        help="Path to precomputed reconstruction scores CSV (default: %(default)s).",
    )
    parser.add_argument(
        "--threshold",
        type=Path,
        default=DEFAULT_THRESHOLD_JSON,
        help="Path to fixed calibrated threshold JSON (default: %(default)s).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT_PT,
        help="Path to trained Autoencoder checkpoint .pt (metadata check; default: %(default)s).",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=DEFAULT_REPORTS_DIR,
        help="Directory for evaluation outputs (default: %(default)s).",
    )
    parser.add_argument(
        "--expected-n-samples",
        type=int,
        default=DEFAULT_EXPECTED_N_SAMPLES,
        help="Expected matched observation count (default: %(default)s).",
    )
    return parser.parse_args(argv)


def _require_file(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")
    if not path.is_file():
        raise ValueError(f"{label} path is not a file: {path}")


def load_threshold(threshold_path: Path) -> tuple[float, dict[str, Any]]:
    """Load and validate the fixed calibration threshold JSON."""
    _require_file(threshold_path, "Threshold JSON")
    try:
        payload = json.loads(threshold_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in threshold file '{threshold_path}': {exc}") from exc

    if not isinstance(payload, dict) or "threshold" not in payload:
        raise ValueError("Threshold JSON must be an object containing key 'threshold'.")

    threshold = float(payload["threshold"])
    if not math.isfinite(threshold) or threshold < 0.0:
        raise ValueError(f"Threshold must be finite and non-negative; got {threshold}.")

    return threshold, payload


def load_checkpoint_metadata(checkpoint_path: Path) -> dict[str, Any]:
    """Load checkpoint metadata read-only to verify saved split boundaries."""
    _require_file(checkpoint_path, "Checkpoint file")
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(f"Failed to load checkpoint '{checkpoint_path}': {exc}") from exc

    if not isinstance(checkpoint, dict):
        raise ValueError(f"Checkpoint must be a dictionary: {checkpoint_path}")
    for key in ("architecture", "feature_names", "split_boundaries"):
        if key not in checkpoint:
            raise ValueError(f"Checkpoint is missing required metadata key '{key}'.")
    return checkpoint


def load_and_join_data(
    data_csv_path: Path,
    scores_csv_path: Path,
    split_boundaries: dict[str, int],
    expected_n_samples: int | None = DEFAULT_EXPECTED_N_SAMPLES,
) -> pd.DataFrame:
    """Load original labels and precomputed scores, performing a validated 1-to-1 join."""
    _require_file(data_csv_path, "Original dataset CSV")
    _require_file(scores_csv_path, "Reconstruction scores CSV")

    try:
        data_df = pd.read_csv(data_csv_path)
    except Exception as exc:
        raise ValueError(f"Failed to read dataset CSV '{data_csv_path}': {exc}") from exc
    try:
        scores_df = pd.read_csv(scores_csv_path)
    except Exception as exc:
        raise ValueError(f"Failed to read scores CSV '{scores_csv_path}': {exc}") from exc

    for col in ("time_index", "anomaly_label"):
        if col not in data_df.columns:
            raise ValueError(f"Dataset CSV is missing required column '{col}'.")
    for col in ("time_index", "reconstruction_error", "split"):
        if col not in scores_df.columns:
            raise ValueError(f"Scores CSV is missing required column '{col}'.")

    if data_df["time_index"].isna().any() or scores_df["time_index"].isna().any():
        raise ValueError("Column 'time_index' contains missing values.")
    if not pd.api.types.is_integer_dtype(data_df["time_index"]):
        raise ValueError("Dataset 'time_index' must contain integer indices.")
    if not pd.api.types.is_integer_dtype(scores_df["time_index"]):
        raise ValueError("Scores 'time_index' must contain integer indices.")

    if data_df["time_index"].duplicated().any():
        raise ValueError("Dataset CSV contains duplicate 'time_index' values.")
    if scores_df["time_index"].duplicated().any():
        raise ValueError("Scores CSV contains duplicate 'time_index' values.")

    if not data_df["time_index"].is_monotonic_increasing:
        raise ValueError("Dataset CSV 'time_index' must be strictly increasing.")
    if not scores_df["time_index"].is_monotonic_increasing:
        raise ValueError("Scores CSV 'time_index' must be strictly increasing.")

    if data_df["anomaly_label"].isna().any():
        raise ValueError("Dataset column 'anomaly_label' contains missing values.")
    if not pd.api.types.is_numeric_dtype(data_df["anomaly_label"]):
        raise ValueError("Dataset column 'anomaly_label' must be numeric (binary 0/1).")
    unique_labels = set(data_df["anomaly_label"].unique().tolist())
    if not unique_labels.issubset({0, 1}):
        raise ValueError(
            f"Dataset column 'anomaly_label' must contain only 0 and 1; found {sorted(unique_labels)}."
        )

    if scores_df["reconstruction_error"].isna().any():
        raise ValueError("Scores column 'reconstruction_error' contains missing values.")
    if not pd.api.types.is_numeric_dtype(scores_df["reconstruction_error"]):
        raise ValueError("Scores column 'reconstruction_error' must be numeric.")
    raw_scores = scores_df["reconstruction_error"].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(raw_scores)):
        raise ValueError("Scores column 'reconstruction_error' contains NaN or infinite values.")
    if np.any(raw_scores < 0.0):
        raise ValueError("Scores column 'reconstruction_error' contains negative values.")

    if scores_df["split"].isna().any():
        raise ValueError("Scores column 'split' contains missing values.")

    if len(data_df) != len(scores_df):
        raise ValueError(
            f"Row count mismatch: dataset has {len(data_df)} rows, scores has {len(scores_df)}."
        )

    merged = pd.merge(
        scores_df[["time_index", "reconstruction_error", "split"]],
        data_df[["time_index", "anomaly_label"]].rename(columns={"anomaly_label": "actual_label"}),
        on="time_index",
        how="inner",
        validate="one_to_one",
    )

    if len(merged) != len(data_df) or len(merged) != len(scores_df):
        raise ValueError(
            f"One-to-one join on 'time_index' matched {len(merged)} rows "
            f"(dataset={len(data_df)}, scores={len(scores_df)})."
        )

    if expected_n_samples is not None and len(merged) != expected_n_samples:
        raise ValueError(
            f"Expected exactly {expected_n_samples} matched observations; got {len(merged)}."
        )

    if not merged["time_index"].is_monotonic_increasing:
        raise ValueError("Merged DataFrame lost chronological ordering.")

    # Cross-check saved split labels against checkpoint split_boundaries.
    t = merged["time_index"].to_numpy(dtype=np.int64)
    split_arr = merged["split"].astype(str).to_numpy()
    expected_splits = np.full(t.shape, "", dtype=object)
    expected_splits[
        (t >= int(split_boundaries["train_start"]))
        & (t <= int(split_boundaries["train_end_inclusive"]))
    ] = "training"
    expected_splits[
        (t >= int(split_boundaries["calibration_start"]))
        & (t <= int(split_boundaries["calibration_end_inclusive"]))
    ] = "calibration"
    expected_splits[
        (t >= int(split_boundaries["pre_drift_eval_start"]))
        & (t <= int(split_boundaries["pre_drift_eval_end_inclusive"]))
    ] = "pre_drift"
    expected_splits[
        (t >= int(split_boundaries["post_drift_eval_start"]))
        & (t <= int(split_boundaries["post_drift_eval_end_inclusive"]))
    ] = "post_drift"

    if not np.array_equal(split_arr, expected_splits.astype(str)):
        raise ValueError(
            "Scores CSV 'split' column does not match checkpoint split_boundaries."
        )

    merged["actual_label"] = merged["actual_label"].astype(int)
    merged["reconstruction_error"] = merged["reconstruction_error"].astype(np.float64)
    return merged


def apply_threshold_predictions(
    reconstruction_errors: np.ndarray,
    threshold: float,
) -> np.ndarray:
    """Apply fixed threshold rule: error > threshold -> anomaly (1), else normal (0)."""
    errors = np.asarray(reconstruction_errors, dtype=np.float64)
    if not np.all(np.isfinite(errors)) or np.any(errors < 0.0):
        raise ValueError("reconstruction_errors must be finite and non-negative.")
    if not math.isfinite(threshold) or threshold < 0.0:
        raise ValueError(f"threshold must be finite and non-negative; got {threshold}.")
    return (errors > threshold).astype(int)


def compute_window_metrics(
    window_df: pd.DataFrame,
    split_name: str,
    threshold: float,
) -> dict[str, Any]:
    """Compute classification metrics and diagnostic percentages for one evaluation window."""
    if window_df.empty:
        raise ValueError(f"Evaluation window '{split_name}' is empty.")

    y_true = window_df["actual_label"].to_numpy(dtype=int)
    y_pred = window_df["predicted_label"].to_numpy(dtype=int)
    scores = window_df["reconstruction_error"].to_numpy(dtype=np.float64)

    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel())
    n_obs = int(len(window_df))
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
    avg_precision = (
        float(average_precision_score(y_true, scores))
        if len(np.unique(y_true)) == 2
        else float("nan")
    )

    pct_normal_above = (
        float(100.0 * fp / n_actual_normal) if n_actual_normal > 0 else float("nan")
    )
    pct_anomalies_at_or_below = (
        float(100.0 * fn / n_actual_anomalies) if n_actual_anomalies > 0 else float("nan")
    )
    pct_anomalies_above = (
        float(100.0 * tp / n_actual_anomalies) if n_actual_anomalies > 0 else float("nan")
    )

    return {
        "split": split_name,
        "start_index": int(window_df["time_index"].iloc[0]),
        "end_index": int(window_df["time_index"].iloc[-1]),
        "threshold": float(threshold),
        "n_observations": n_obs,
        "n_actual_anomalies": n_actual_anomalies,
        "n_actual_normal": n_actual_normal,
        "n_predicted_anomalies": n_predicted_anomalies,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
        "false_positive_rate": fpr,
        "average_precision": avg_precision,
        "pct_normal_above_threshold": pct_normal_above,
        "pct_anomalies_at_or_below_threshold": pct_anomalies_at_or_below,
        "pct_anomalies_above_threshold": pct_anomalies_above,
    }


def _fmt_metric(value: float, decimals: int = 4) -> str:
    if not np.isfinite(value):
        return "N/A (undefined)"
    return f"{value:.{decimals}f}"


def _fmt_pct(value: float) -> str:
    if not np.isfinite(value):
        return "N/A (undefined)"
    return f"{value:.2f}%"


def plot_evaluation_scores(
    predictions_df: pd.DataFrame,
    threshold: float,
    split_boundaries: dict[str, int],
    output_path: Path,
) -> None:
    """Plot reconstruction scores, fixed threshold, drift boundary, and anomaly overlays."""
    fig, ax = plt.subplots(figsize=(13.5, 5.8))

    t = predictions_df["time_index"].to_numpy(dtype=np.int64)
    scores = predictions_df["reconstruction_error"].to_numpy(dtype=np.float64)
    y_pred = predictions_df["predicted_label"].to_numpy(dtype=int)
    y_true = predictions_df["actual_label"].to_numpy(dtype=int)

    x_min = float(t[0])
    x_max = float(t[-1])
    tr_s = int(split_boundaries["train_start"])
    tr_e = int(split_boundaries["train_end_inclusive"])
    ca_s = int(split_boundaries["calibration_start"])
    ca_e = int(split_boundaries["calibration_end_inclusive"])
    pr_s = int(split_boundaries["pre_drift_eval_start"])
    pr_e = int(split_boundaries["pre_drift_eval_end_inclusive"])
    po_s = int(split_boundaries["post_drift_eval_start"])
    po_e = int(split_boundaries["post_drift_eval_end_inclusive"])
    drift_start = int(split_boundaries["drift_start"])

    ax.axvspan(tr_s, ca_s, color="#7f7f7f", alpha=0.09, linewidth=0, label=f"Training ({tr_s}–{tr_e})", zorder=0)
    ax.axvspan(ca_s, pr_s, color="#54a24b", alpha=0.11, linewidth=0, label=f"Calibration ({ca_s}–{ca_e})", zorder=0)
    ax.axvspan(pr_s, po_s, color="#4c78a8", alpha=0.11, linewidth=0, label=f"Pre-drift eval ({pr_s}–{pr_e})", zorder=0)
    ax.axvspan(po_s, x_max, color="#f28e2b", alpha=0.10, linewidth=0, label=f"Post-drift eval ({po_s}–{po_e})", zorder=0)

    ax.plot(
        t,
        scores,
        color="#4c78a8",
        linewidth=0.55,
        alpha=0.65,
        label="Reconstruction error (normal/pred=0 base)",
        zorder=1,
    )

    pred_anom_mask = y_pred == 1
    if np.any(pred_anom_mask):
        ax.scatter(
            t[pred_anom_mask],
            scores[pred_anom_mask],
            color="#f28e2b",
            marker=".",
            s=10,
            alpha=0.45,
            label="Predicted anomaly (error > threshold)",
            zorder=2,
        )

    actual_anom_mask = y_true == 1
    if np.any(actual_anom_mask):
        ax.scatter(
            t[actual_anom_mask],
            scores[actual_anom_mask],
            facecolors="none",
            edgecolors="#d62728",
            marker="o",
            s=38,
            linewidths=1.35,
            label="Actual injected anomaly (overlay only)",
            zorder=5,
        )

    ax.axhline(
        threshold,
        color="#b22222",
        linestyle="--",
        linewidth=1.4,
        label=f"Fixed calibration threshold ({threshold:.4f})",
        zorder=3,
    )
    ax.axvline(ca_s, color="#666666", linestyle=":", linewidth=1.0, zorder=3)
    ax.axvline(pr_s, color="#666666", linestyle=":", linewidth=1.0, zorder=3)
    ax.axvline(
        drift_start,
        color="#111111",
        linestyle="--",
        linewidth=1.5,
        label=f"Drift boundary (t = {drift_start})",
        zorder=4,
    )

    ax.set_title(
        "Autoencoder Reconstruction Error Evaluation — Abrupt Drift (seed=42)",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Time index (chronological observation)", fontsize=10.5)
    ax.set_ylabel("Reconstruction error\n(mean squared error)", fontsize=10)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(bottom=0.0)
    ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)
    ax.legend(loc="upper left", ncol=2, fontsize=8.2, frameon=True, framealpha=0.93)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(
    pre_metrics: dict[str, Any],
    post_metrics: dict[str, Any],
    output_path: Path,
) -> None:
    """Create side-by-side confusion matrix comparison for pre-drift and post-drift."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))

    panels = [
        (
            axes[0],
            pre_metrics,
            f"Pre-drift ({pre_metrics['start_index']}–{pre_metrics['end_index']}, "
            f"n={pre_metrics['n_observations']})",
        ),
        (
            axes[1],
            post_metrics,
            f"Post-drift ({post_metrics['start_index']}–{post_metrics['end_index']}, "
            f"n={post_metrics['n_observations']})",
        ),
    ]

    cell_names = [["TN", "FP"], ["FN", "TP"]]
    for ax, metrics, title in panels:
        cm = np.array(
            [
                [metrics["tn"], metrics["fp"]],
                [metrics["fn"], metrics["tp"]],
            ],
            dtype=int,
        )
        row_sums = cm.sum(axis=1, keepdims=True)
        row_pct = np.divide(
            100.0 * cm,
            row_sums,
            out=np.zeros_like(cm, dtype=float),
            where=row_sums > 0,
        )

        ax.imshow(row_pct, cmap="Blues", vmin=0.0, vmax=100.0)
        for r in range(2):
            for c in range(2):
                pct = row_pct[r, c]
                text_color = "white" if pct >= 55.0 else "#1a1a1a"
                ax.text(
                    c,
                    r,
                    f"{cell_names[r][c]} = {cm[r, c]}\n({pct:.1f}% of row)",
                    ha="center",
                    va="center",
                    fontsize=10.5,
                    fontweight="bold",
                    color=text_color,
                )

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred Normal (0)", "Pred Anomaly (1)"], fontsize=9.5)
        ax.set_yticklabels(["Actual Normal (0)", "Actual Anomaly (1)"], fontsize=9.5)
        ax.set_xlabel("Predicted label", fontsize=10)
        ax.set_ylabel("Actual label", fontsize=10)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)

    fig.suptitle(
        "Autoencoder Confusion Matrices — Fixed Calibration Threshold",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def build_evaluation_summary(
    data_csv_path: Path,
    scores_csv_path: Path,
    threshold_json_path: Path,
    checkpoint_path: Path,
    metrics_csv_path: Path,
    predictions_csv_path: Path,
    eval_plot_path: Path,
    cm_plot_path: Path,
    checkpoint: dict[str, Any],
    threshold: float,
    pre_metrics: dict[str, Any],
    post_metrics: dict[str, Any],
) -> str:
    """Create a structured Markdown evaluation summary."""
    arch = checkpoint["architecture"]
    pre_fpr = pre_metrics["false_positive_rate"]
    post_fpr = post_metrics["false_positive_rate"]
    fpr_delta = post_fpr - pre_fpr if (np.isfinite(pre_fpr) and np.isfinite(post_fpr)) else float("nan")
    fpr_ratio = (
        f"{post_fpr / pre_fpr:.1f}×"
        if (np.isfinite(pre_fpr) and np.isfinite(post_fpr) and pre_fpr > 0)
        else "N/A"
    )

    lines = [
        f"# Autoencoder Evaluation Summary: `{data_csv_path.name}`",
        "",
        "> **Scope & Integrity Notice:** Reuses precomputed reconstruction scores from Module 4.3, "
        "the frozen checkpoint from Module 4.2, and the fixed calibration threshold. "
        "Predictions depend solely on `reconstruction_error > threshold`. Ground-truth "
        "`anomaly_label` was used strictly for offline evaluation and visual overlays. "
        "Classification metrics are reported only for `pre_drift` and `post_drift`.",
        "",
        "## 1. Inputs & Fixed Decision Rule",
        "",
        f"- **Dataset CSV:** `{data_csv_path.as_posix()}` (read-only)",
        f"- **Precomputed scores CSV:** `{scores_csv_path.as_posix()}`",
        f"- **Checkpoint metadata:** `{checkpoint_path.as_posix()}` "
        f"(`Autoencoder({arch['input_dim']}, {arch['hidden_dim']}, {arch['latent_dim']})`)",
        f"- **Threshold JSON:** `{threshold_json_path.as_posix()}`",
        f"- **Fixed threshold:** **`{threshold:.6f}`** (unchanged across both evaluation windows)",
        "- **Prediction rule:** `reconstruction_error > threshold → 1 (anomaly)`, else `0 (normal)`",
        "- **Ranking metric:** `sklearn.metrics.average_precision_score(y_true, reconstruction_error)` "
        "(Average Precision; not trapezoidal PR-AUC)",
        "",
        "## 2. Classification Metrics (Measured)",
        "",
        "| Metric | Pre-drift (`1500–1999`) | Post-drift (`2000–5999`) |",
        "| :--- | ---: | ---: |",
        f"| Observations | {pre_metrics['n_observations']} | {post_metrics['n_observations']} |",
        f"| Actual anomalies | {pre_metrics['n_actual_anomalies']} | {post_metrics['n_actual_anomalies']} |",
        f"| Actual normal | {pre_metrics['n_actual_normal']} | {post_metrics['n_actual_normal']} |",
        f"| Predicted anomalies | {pre_metrics['n_predicted_anomalies']} | {post_metrics['n_predicted_anomalies']} |",
        f"| True negatives (TN) | {pre_metrics['tn']} | {post_metrics['tn']} |",
        f"| False positives (FP) | {pre_metrics['fp']} | {post_metrics['fp']} |",
        f"| False negatives (FN) | {pre_metrics['fn']} | {post_metrics['fn']} |",
        f"| True positives (TP) | {pre_metrics['tp']} | {post_metrics['tp']} |",
        f"| Precision | {_fmt_metric(pre_metrics['precision'])} | {_fmt_metric(post_metrics['precision'])} |",
        f"| Recall | {_fmt_metric(pre_metrics['recall'])} | {_fmt_metric(post_metrics['recall'])} |",
        f"| F1-score | {_fmt_metric(pre_metrics['f1_score'])} | {_fmt_metric(post_metrics['f1_score'])} |",
        f"| False-positive rate (FPR) | {_fmt_metric(pre_metrics['false_positive_rate'])} | {_fmt_metric(post_metrics['false_positive_rate'])} |",
        f"| Average Precision | {_fmt_metric(pre_metrics['average_precision'])} | {_fmt_metric(post_metrics['average_precision'])} |",
        "",
        "## 3. Diagnostic Threshold Analysis (Measured)",
        "",
        "| Diagnostic | Pre-drift | Post-drift |",
        "| :--- | ---: | ---: |",
        f"| Normal observations above threshold | {_fmt_pct(pre_metrics['pct_normal_above_threshold'])} "
        f"({pre_metrics['fp']}/{pre_metrics['n_actual_normal']}) | "
        f"{_fmt_pct(post_metrics['pct_normal_above_threshold'])} "
        f"({post_metrics['fp']}/{post_metrics['n_actual_normal']}) |",
        f"| Actual anomalies at or below threshold (missed) | "
        f"{_fmt_pct(pre_metrics['pct_anomalies_at_or_below_threshold'])} "
        f"({pre_metrics['fn']}/{pre_metrics['n_actual_anomalies']}) | "
        f"{_fmt_pct(post_metrics['pct_anomalies_at_or_below_threshold'])} "
        f"({post_metrics['fn']}/{post_metrics['n_actual_anomalies']}) |",
        f"| Actual anomalies above threshold (detected) | "
        f"{_fmt_pct(pre_metrics['pct_anomalies_above_threshold'])} "
        f"({pre_metrics['tp']}/{pre_metrics['n_actual_anomalies']}) | "
        f"{_fmt_pct(post_metrics['pct_anomalies_above_threshold'])} "
        f"({post_metrics['tp']}/{post_metrics['n_actual_anomalies']}) |",
        "",
        "## 4. Reliability Under Drift (Measurement vs Interpretation)",
        "",
        f"- **Measurement:** False-positive rate rose from **`{_fmt_metric(pre_fpr)}`** to "
        f"**`{_fmt_metric(post_fpr)}`** (Δ = `+{_fmt_metric(fpr_delta)}`, `{fpr_ratio}`). "
        f"Precision fell from **`{_fmt_metric(pre_metrics['precision'])}`** to "
        f"**`{_fmt_metric(post_metrics['precision'])}`**, and Average Precision fell from "
        f"**`{_fmt_metric(pre_metrics['average_precision'])}`** to "
        f"**`{_fmt_metric(post_metrics['average_precision'])}`**.",
        "- **Interpretation:** High post-drift recall reflects the fact that almost the entire "
        "shifted normal regime crossed the frozen calibration threshold — not improved anomaly "
        "detection. Precision collapses to near the anomaly base rate, showing severe alarm "
        "fatigue and loss of reliability when a static Autoencoder operates past an abrupt drift.",
        "",
        "## 5. Saved Artifacts",
        "",
        f"- Metrics CSV: `{metrics_csv_path.as_posix()}`",
        f"- Predictions CSV: `{predictions_csv_path.as_posix()}`",
        f"- Score evaluation plot: `{eval_plot_path.as_posix()}`",
        f"- Confusion matrices plot: `{cm_plot_path.as_posix()}`",
        "",
        "## 6. Environment",
        "",
        f"- Python executable: `{sys.executable}` ({sys.version.split()[0]})",
        f"- `torch`: `{torch.__version__}`, `scikit-learn`: `{sklearn.__version__}`, "
        f"`numpy`: `{np.__version__}`, `pandas`: `{pd.__version__}`",
        "",
    ]
    return "\n".join(lines)


def format_metrics_table(metrics_df: pd.DataFrame) -> str:
    """Format evaluation metrics cleanly for terminal output."""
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


def run_evaluation_pipeline(
    data_csv_path: Path,
    scores_csv_path: Path,
    threshold_json_path: Path,
    checkpoint_path: Path,
    reports_dir: Path,
    expected_n_samples: int | None = DEFAULT_EXPECTED_N_SAMPLES,
) -> dict[str, Any]:
    """Execute Module 4.4 offline evaluation using precomputed scores and fixed threshold."""
    threshold, _ = load_threshold(threshold_json_path)
    checkpoint = load_checkpoint_metadata(checkpoint_path)
    split_boundaries = checkpoint["split_boundaries"]

    merged_df = load_and_join_data(
        data_csv_path=data_csv_path,
        scores_csv_path=scores_csv_path,
        split_boundaries=split_boundaries,
        expected_n_samples=expected_n_samples,
    )

    # Prediction depends strictly on reconstruction_error and fixed threshold.
    predicted_labels = apply_threshold_predictions(
        merged_df["reconstruction_error"].to_numpy(dtype=np.float64),
        threshold,
    )

    predictions_df = pd.DataFrame(
        {
            "time_index": merged_df["time_index"].to_numpy(dtype=np.int64),
            "reconstruction_error": merged_df["reconstruction_error"].to_numpy(dtype=np.float64),
            "threshold": np.full(len(merged_df), threshold, dtype=np.float64),
            "predicted_label": predicted_labels,
            "actual_label": merged_df["actual_label"].to_numpy(dtype=int),
            "split": merged_df["split"].astype(str).to_numpy(),
        }
    )

    # Evaluate ONLY pre_drift and post_drift (never training or calibration).
    pre_df = predictions_df.loc[predictions_df["split"] == "pre_drift"]
    post_df = predictions_df.loc[predictions_df["split"] == "post_drift"]

    pre_metrics = compute_window_metrics(pre_df, "pre_drift", threshold)
    post_metrics = compute_window_metrics(post_df, "post_drift", threshold)
    metrics_df = pd.DataFrame([pre_metrics, post_metrics])

    stem = data_csv_path.stem
    metrics_csv_path = reports_dir / f"{stem}_evaluation_metrics.csv"
    predictions_csv_path = reports_dir / f"{stem}_predictions.csv"
    eval_plot_path = reports_dir / f"{stem}_evaluation.png"
    cm_plot_path = reports_dir / f"{stem}_confusion_matrices.png"
    summary_path = reports_dir / f"{stem}_evaluation_summary.md"

    reports_dir.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(metrics_csv_path, index=False)
    predictions_df.to_csv(predictions_csv_path, index=False)

    plot_evaluation_scores(predictions_df, threshold, split_boundaries, eval_plot_path)
    plot_confusion_matrices(pre_metrics, post_metrics, cm_plot_path)

    summary_text = build_evaluation_summary(
        data_csv_path=data_csv_path,
        scores_csv_path=scores_csv_path,
        threshold_json_path=threshold_json_path,
        checkpoint_path=checkpoint_path,
        metrics_csv_path=metrics_csv_path,
        predictions_csv_path=predictions_csv_path,
        eval_plot_path=eval_plot_path,
        cm_plot_path=cm_plot_path,
        checkpoint=checkpoint,
        threshold=threshold,
        pre_metrics=pre_metrics,
        post_metrics=post_metrics,
    )
    summary_path.write_text(summary_text, encoding="utf-8")

    return {
        "threshold": threshold,
        "predictions_df": predictions_df,
        "metrics_df": metrics_df,
        "pre_metrics": pre_metrics,
        "post_metrics": post_metrics,
        "metrics_csv_path": metrics_csv_path,
        "predictions_csv_path": predictions_csv_path,
        "eval_plot_path": eval_plot_path,
        "cm_plot_path": cm_plot_path,
        "summary_path": summary_path,
    }


def main(argv: list[str] | None = None) -> int:
    """Entry point for CLI execution."""
    try:
        args = parse_args(argv)
        result = run_evaluation_pipeline(
            data_csv_path=args.data,
            scores_csv_path=args.scores,
            threshold_json_path=args.threshold,
            checkpoint_path=args.checkpoint,
            reports_dir=args.reports_dir,
            expected_n_samples=args.expected_n_samples,
        )

        print(f"Python executable: {sys.executable}")
        print(f"Fixed threshold:   {result['threshold']:.6f}")
        print()
        print(format_metrics_table(result["metrics_df"]))
        print()
        print(f"Saved metrics:     {result['metrics_csv_path']}")
        print(f"Saved predictions: {result['predictions_csv_path']}")
        print(f"Saved score plot:  {result['eval_plot_path']}")
        print(f"Saved CM plot:     {result['cm_plot_path']}")
        print(f"Saved summary:     {result['summary_path']}")
        return 0
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
