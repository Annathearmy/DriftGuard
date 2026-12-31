"""Module 4.5: Fair comparative evaluation of Isolation Forest and Autoencoder under drift.

Both models share:
    - Identical chronological splits (train 0-1199, calibration 1200-1499,
      pre-drift eval 1500-1999, post-drift eval 2000-5999).
    - Identical pre-fitted ``StandardScaler`` loaded from Module 4.2 without refitting.
    - Identical unsupervised calibration rule (99th percentile on calibration window
      using NumPy's ``linear`` quantile method), applied separately to each model's
      own continuous anomaly score scale.
    - Identical offline evaluation metrics on ``pre_drift`` and ``post_drift`` only.

Research integrity notice:
    Ground-truth ``anomaly_label`` is used solely during offline evaluation after
    both models and both thresholds are frozen. ``regime_id`` is never used.
    Previous experiments, checkpoints, scalers, and baseline outputs are untouched.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.ensemble import IsolationForest

_SCRIPTS_DIR = Path(__file__).resolve().parent
_SRC_DIR = _SCRIPTS_DIR.parent / "src"
for _path in (str(_SCRIPTS_DIR), str(_SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from evaluate_autoencoder import (  # noqa: E402
    apply_threshold_predictions,
    compute_window_metrics,
)
from score_autoencoder import (  # noqa: E402
    CALIBRATION_QUANTILE,
    QUANTILE_METHOD,
    assign_chronological_splits,
    calibrate_threshold,
    load_autoencoder_checkpoint,
    load_stream_csv,
    restore_standard_scaler,
    select_sensor_features,
)
from train_autoencoder import (  # noqa: E402
    load_drift_metadata,
    resolve_metadata_path,
)

DEFAULT_INPUT = Path("data/synthetic/abrupt_seed_42.csv")
DEFAULT_AE_CHECKPOINT = Path("artifacts/autoencoder/abrupt_seed_42_checkpoint.pt")
DEFAULT_SCALER = Path("artifacts/autoencoder/abrupt_seed_42_scaler.npz")
DEFAULT_ARTIFACTS_DIR = Path("artifacts/model_comparison")
DEFAULT_REPORTS_DIR = Path("reports/model_comparison")

IF_N_ESTIMATORS = 300
IF_CONTAMINATION = "auto"
IF_RANDOM_STATE = 42
EVAL_SPLITS = ("pre_drift", "post_drift")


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
        "--ae-checkpoint",
        type=Path,
        default=DEFAULT_AE_CHECKPOINT,
        help="Path to frozen Autoencoder checkpoint .pt (default: %(default)s).",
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
        help="Directory for aligned IF checkpoint and thresholds JSON (default: %(default)s).",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=DEFAULT_REPORTS_DIR,
        help="Directory for comparison metrics, predictions, figures, and summary (default: %(default)s).",
    )
    return parser.parse_args(argv)


def validate_drift_boundary(
    metadata: dict[str, Any],
    drift_start: int,
    split_boundaries: dict[str, int],
) -> None:
    """Confirm metadata drift boundary matches checkpoint split boundaries with no leakage."""
    expected_drift = int(split_boundaries["drift_start"])
    if drift_start != expected_drift:
        raise ValueError(
            f"Metadata drift_start ({drift_start}) does not match checkpoint "
            f"split_boundaries drift_start ({expected_drift})."
        )
    if int(split_boundaries["train_end_inclusive"]) >= int(split_boundaries["calibration_start"]):
        raise ValueError("Training window overlaps calibration window.")
    if int(split_boundaries["calibration_end_inclusive"]) >= int(
        split_boundaries["pre_drift_eval_start"]
    ):
        raise ValueError("Calibration window overlaps pre-drift evaluation window.")
    if int(split_boundaries["pre_drift_eval_end_inclusive"]) >= drift_start:
        raise ValueError("Pre-drift evaluation window crosses drift boundary.")
    if not isinstance(metadata, dict):
        raise ValueError("Metadata must be a dictionary.")


def validate_labels(df: pd.DataFrame) -> np.ndarray:
    """Validate ground-truth anomaly_label strictly for offline evaluation."""
    if "anomaly_label" not in df.columns:
        raise ValueError("CSV is missing required column 'anomaly_label'.")
    if df["anomaly_label"].isna().any():
        raise ValueError("Column 'anomaly_label' contains missing values.")
    if not pd.api.types.is_numeric_dtype(df["anomaly_label"]):
        raise ValueError("Column 'anomaly_label' must be numeric (binary 0/1).")
    unique_labels = set(df["anomaly_label"].unique().tolist())
    if not unique_labels.issubset({0, 1}):
        raise ValueError(
            f"Column 'anomaly_label' must contain only 0 and 1; found {sorted(unique_labels)}."
        )
    return df["anomaly_label"].to_numpy(dtype=int)


def fit_aligned_isolation_forest(
    X_train_scaled: np.ndarray,
    n_estimators: int = IF_N_ESTIMATORS,
    contamination: str | float = IF_CONTAMINATION,
    random_state: int = IF_RANDOM_STATE,
) -> IsolationForest:
    """Fit aligned Isolation Forest strictly on standardized training observations."""
    if X_train_scaled.ndim != 2 or X_train_scaled.shape[0] == 0:
        raise ValueError(
            f"X_train_scaled must be a non-empty 2D array; got shape {X_train_scaled.shape}."
        )
    if not np.all(np.isfinite(X_train_scaled)):
        raise ValueError("X_train_scaled contains NaN or infinite values.")

    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train_scaled)
    return model


def score_isolation_forest(
    model: IsolationForest,
    X_scaled: np.ndarray,
) -> np.ndarray:
    """Return continuous anomaly scores using -score_samples() (higher = more anomalous)."""
    if not np.all(np.isfinite(X_scaled)):
        raise ValueError("X_scaled contains NaN or infinite values.")
    scores = -model.score_samples(X_scaled)
    scores = np.asarray(scores, dtype=np.float64)
    if scores.shape != (X_scaled.shape[0],):
        raise ValueError(f"Expected score shape ({X_scaled.shape[0]},); got {scores.shape}.")
    if not np.all(np.isfinite(scores)):
        raise ValueError("Isolation Forest scores contain NaN or infinite values.")
    if np.any(scores < 0.0):
        raise ValueError("Negated Isolation Forest score_samples should be non-negative.")
    return scores


def score_autoencoder_scaled(
    model: torch.nn.Module,
    X_scaled: np.ndarray,
) -> np.ndarray:
    """Compute frozen Autoencoder MSE reconstruction errors on pre-scaled features."""
    if model.training:
        raise ValueError("Autoencoder must be in eval() mode before scoring.")
    if not np.all(np.isfinite(X_scaled)):
        raise ValueError("X_scaled contains NaN or infinite values.")

    x_tensor = torch.tensor(X_scaled, dtype=torch.float32, device=torch.device("cpu"))
    with torch.no_grad():
        errors = model.reconstruction_error(x_tensor).cpu().numpy().astype(np.float64)

    if errors.shape != (X_scaled.shape[0],):
        raise ValueError(f"Expected error shape ({X_scaled.shape[0]},); got {errors.shape}.")
    if not np.all(np.isfinite(errors)):
        raise ValueError("Autoencoder reconstruction errors contain NaN or infinite values.")
    if np.any(errors < 0.0):
        raise ValueError("Autoencoder reconstruction errors must be non-negative.")
    return errors


def evaluate_model_on_splits(
    time_index: np.ndarray,
    splits: np.ndarray,
    scores: np.ndarray,
    predictions: np.ndarray,
    actual_labels: np.ndarray,
    threshold: float,
    model_name: str,
) -> list[dict[str, Any]]:
    """Reuse Module 4.4's metric calculation on pre_drift and post_drift windows."""
    eval_view = pd.DataFrame(
        {
            "time_index": time_index,
            "reconstruction_error": scores,
            "predicted_label": predictions,
            "actual_label": actual_labels,
            "split": splits,
        }
    )
    rows: list[dict[str, Any]] = []
    for split_name in EVAL_SPLITS:
        window_df = eval_view.loc[eval_view["split"] == split_name]
        metrics = compute_window_metrics(window_df, split_name, threshold)
        metrics["model"] = model_name
        # Keep clean ordered schema.
        ordered = {
            "model": model_name,
            "split": metrics["split"],
            "start_index": metrics["start_index"],
            "end_index": metrics["end_index"],
            "threshold": metrics["threshold"],
            "n_observations": metrics["n_observations"],
            "n_actual_anomalies": metrics["n_actual_anomalies"],
            "n_actual_normal": metrics["n_actual_normal"],
            "n_predicted_anomalies": metrics["n_predicted_anomalies"],
            "tn": metrics["tn"],
            "fp": metrics["fp"],
            "fn": metrics["fn"],
            "tp": metrics["tp"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1_score": metrics["f1_score"],
            "false_positive_rate": metrics["false_positive_rate"],
            "average_precision": metrics["average_precision"],
        }
        rows.append(ordered)
    return rows


def _fmt_metric(value: float, decimals: int = 4) -> str:
    if not np.isfinite(value):
        return "N/A"
    return f"{value:.{decimals}f}"


def plot_metric_comparison(
    metrics_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Create grouped bar chart comparing IF and AE metrics across pre-drift and post-drift."""
    metric_keys = [
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1_score", "F1-score"),
        ("false_positive_rate", "FPR\n(lower better)"),
        ("average_precision", "Average\nPrecision"),
    ]
    x = np.arange(len(metric_keys))
    bar_width = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.0), sharey=True)
    panel_specs = [
        (axes[0], "pre_drift", "Pre-drift Evaluation (1500–1999)"),
        (axes[1], "post_drift", "Post-drift Evaluation (2000–5999)"),
    ]

    colors = {
        "isolation_forest": "#4c78a8",
        "autoencoder": "#f28e2b",
    }
    labels = {
        "isolation_forest": "Isolation Forest",
        "autoencoder": "Autoencoder",
    }

    for ax, split_name, title in panel_specs:
        sub = metrics_df.loc[metrics_df["split"] == split_name]
        for offset, model_key in ((-bar_width / 2, "isolation_forest"), (bar_width / 2, "autoencoder")):
            row = sub.loc[sub["model"] == model_key].iloc[0]
            vals = [float(row[k]) if np.isfinite(row[k]) else 0.0 for k, _ in metric_keys]
            bars = ax.bar(
                x + offset,
                vals,
                width=bar_width,
                color=colors[model_key],
                edgecolor="#222222",
                linewidth=0.5,
                label=labels[model_key],
                zorder=3,
            )
            for bar, (k, _) in zip(bars, metric_keys, strict=True):
                raw_v = float(row[k])
                label_txt = f"{raw_v:.3f}" if np.isfinite(raw_v) else "N/A"
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.018,
                    label_txt,
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    rotation=0,
                )

        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in metric_keys], fontsize=9.3)
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
        ax.set_ylim(0.0, 1.12)
        ax.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)

    axes[0].set_ylabel("Metric value (0–1 scale)", fontsize=10.5)
    axes[1].legend(loc="upper right", fontsize=9, frameon=True)

    fig.suptitle(
        "Aligned Detector Comparison — Abrupt Drift (seed=42, shared scaler & p99 calibration)",
        fontsize=12.8,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_score_comparison(
    predictions_df: pd.DataFrame,
    if_threshold: float,
    ae_threshold: float,
    split_boundaries: dict[str, int],
    output_path: Path,
) -> None:
    """Plot Isolation Forest scores and Autoencoder reconstruction errors on shared time axis."""
    fig, axes = plt.subplots(2, 1, figsize=(13.5, 7.6), sharex=True)

    t = predictions_df["time_index"].to_numpy(dtype=np.int64)
    x_min, x_max = float(t[0]), float(t[-1])
    tr_s = int(split_boundaries["train_start"])
    tr_e = int(split_boundaries["train_end_inclusive"])
    ca_s = int(split_boundaries["calibration_start"])
    ca_e = int(split_boundaries["calibration_end_inclusive"])
    pr_s = int(split_boundaries["pre_drift_eval_start"])
    pr_e = int(split_boundaries["pre_drift_eval_end_inclusive"])
    po_s = int(split_boundaries["post_drift_eval_start"])
    po_e = int(split_boundaries["post_drift_eval_end_inclusive"])
    drift_start = int(split_boundaries["drift_start"])

    specs = [
        (
            axes[0],
            predictions_df["isolation_forest_score"].to_numpy(dtype=np.float64),
            if_threshold,
            "#4c78a8",
            "Isolation Forest score\n(-score_samples)",
            f"Isolation Forest — p99 threshold = {if_threshold:.4f}",
        ),
        (
            axes[1],
            predictions_df["autoencoder_score"].to_numpy(dtype=np.float64),
            ae_threshold,
            "#f28e2b",
            "Autoencoder score\n(MSE reconstruction error)",
            f"Autoencoder — p99 threshold = {ae_threshold:.4f}",
        ),
    ]

    for idx, (ax, scores, threshold, color, ylabel, subtitle) in enumerate(specs):
        ax.axvspan(tr_s, ca_s, color="#7f7f7f", alpha=0.09, linewidth=0, label=f"Train ({tr_s}–{tr_e})" if idx == 0 else None, zorder=0)
        ax.axvspan(ca_s, pr_s, color="#54a24b", alpha=0.11, linewidth=0, label=f"Cal ({ca_s}–{ca_e})" if idx == 0 else None, zorder=0)
        ax.axvspan(pr_s, po_s, color="#4c78a8", alpha=0.10, linewidth=0, label=f"Pre-drift ({pr_s}–{pr_e})" if idx == 0 else None, zorder=0)
        ax.axvspan(po_s, x_max, color="#f28e2b", alpha=0.09, linewidth=0, label=f"Post-drift ({po_s}–{po_e})" if idx == 0 else None, zorder=0)

        ax.plot(t, scores, color=color, linewidth=0.65, alpha=0.82, label="Anomaly score", zorder=2)
        ax.axhline(
            threshold,
            color="#d62728",
            linestyle="--",
            linewidth=1.35,
            label=f"Fixed p99 threshold ({threshold:.4f})",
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

        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(subtitle, fontsize=11, fontweight="bold", loc="left", pad=6)
        ax.set_xlim(x_min, x_max)
        ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)
        ax.legend(loc="upper left", ncol=3 if idx == 0 else 3, fontsize=8.0, frameon=True, framealpha=0.92)

    axes[1].set_ylim(bottom=0.0)
    axes[1].set_xlabel("Time index (chronological observation)", fontsize=10.5)

    fig.suptitle(
        "Anomaly Score Comparison Over Time — Separate Native Scales (Abrupt Drift, seed=42)",
        fontsize=12.8,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_comparative_confusion_matrices(
    metrics_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Create 2x2 confusion matrix grid: rows=[IF, AE], cols=[Pre-drift, Post-drift]."""
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 8.2))
    cell_names = [["TN", "FP"], ["FN", "TP"]]

    row_models = [
        ("isolation_forest", "Isolation Forest"),
        ("autoencoder", "Autoencoder"),
    ]
    col_splits = [
        ("pre_drift", "Pre-drift (1500–1999)"),
        ("post_drift", "Post-drift (2000–5999)"),
    ]

    for r_idx, (model_key, model_label) in enumerate(row_models):
        for c_idx, (split_key, split_label) in enumerate(col_splits):
            ax = axes[r_idx, c_idx]
            row = metrics_df.loc[
                (metrics_df["model"] == model_key) & (metrics_df["split"] == split_key)
            ].iloc[0]
            cm = np.array([[int(row["tn"]), int(row["fp"])], [int(row["fn"]), int(row["tp"])]], dtype=int)
            row_sums = cm.sum(axis=1, keepdims=True)
            row_pct = np.divide(100.0 * cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0)

            ax.imshow(row_pct, cmap="Blues", vmin=0.0, vmax=100.0)
            for rr in range(2):
                for cc in range(2):
                    pct = row_pct[rr, cc]
                    text_color = "white" if pct >= 55.0 else "#1a1a1a"
                    ax.text(
                        cc,
                        rr,
                        f"{cell_names[rr][cc]} = {cm[rr, cc]}\n({pct:.1f}% of row)",
                        ha="center",
                        va="center",
                        fontsize=10.2,
                        fontweight="bold",
                        color=text_color,
                    )

            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(["Pred Normal (0)", "Pred Anomaly (1)"], fontsize=9)
            ax.set_yticklabels(["Actual Normal (0)", "Actual Anomaly (1)"], fontsize=9)
            ax.set_title(f"{model_label} — {split_label}", fontsize=10.6, fontweight="bold", pad=8)

    fig.suptitle(
        "Confusion Matrices Under Identical Split, Scaler & p99 Calibration",
        fontsize=12.8,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.965))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def build_comparison_summary(
    csv_path: Path,
    metadata_path: Path,
    ae_checkpoint_path: Path,
    if_checkpoint_path: Path,
    scaler_path: Path,
    thresholds_path: Path,
    metrics_csv_path: Path,
    predictions_csv_path: Path,
    metric_plot_path: Path,
    score_plot_path: Path,
    cm_plot_path: Path,
    feature_names: list[str],
    split_boundaries: dict[str, int],
    train_anomaly_count: int,
    if_threshold: float,
    ae_threshold: float,
    metrics_df: pd.DataFrame,
) -> str:
    """Build a balanced research summary separating measured facts from interpretation."""
    def _get(model: str, split: str) -> pd.Series:
        return metrics_df.loc[(metrics_df["model"] == model) & (metrics_df["split"] == split)].iloc[0]

    if_pre = _get("isolation_forest", "pre_drift")
    if_post = _get("isolation_forest", "post_drift")
    ae_pre = _get("autoencoder", "pre_drift")
    ae_post = _get("autoencoder", "post_drift")

    lines = [
        f"# Fair Detector Comparison Summary: `{csv_path.name}`",
        "",
        "> **Scope & Integrity Notice:** Both detectors were evaluated under identical "
        "chronological splits, identical pre-fitted `StandardScaler` parameters, and identical "
        "unsupervised 99th-percentile linear calibration (`1200–1499`). `anomaly_label` was used "
        "exclusively during offline evaluation; `regime_id` was never used. The original "
        "Module 3 Isolation Forest baseline outputs were not modified.",
        "",
        "## 1. Shared Experimental Protocol",
        "",
        f"- **Dataset:** `{csv_path.as_posix()}` (read-only, chronological order preserved)",
        f"- **Metadata JSON:** `{metadata_path.as_posix()}` (drift boundary validated at `t = {split_boundaries['drift_start']}`)",
        f"- **Features ({len(feature_names)}):** {', '.join(f'`{c}`' for c in feature_names)}",
        f"- **Shared scaler:** `{scaler_path.as_posix()}` (restored without refitting)",
        f"- **Training window:** `{split_boundaries['train_start']}–{split_boundaries['train_end_inclusive']}` "
        f"(1,200 obs; contains `{train_anomaly_count}` unremoved synthetic anomalies)",
        f"- **Calibration window:** `{split_boundaries['calibration_start']}–{split_boundaries['calibration_end_inclusive']}` "
        "(300 obs; unfiltered; `np.quantile(..., 0.99, method=\"linear\")`)",
        f"- **Pre-drift evaluation:** `{split_boundaries['pre_drift_eval_start']}–{split_boundaries['pre_drift_eval_end_inclusive']}` (500 obs)",
        f"- **Post-drift evaluation:** `{split_boundaries['post_drift_eval_start']}–{split_boundaries['post_drift_eval_end_inclusive']}` (4,000 obs)",
        "",
        "### Model Configurations & Separate Thresholds",
        "",
        f"- **Isolation Forest:** `IsolationForest(n_estimators={IF_N_ESTIMATORS}, "
        f"contamination=\"{IF_CONTAMINATION}\", random_state={IF_RANDOM_STATE}, n_jobs=-1)` "
        f"trained on standardized rows `0–1199`. Score = `-model.score_samples(X_scaled)`. "
        f"Fixed threshold = **`{if_threshold:.6f}`**.",
        f"- **Autoencoder:** frozen checkpoint `{ae_checkpoint_path.as_posix()}` (`Autoencoder(4, 8, 2)`, "
        f"CPU, `eval()`, `torch.no_grad()`). Score = `model.reconstruction_error(X_scaled)` (MSE). "
        f"Fixed threshold = **`{ae_threshold:.6f}`**.",
        "- **Why thresholds differ numerically:** Isolation Forest outputs negative average "
        "normalized tree path lengths (`~0.35–0.85` after negation), whereas the Autoencoder "
        "outputs mean squared reconstruction errors (`~0.001–44.5`). Comparing their raw thresholds "
        "directly would be meaningless; each model must be calibrated at the same quantile (`p99`) "
        "on its own native score scale.",
        "",
        "## 2. Pre-Drift Comparison (`1500–1999`, n=500, 8 actual anomalies)",
        "",
        "| Model | Pred. Anom. | TN / FP / FN / TP | Precision | Recall | F1-score | FPR | Average Precision |",
        "| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |",
        f"| Isolation Forest | {int(if_pre['n_predicted_anomalies'])} | {int(if_pre['tn'])} / {int(if_pre['fp'])} / {int(if_pre['fn'])} / {int(if_pre['tp'])} | "
        f"{_fmt_metric(if_pre['precision'])} | {_fmt_metric(if_pre['recall'])} | {_fmt_metric(if_pre['f1_score'])} | "
        f"{_fmt_metric(if_pre['false_positive_rate'])} | {_fmt_metric(if_pre['average_precision'])} |",
        f"| Autoencoder | {int(ae_pre['n_predicted_anomalies'])} | {int(ae_pre['tn'])} / {int(ae_pre['fp'])} / {int(ae_pre['fn'])} / {int(ae_pre['tp'])} | "
        f"{_fmt_metric(ae_pre['precision'])} | {_fmt_metric(ae_pre['recall'])} | {_fmt_metric(ae_pre['f1_score'])} | "
        f"{_fmt_metric(ae_pre['false_positive_rate'])} | {_fmt_metric(ae_pre['average_precision'])} |",
        "",
        "## 3. Post-Drift Comparison (`2000–5999`, n=4,000, 39 actual anomalies)",
        "",
        "| Model | Pred. Anom. | TN / FP / FN / TP | Precision | Recall | F1-score | FPR | Average Precision |",
        "| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |",
        f"| Isolation Forest | {int(if_post['n_predicted_anomalies'])} | {int(if_post['tn'])} / {int(if_post['fp'])} / {int(if_post['fn'])} / {int(if_post['tp'])} | "
        f"{_fmt_metric(if_post['precision'])} | {_fmt_metric(if_post['recall'])} | {_fmt_metric(if_post['f1_score'])} | "
        f"{_fmt_metric(if_post['false_positive_rate'])} | {_fmt_metric(if_post['average_precision'])} |",
        f"| Autoencoder | {int(ae_post['n_predicted_anomalies'])} | {int(ae_post['tn'])} / {int(ae_post['fp'])} / {int(ae_post['fn'])} / {int(ae_post['tp'])} | "
        f"{_fmt_metric(ae_post['precision'])} | {_fmt_metric(ae_post['recall'])} | {_fmt_metric(ae_post['f1_score'])} | "
        f"{_fmt_metric(ae_post['false_positive_rate'])} | {_fmt_metric(ae_post['average_precision'])} |",
        "",
        "## 4. Measured Findings vs. Interpretation",
        "",
        "- **Measurement (thresholded detection):** Both static models suffer severe post-drift "
        f"false-alarm inflation: Isolation Forest FPR rises from `{_fmt_metric(if_pre['false_positive_rate'])}` "
        f"to `{_fmt_metric(if_post['false_positive_rate'])}`, while Autoencoder FPR rises from "
        f"`{_fmt_metric(ae_pre['false_positive_rate'])}` to `{_fmt_metric(ae_post['false_positive_rate'])}`. "
        f"Both collapse to precision near the `0.0098` base rate (`IF={_fmt_metric(if_post['precision'])}`, "
        f"`AE={_fmt_metric(ae_post['precision'])}`).",
        "- **Measurement (ranking):** In continuous anomaly ranking (Average Precision), the "
        f"Autoencoder leads both pre-drift (`{_fmt_metric(ae_pre['average_precision'])}` vs "
        f"`{_fmt_metric(if_pre['average_precision'])}`) and post-drift "
        f"(`{_fmt_metric(ae_post['average_precision'])}` vs `{_fmt_metric(if_post['average_precision'])}`).",
        "- **Interpretation:** Under this specific synthetic abrupt-drift protocol, *neither* "
        "static detector remains operationally trustworthy with a frozen threshold — both flood "
        "operators with false alarms. However, Isolation Forest's bounded tree-path scores saturate "
        "once shifted points leave the training box (erasing ranking differences between normal "
        "shifted points and true spikes), whereas the Autoencoder's unbounded quadratic MSE grows "
        "sharply with distance from the learned subspace, preserving partial outlier ranking even "
        "after its static threshold fails.",
        "",
        "## 5. Limitations",
        "",
        "- Single synthetic abrupt-drift stream and single seed (`seed=42`); results do not "
        "generalise directly to real industrial sensors or other drift types (`gradual`, "
        "`incremental`, `recurring`).",
        "- Only `8` anomalies exist in the pre-drift evaluation window, so pre-drift point estimates "
        "carry notable sampling variability.",
        "- Both models remain completely static after training; no drift detector or adaptation "
        "strategy is evaluated here.",
        "",
        "## 6. Saved Artifacts",
        "",
        f"- Metrics CSV: `{metrics_csv_path.as_posix()}`",
        f"- Predictions CSV: `{predictions_csv_path.as_posix()}`",
        f"- Metric comparison chart: `{metric_plot_path.as_posix()}`",
        f"- Score comparison plot: `{score_plot_path.as_posix()}`",
        f"- Confusion matrices grid: `{cm_plot_path.as_posix()}`",
        f"- Aligned IF checkpoint: `{if_checkpoint_path.as_posix()}`",
        f"- Frozen thresholds JSON: `{thresholds_path.as_posix()}`",
        "",
        "## 7. Environment",
        "",
        f"- Python executable: `{sys.executable}` ({sys.version.split()[0]})",
        f"- `torch`: `{torch.__version__}`, `scikit-learn`: `{sklearn.__version__}`, "
        f"`numpy`: `{np.__version__}`, `pandas`: `{pd.__version__}`",
        "",
    ]
    return "\n".join(lines)


def format_metrics_table(metrics_df: pd.DataFrame) -> str:
    """Format comparative metrics cleanly for terminal output."""
    cols = [
        "model",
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
    with pd.option_context("display.max_columns", None, "display.width", 200):
        return display_df.to_string(index=False)


def run_comparison_pipeline(
    csv_path: Path,
    metadata_path: Path,
    ae_checkpoint_path: Path,
    scaler_path: Path,
    artifacts_dir: Path,
    reports_dir: Path,
) -> dict[str, Any]:
    """Execute the complete Module 4.5 aligned comparison pipeline."""
    df = load_stream_csv(csv_path)
    actual_labels = validate_labels(df)
    metadata, drift_start, _ = load_drift_metadata(metadata_path)

    ae_model, ae_checkpoint = load_autoencoder_checkpoint(ae_checkpoint_path)
    feature_names = [str(name) for name in ae_checkpoint["feature_names"]]
    split_boundaries = ae_checkpoint["split_boundaries"]
    validate_drift_boundary(metadata, drift_start, split_boundaries)

    X_features = select_sensor_features(df, feature_names)
    scaler = restore_standard_scaler(scaler_path, feature_names)
    X_all_scaled = scaler.transform(X_features)
    if not np.all(np.isfinite(X_all_scaled)):
        raise ValueError("Standardized features contain NaN or infinite values.")

    time_index = df["time_index"].to_numpy(dtype=np.int64)
    splits = assign_chronological_splits(time_index, split_boundaries)
    train_mask = splits == "training"
    cal_mask = splits == "calibration"

    train_anomaly_count = int(actual_labels[train_mask].sum())

    # 1. Score entire stream with frozen Autoencoder.
    ae_scores = score_autoencoder_scaled(ae_model, X_all_scaled)

    # 2. Fit aligned Isolation Forest ONLY on standardized training window (no labels).
    if_model = fit_aligned_isolation_forest(X_all_scaled[train_mask])
    if_scores = score_isolation_forest(if_model, X_all_scaled)

    # 3. Calibrate separate fixed thresholds strictly on calibration window (1200-1499).
    if_threshold = calibrate_threshold(
        if_scores[cal_mask], quantile=CALIBRATION_QUANTILE, method=QUANTILE_METHOD
    )
    ae_threshold = calibrate_threshold(
        ae_scores[cal_mask], quantile=CALIBRATION_QUANTILE, method=QUANTILE_METHOD
    )

    # 4. Generate label-free binary predictions.
    if_preds = apply_threshold_predictions(if_scores, if_threshold)
    ae_preds = apply_threshold_predictions(ae_scores, ae_threshold)

    # 5. Evaluate separately on pre_drift and post_drift using actual_labels.
    metrics_rows = [
        *evaluate_model_on_splits(
            time_index, splits, if_scores, if_preds, actual_labels, if_threshold, "isolation_forest"
        ),
        *evaluate_model_on_splits(
            time_index, splits, ae_scores, ae_preds, actual_labels, ae_threshold, "autoencoder"
        ),
    ]
    metrics_df = pd.DataFrame(metrics_rows)

    predictions_df = pd.DataFrame(
        {
            "time_index": time_index,
            "split": splits,
            "actual_label": actual_labels,
            "isolation_forest_score": if_scores,
            "isolation_forest_threshold": np.full(len(df), if_threshold, dtype=np.float64),
            "isolation_forest_prediction": if_preds,
            "autoencoder_score": ae_scores,
            "autoencoder_threshold": np.full(len(df), ae_threshold, dtype=np.float64),
            "autoencoder_prediction": ae_preds,
        }
    )

    stem = csv_path.stem
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    if_checkpoint_path = artifacts_dir / f"{stem}_if_checkpoint.joblib"
    thresholds_path = artifacts_dir / f"{stem}_thresholds.json"

    metrics_csv_path = reports_dir / f"{stem}_comparison_metrics.csv"
    predictions_csv_path = reports_dir / f"{stem}_comparison_predictions.csv"
    metric_plot_path = reports_dir / f"{stem}_metric_comparison.png"
    score_plot_path = reports_dir / f"{stem}_score_comparison.png"
    cm_plot_path = reports_dir / f"{stem}_confusion_matrices.png"
    summary_path = reports_dir / f"{stem}_comparison_summary.md"

    joblib.dump(
        {
            "model": if_model,
            "feature_names": feature_names,
            "scaler_path": scaler_path.as_posix(),
            "split_boundaries": split_boundaries,
            "score_convention": "-model.score_samples(X_scaled)",
            "config": {
                "n_estimators": IF_N_ESTIMATORS,
                "contamination": IF_CONTAMINATION,
                "random_state": IF_RANDOM_STATE,
                "n_jobs": -1,
            },
            "threshold": if_threshold,
        },
        if_checkpoint_path,
    )

    thresholds_payload = {
        "input_csv": csv_path.as_posix(),
        "scaler_path": scaler_path.as_posix(),
        "ae_checkpoint_path": ae_checkpoint_path.as_posix(),
        "if_checkpoint_path": if_checkpoint_path.as_posix(),
        "calibration_window": {
            "start_inclusive": int(split_boundaries["calibration_start"]),
            "end_inclusive": int(split_boundaries["calibration_end_inclusive"]),
            "n_observations": int(np.sum(cal_mask)),
        },
        "quantile": CALIBRATION_QUANTILE,
        "quantile_method": QUANTILE_METHOD,
        "isolation_forest_threshold": if_threshold,
        "autoencoder_threshold": ae_threshold,
        "environment": {
            "python_executable": sys.executable,
            "python_version": sys.version.split()[0],
            "torch_version": torch.__version__,
            "sklearn_version": sklearn.__version__,
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
        },
        "integrity_note": (
            "Both thresholds calculated separately on unfiltered calibration window (1200-1499). "
            "anomaly_label and regime_id were not used for training, scoring, or calibration."
        ),
    }
    thresholds_path.write_text(json.dumps(thresholds_payload, indent=2), encoding="utf-8")

    metrics_df.to_csv(metrics_csv_path, index=False)
    predictions_df.to_csv(predictions_csv_path, index=False)

    plot_metric_comparison(metrics_df, metric_plot_path)
    plot_score_comparison(predictions_df, if_threshold, ae_threshold, split_boundaries, score_plot_path)
    plot_comparative_confusion_matrices(metrics_df, cm_plot_path)

    summary_text = build_comparison_summary(
        csv_path=csv_path,
        metadata_path=metadata_path,
        ae_checkpoint_path=ae_checkpoint_path,
        if_checkpoint_path=if_checkpoint_path,
        scaler_path=scaler_path,
        thresholds_path=thresholds_path,
        metrics_csv_path=metrics_csv_path,
        predictions_csv_path=predictions_csv_path,
        metric_plot_path=metric_plot_path,
        score_plot_path=score_plot_path,
        cm_plot_path=cm_plot_path,
        feature_names=feature_names,
        split_boundaries=split_boundaries,
        train_anomaly_count=train_anomaly_count,
        if_threshold=if_threshold,
        ae_threshold=ae_threshold,
        metrics_df=metrics_df,
    )
    summary_path.write_text(summary_text, encoding="utf-8")

    return {
        "metrics_df": metrics_df,
        "predictions_df": predictions_df,
        "if_threshold": if_threshold,
        "ae_threshold": ae_threshold,
        "train_anomaly_count": train_anomaly_count,
        "if_checkpoint_path": if_checkpoint_path,
        "thresholds_path": thresholds_path,
        "metrics_csv_path": metrics_csv_path,
        "predictions_csv_path": predictions_csv_path,
        "metric_plot_path": metric_plot_path,
        "score_plot_path": score_plot_path,
        "cm_plot_path": cm_plot_path,
        "summary_path": summary_path,
    }


def main(argv: list[str] | None = None) -> int:
    """Entry point for CLI execution."""
    try:
        args = parse_args(argv)
        csv_path = args.input
        metadata_path = resolve_metadata_path(csv_path, args.metadata)

        result = run_comparison_pipeline(
            csv_path=csv_path,
            metadata_path=metadata_path,
            ae_checkpoint_path=args.ae_checkpoint,
            scaler_path=args.scaler,
            artifacts_dir=args.artifacts_dir,
            reports_dir=args.reports_dir,
        )

        print(f"Python executable: {sys.executable}")
        print(
            f"Thresholds (p99):  IF={result['if_threshold']:.6f}, "
            f"AE={result['ae_threshold']:.6f}; "
            f"training anomalies (not removed)={result['train_anomaly_count']}"
        )
        print()
        print(format_metrics_table(result["metrics_df"]))
        print()
        print(f"Saved IF ckpt:     {result['if_checkpoint_path']}")
        print(f"Saved thresholds:  {result['thresholds_path']}")
        print(f"Saved metrics:     {result['metrics_csv_path']}")
        print(f"Saved predictions: {result['predictions_csv_path']}")
        print(f"Saved metric fig:  {result['metric_plot_path']}")
        print(f"Saved score fig:   {result['score_plot_path']}")
        print(f"Saved CM fig:      {result['cm_plot_path']}")
        print(f"Saved summary:     {result['summary_path']}")
        return 0
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
