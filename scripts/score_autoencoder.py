"""Module 4.3: Offline reconstruction error scoring and calibration for the trained Autoencoder.

Research integrity notice:
    - Reuses the existing frozen ``Autoencoder`` checkpoint and fitted
      ``StandardScaler`` saved by Module 4.2. Does NOT retrain or modify weights,
      and does NOT fit a new scaler.
    - Excludes ``time_index``, ``anomaly_label``, and ``regime_id`` from feature
      scaling, inference, calibration, and plotting.
    - Computes the fixed 99th-percentile threshold exclusively from the
      calibration window (default ``1200-1499``) using NumPy's ``linear``
      quantile method, without filtering anomalies or inspecting evaluation data.
    - Reports descriptive score statistics only. Classification metrics
      (precision, recall, F1, FPR, Average Precision) are intentionally deferred.
"""

from __future__ import annotations

import argparse
import json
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
from sklearn.preprocessing import StandardScaler

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from driftguard.models import Autoencoder  # noqa: E402

DEFAULT_INPUT = Path("data/synthetic/abrupt_seed_42.csv")
DEFAULT_CHECKPOINT = Path("artifacts/autoencoder/abrupt_seed_42_checkpoint.pt")
DEFAULT_SCALER = Path("artifacts/autoencoder/abrupt_seed_42_scaler.npz")
DEFAULT_THRESHOLD_OUTPUT = Path("artifacts/autoencoder/abrupt_seed_42_threshold.json")
DEFAULT_REPORTS_DIR = Path("reports/autoencoder")

CALIBRATION_QUANTILE = 0.99
QUANTILE_METHOD = "linear"
NON_SENSOR_COLUMNS = frozenset({"time_index", "anomaly_label", "regime_id"})
SPLIT_ORDER = ("training", "calibration", "pre_drift", "post_drift")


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
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="Path to trained Autoencoder checkpoint .pt file (default: %(default)s).",
    )
    parser.add_argument(
        "--scaler",
        type=Path,
        default=DEFAULT_SCALER,
        help="Path to fitted StandardScaler .npz file (default: %(default)s).",
    )
    parser.add_argument(
        "--threshold-output",
        type=Path,
        default=DEFAULT_THRESHOLD_OUTPUT,
        help="Path to save the calibrated threshold JSON (default: %(default)s).",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=DEFAULT_REPORTS_DIR,
        help="Directory for scores CSV, figure, and summary Markdown (default: %(default)s).",
    )
    return parser.parse_args(argv)


def load_stream_csv(csv_path: Path) -> pd.DataFrame:
    """Load the CSV in read-only mode and validate chronological ordering."""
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
    if "time_index" not in df.columns:
        raise ValueError("CSV is missing required column 'time_index'.")
    if df["time_index"].isna().any():
        raise ValueError("Column 'time_index' contains missing values.")
    if not pd.api.types.is_integer_dtype(df["time_index"]):
        raise ValueError("Column 'time_index' must contain integer indices.")
    if not (df["time_index"].is_monotonic_increasing and df["time_index"].is_unique):
        raise ValueError(
            "Column 'time_index' must be strictly increasing to preserve chronological ordering."
        )

    return df


def select_sensor_features(
    df: pd.DataFrame,
    expected_feature_names: list[str],
) -> pd.DataFrame:
    """Select only numeric sensor columns in the exact saved feature order."""
    available_sensors = [col for col in df.columns if col not in NON_SENSOR_COLUMNS]
    if not available_sensors:
        raise ValueError(
            f"No sensor columns found after excluding {sorted(NON_SENSOR_COLUMNS)}."
        )

    forbidden = NON_SENSOR_COLUMNS.intersection(expected_feature_names)
    if forbidden:
        raise ValueError(
            f"Saved feature list contains forbidden non-sensor column(s): "
            f"{', '.join(sorted(forbidden))}"
        )

    missing = [col for col in expected_feature_names if col not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing expected sensor column(s): {', '.join(missing)}")

    if set(available_sensors) != set(expected_feature_names):
        raise ValueError(
            f"CSV sensor columns {available_sensors} do not match expected model features "
            f"{expected_feature_names}."
        )

    selected = df[expected_feature_names]
    non_numeric = [col for col in expected_feature_names if not pd.api.types.is_numeric_dtype(selected[col])]
    if non_numeric:
        raise ValueError(
            f"Sensor column(s) must be numeric; found non-numeric: {', '.join(non_numeric)}"
        )

    if not np.all(np.isfinite(selected.to_numpy(dtype=np.float64))):
        raise ValueError("Sensor columns contain NaN or infinite values.")

    return selected


def load_autoencoder_checkpoint(
    checkpoint_path: Path,
) -> tuple[Autoencoder, dict[str, Any]]:
    """Load the frozen Autoencoder architecture and weights on CPU in eval mode."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")
    if not checkpoint_path.is_file():
        raise ValueError(f"Checkpoint path is not a file: {checkpoint_path}")

    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(f"Failed to load checkpoint '{checkpoint_path}': {exc}") from exc

    if not isinstance(checkpoint, dict):
        raise ValueError(f"Checkpoint must be a dictionary: {checkpoint_path}")

    required_keys = {"model_state_dict", "architecture", "feature_names", "split_boundaries"}
    missing = required_keys.difference(checkpoint)
    if missing:
        raise ValueError(
            f"Checkpoint is missing required key(s): {', '.join(sorted(missing))}"
        )

    arch = checkpoint["architecture"]
    for key in ("input_dim", "hidden_dim", "latent_dim"):
        if key not in arch:
            raise ValueError(f"Checkpoint architecture is missing key '{key}'.")

    model = Autoencoder(
        input_dim=int(arch["input_dim"]),
        hidden_dim=int(arch["hidden_dim"]),
        latent_dim=int(arch["latent_dim"]),
    ).to(torch.device("cpu"))
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model, checkpoint


def restore_standard_scaler(
    scaler_path: Path,
    expected_feature_names: list[str],
) -> StandardScaler:
    """Restore a previously fitted StandardScaler from an .npz archive without refitting."""
    if not scaler_path.exists():
        raise FileNotFoundError(f"Scaler file not found: {scaler_path}")
    if not scaler_path.is_file():
        raise ValueError(f"Scaler path is not a file: {scaler_path}")

    try:
        data = np.load(scaler_path, allow_pickle=False)
    except Exception as exc:
        raise ValueError(f"Failed to load scaler archive '{scaler_path}': {exc}") from exc

    required_arrays = {"mean", "scale", "var", "n_samples_seen", "feature_names"}
    missing = required_arrays.difference(data.files)
    if missing:
        raise ValueError(
            f"Scaler archive is missing required array(s): {', '.join(sorted(missing))}"
        )

    saved_features = [str(name) for name in data["feature_names"].tolist()]
    if saved_features != expected_feature_names:
        raise ValueError(
            f"Scaler feature order {saved_features} does not match checkpoint features "
            f"{expected_feature_names}."
        )

    mean = np.asarray(data["mean"], dtype=np.float64)
    scale = np.asarray(data["scale"], dtype=np.float64)
    var = np.asarray(data["var"], dtype=np.float64)
    n_features = len(expected_feature_names)

    if mean.shape != (n_features,) or scale.shape != (n_features,) or var.shape != (n_features,):
        raise ValueError(
            f"Scaler array shapes must be ({n_features},); got mean={mean.shape}, "
            f"scale={scale.shape}, var={var.shape}."
        )
    if not (np.all(np.isfinite(mean)) and np.all(np.isfinite(scale)) and np.all(np.isfinite(var))):
        raise ValueError("Scaler parameters contain NaN or infinite values.")
    if np.any(scale <= 0.0):
        raise ValueError("Scaler 'scale' values must be strictly positive.")

    scaler = StandardScaler()
    scaler.mean_ = mean
    scaler.scale_ = scale
    scaler.var_ = var
    scaler.n_samples_seen_ = int(np.asarray(data["n_samples_seen"]).reshape(-1)[0])
    scaler.n_features_in_ = n_features
    scaler.feature_names_in_ = np.asarray(saved_features, dtype=object)
    return scaler


def assign_chronological_splits(
    time_index: np.ndarray,
    split_boundaries: dict[str, int],
) -> np.ndarray:
    """Assign each observation to training, calibration, pre_drift, or post_drift."""
    required_keys = {
        "train_start",
        "train_end_inclusive",
        "calibration_start",
        "calibration_end_inclusive",
        "pre_drift_eval_start",
        "pre_drift_eval_end_inclusive",
        "post_drift_eval_start",
        "post_drift_eval_end_inclusive",
        "drift_start",
    }
    missing = required_keys.difference(split_boundaries)
    if missing:
        raise ValueError(
            f"split_boundaries is missing required key(s): {', '.join(sorted(missing))}"
        )

    tr_s = int(split_boundaries["train_start"])
    tr_e = int(split_boundaries["train_end_inclusive"])
    ca_s = int(split_boundaries["calibration_start"])
    ca_e = int(split_boundaries["calibration_end_inclusive"])
    pr_s = int(split_boundaries["pre_drift_eval_start"])
    pr_e = int(split_boundaries["pre_drift_eval_end_inclusive"])
    po_s = int(split_boundaries["post_drift_eval_start"])
    po_e = int(split_boundaries["post_drift_eval_end_inclusive"])

    if not (tr_s <= tr_e < ca_s <= ca_e < pr_s <= pr_e < po_s <= po_e):
        raise ValueError(
            f"Invalid non-chronological or overlapping split boundaries: {split_boundaries}"
        )

    labels = np.full(time_index.shape, "", dtype=object)
    labels[(time_index >= tr_s) & (time_index <= tr_e)] = "training"
    labels[(time_index >= ca_s) & (time_index <= ca_e)] = "calibration"
    labels[(time_index >= pr_s) & (time_index <= pr_e)] = "pre_drift"
    labels[(time_index >= po_s) & (time_index <= po_e)] = "post_drift"

    if np.any(labels == ""):
        raise ValueError(
            "One or more observations fall outside the saved chronological split boundaries."
        )

    for split_name in SPLIT_ORDER:
        if not np.any(labels == split_name):
            raise ValueError(f"Split '{split_name}' has zero observations.")

    return labels.astype(str)


def compute_reconstruction_scores(
    model: Autoencoder,
    scaler: StandardScaler,
    X_features: pd.DataFrame,
) -> np.ndarray:
    """Transform features with the frozen scaler and score via model.reconstruction_error()."""
    if model.training:
        raise ValueError("Model must be in evaluation mode (model.eval()) before scoring.")

    X_scaled = scaler.transform(X_features)
    if not np.all(np.isfinite(X_scaled)):
        raise ValueError("Transformed features contain NaN or infinite values.")

    x_tensor = torch.tensor(X_scaled, dtype=torch.float32, device=torch.device("cpu"))
    with torch.no_grad():
        error_tensor = model.reconstruction_error(x_tensor)

    scores = error_tensor.cpu().numpy().astype(np.float64)
    if scores.shape != (len(X_features),):
        raise ValueError(
            f"Expected one score per observation ({len(X_features)},); got {scores.shape}."
        )
    if not np.all(np.isfinite(scores)):
        raise ValueError("Reconstruction errors contain NaN or infinite values.")
    if np.any(scores < 0.0):
        raise ValueError("Reconstruction errors must be non-negative.")

    return scores


def calibrate_threshold(
    calibration_scores: np.ndarray,
    quantile: float = CALIBRATION_QUANTILE,
    method: str = QUANTILE_METHOD,
) -> float:
    """Compute a fixed threshold exclusively from calibration reconstruction errors."""
    scores = np.asarray(calibration_scores, dtype=np.float64)
    if scores.ndim != 1 or scores.size == 0:
        raise ValueError("Calibration scores must be a non-empty 1D array.")
    if not np.all(np.isfinite(scores)):
        raise ValueError("Calibration scores contain NaN or infinite values.")
    if not (0.0 < quantile < 1.0):
        raise ValueError(f"Quantile must be strictly in (0, 1); got {quantile}.")

    return float(np.quantile(scores, quantile, method=method))


def summarize_scores_by_split(
    scores: np.ndarray,
    splits: np.ndarray,
    time_index: np.ndarray,
) -> pd.DataFrame:
    """Compute descriptive reconstruction-error statistics for each chronological window."""
    rows: list[dict[str, Any]] = []
    for split_name in SPLIT_ORDER:
        mask = splits == split_name
        window_scores = scores[mask]
        window_t = time_index[mask]
        std_val = float(np.std(window_scores, ddof=1)) if window_scores.size >= 2 else float("nan")
        rows.append(
            {
                "split": split_name,
                "start_index": int(window_t[0]),
                "end_index": int(window_t[-1]),
                "n_observations": int(window_scores.size),
                "mean": float(np.mean(window_scores)),
                "median": float(np.median(window_scores)),
                "std": std_val,
                "min": float(np.min(window_scores)),
                "max": float(np.max(window_scores)),
                "p95": float(np.quantile(window_scores, 0.95, method=QUANTILE_METHOD)),
                "p99": float(np.quantile(window_scores, 0.99, method=QUANTILE_METHOD)),
            }
        )
    return pd.DataFrame(rows)


def plot_reconstruction_scores(
    time_index: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    split_boundaries: dict[str, int],
    output_path: Path,
) -> None:
    """Plot reconstruction error over time with window shading, drift line, and threshold.

    Ground-truth anomaly labels are intentionally NOT overlaid on this figure.
    """
    fig, ax = plt.subplots(figsize=(13.5, 5.6))

    x_min = float(time_index[0])
    x_max = float(time_index[-1])

    tr_s = int(split_boundaries["train_start"])
    tr_e = int(split_boundaries["train_end_inclusive"])
    ca_s = int(split_boundaries["calibration_start"])
    ca_e = int(split_boundaries["calibration_end_inclusive"])
    pr_s = int(split_boundaries["pre_drift_eval_start"])
    pr_e = int(split_boundaries["pre_drift_eval_end_inclusive"])
    po_s = int(split_boundaries["post_drift_eval_start"])
    po_e = int(split_boundaries["post_drift_eval_end_inclusive"])
    drift_start = int(split_boundaries["drift_start"])

    ax.axvspan(tr_s, ca_s, color="#7f7f7f", alpha=0.10, linewidth=0, label=f"Training ({tr_s}–{tr_e})", zorder=0)
    ax.axvspan(ca_s, pr_s, color="#54a24b", alpha=0.13, linewidth=0, label=f"Calibration ({ca_s}–{ca_e})", zorder=0)
    ax.axvspan(pr_s, po_s, color="#4c78a8", alpha=0.13, linewidth=0, label=f"Pre-drift ({pr_s}–{pr_e})", zorder=0)
    ax.axvspan(po_s, x_max, color="#f28e2b", alpha=0.11, linewidth=0, label=f"Post-drift ({po_s}–{po_e})", zorder=0)

    ax.plot(
        time_index,
        scores,
        color="#1f77b4",
        linewidth=0.65,
        alpha=0.82,
        label="Reconstruction error (MSE)",
        zorder=2,
    )
    ax.axhline(
        threshold,
        color="#d62728",
        linestyle="--",
        linewidth=1.4,
        label=f"99th-pct calibration threshold ({threshold:.4f})",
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
        "Frozen Autoencoder Reconstruction Error Over Time (Abrupt Drift, seed=42)",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Time index (chronological observation)", fontsize=10.5)
    ax.set_ylabel("Reconstruction error\n(mean squared error)", fontsize=10)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(bottom=0.0)
    ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)
    ax.legend(loc="upper left", ncol=2, fontsize=8.4, frameon=True, framealpha=0.93)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def build_summary_markdown(
    csv_path: Path,
    checkpoint_path: Path,
    scaler_path: Path,
    threshold_path: Path,
    scores_csv_path: Path,
    figure_path: Path,
    feature_names: list[str],
    checkpoint: dict[str, Any],
    threshold: float,
    stats_df: pd.DataFrame,
    splits: np.ndarray,
    scores: np.ndarray,
) -> str:
    """Create a Markdown report documenting calibration and descriptive statistics only."""
    arch = checkpoint["architecture"]
    bounds = checkpoint["split_boundaries"]

    pre_row = stats_df.loc[stats_df["split"] == "pre_drift"].iloc[0]
    post_row = stats_df.loc[stats_df["split"] == "post_drift"].iloc[0]
    cal_row = stats_df.loc[stats_df["split"] == "calibration"].iloc[0]

    exceed_counts = {
        split_name: int(np.sum(scores[splits == split_name] > threshold))
        for split_name in SPLIT_ORDER
    }

    lines = [
        f"# Autoencoder Reconstruction Error Analysis: `{csv_path.name}`",
        "",
        "> **Scope & Integrity Notice:** The trained Autoencoder and `StandardScaler` from "
        "Module 4.2 were loaded frozen on CPU without retraining or refitting. Neither "
        "`anomaly_label` nor `regime_id` was used for scaling, scoring, calibration, or plotting. "
        "No classification metrics (precision, recall, F1, FPR, Average Precision) are computed "
        "in this module.",
        "",
        "## 1. Model, Scaler & Input Configuration",
        "",
        f"- **Input CSV:** `{csv_path.as_posix()}` (read-only, chronological order preserved)",
        f"- **Sensor features ({len(feature_names)}):** {', '.join(f'`{c}`' for c in feature_names)}",
        f"- **Model checkpoint:** `{checkpoint_path.as_posix()}` "
        f"(`Autoencoder({arch['input_dim']}, {arch['hidden_dim']}, {arch['latent_dim']})`, frozen `eval()` mode)",
        f"- **Scaler archive:** `{scaler_path.as_posix()}` (restored without refitting)",
        "- **Scoring function:** `model.reconstruction_error(X)` (per-observation MSE across 4 standardized sensors, `torch.no_grad()`, CPU)",
        "",
        "## 2. Calibration Method & Fixed Threshold",
        "",
        f"- **Calibration window:** observations `{bounds['calibration_start']}–"
        f"{bounds['calibration_end_inclusive']}` ({int(cal_row['n_observations'])} observations; unfiltered)",
        f"- **Quantile:** `0.99` (99th percentile)",
        f"- **Method:** NumPy `np.quantile(..., 0.99, method=\"{QUANTILE_METHOD}\")`",
        f"- **Calibrated threshold:** **`{threshold:.6f}`**",
        f"- **Threshold artifact:** `{threshold_path.as_posix()}`",
        "- Evaluation observations (`1500–5999`) and labels were not inspected when setting this threshold.",
        "",
        "## 3. Descriptive Reconstruction Error Statistics",
        "",
        "| Split | Range | Count | Mean | Median | Std | Min | Max | p95 | p99 | > Threshold |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for _, row in stats_df.iterrows():
        split_name = str(row["split"])
        n_obs = int(row["n_observations"])
        n_over = exceed_counts[split_name]
        pct_over = 100.0 * n_over / n_obs
        lines.append(
            f"| `{split_name}` | `{int(row['start_index'])}–{int(row['end_index'])}` | {n_obs} | "
            f"{row['mean']:.4f} | {row['median']:.4f} | {row['std']:.4f} | "
            f"{row['min']:.4f} | {row['max']:.4f} | {row['p95']:.4f} | {row['p99']:.4f} | "
            f"{n_over} ({pct_over:.1f}%) |"
        )

    mean_ratio = post_row["mean"] / pre_row["mean"] if pre_row["mean"] > 0 else float("nan")
    median_ratio = (
        post_row["median"] / pre_row["median"] if pre_row["median"] > 0 else float("nan")
    )

    lines.extend(
        [
            "",
            "## 4. Measured Shift (Descriptive Only)",
            "",
            f"- **Pre-drift → Post-drift mean error:** `{pre_row['mean']:.4f}` → "
            f"`{post_row['mean']:.4f}` (**{mean_ratio:.2f}×**)",
            f"- **Pre-drift → Post-drift median error:** `{pre_row['median']:.4f}` → "
            f"`{post_row['median']:.4f}` (**{median_ratio:.2f}×**)",
            f"- **Observations exceeding calibrated threshold (`{threshold:.4f}`):** "
            f"pre-drift `{exceed_counts['pre_drift']}/{int(pre_row['n_observations'])}` "
            f"({100.0 * exceed_counts['pre_drift'] / pre_row['n_observations']:.1f}%) vs. "
            f"post-drift `{exceed_counts['post_drift']}/{int(post_row['n_observations'])}` "
            f"({100.0 * exceed_counts['post_drift'] / post_row['n_observations']:.1f}%)",
            "",
            "## 5. Saved Artifacts",
            "",
            f"- Per-observation scores CSV: `{scores_csv_path.as_posix()}`",
            f"- Threshold JSON: `{threshold_path.as_posix()}`",
            f"- Reconstruction score figure: `{figure_path.as_posix()}`",
            "",
            "## 6. Deferred Work",
            "",
            "- Ground-truth classification evaluation (precision, recall, F1, FPR, Average Precision) "
            "against `anomaly_label` is deferred to the next module.",
            "",
        ]
    )

    return "\n".join(lines)


def format_stats_table(stats_df: pd.DataFrame) -> str:
    """Format descriptive statistics table cleanly for terminal display."""
    display_df = stats_df.copy()
    for col in ("mean", "median", "std", "min", "max", "p95", "p99"):
        display_df[col] = display_df[col].map(lambda v: f"{v:.4f}")
    with pd.option_context("display.max_columns", None, "display.width", 160):
        return display_df.to_string(index=False)


def run_scoring_pipeline(
    csv_path: Path,
    checkpoint_path: Path,
    scaler_path: Path,
    threshold_output_path: Path,
    reports_dir: Path,
) -> dict[str, Any]:
    """Execute the full Module 4.3 frozen scoring and calibration pipeline."""
    df = load_stream_csv(csv_path)
    model, checkpoint = load_autoencoder_checkpoint(checkpoint_path)
    feature_names = [str(name) for name in checkpoint["feature_names"]]

    X_features = select_sensor_features(df, feature_names)
    scaler = restore_standard_scaler(scaler_path, feature_names)

    time_index = df["time_index"].to_numpy(dtype=np.int64)
    split_boundaries = checkpoint["split_boundaries"]
    splits = assign_chronological_splits(time_index, split_boundaries)

    scores = compute_reconstruction_scores(model, scaler, X_features)

    calibration_mask = splits == "calibration"
    calibration_scores = scores[calibration_mask]
    threshold = calibrate_threshold(
        calibration_scores,
        quantile=CALIBRATION_QUANTILE,
        method=QUANTILE_METHOD,
    )

    stats_df = summarize_scores_by_split(scores, splits, time_index)

    stem = csv_path.stem
    scores_csv_path = reports_dir / f"{stem}_reconstruction_scores.csv"
    figure_path = reports_dir / f"{stem}_reconstruction_scores.png"
    summary_path = reports_dir / f"{stem}_reconstruction_summary.md"

    threshold_output_path.parent.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    scores_df = pd.DataFrame(
        {
            "time_index": time_index,
            "reconstruction_error": scores,
            "split": splits,
        }
    )
    scores_df.to_csv(scores_csv_path, index=False)

    threshold_payload = {
        "input_csv": csv_path.as_posix(),
        "checkpoint_path": checkpoint_path.as_posix(),
        "scaler_path": scaler_path.as_posix(),
        "feature_names": feature_names,
        "calibration_window": {
            "start_inclusive": int(split_boundaries["calibration_start"]),
            "end_inclusive": int(split_boundaries["calibration_end_inclusive"]),
            "n_observations": int(calibration_scores.size),
        },
        "quantile": CALIBRATION_QUANTILE,
        "quantile_method": QUANTILE_METHOD,
        "threshold": threshold,
        "environment": {
            "python_executable": sys.executable,
            "python_version": sys.version.split()[0],
            "torch_version": torch.__version__,
            "sklearn_version": sklearn.__version__,
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
        },
        "integrity_note": (
            "Threshold calculated exclusively from unfiltered calibration reconstruction errors "
            "(1200-1499). anomaly_label and regime_id were not used. Evaluation windows were "
            "not inspected during calibration."
        ),
    }
    threshold_output_path.write_text(json.dumps(threshold_payload, indent=2), encoding="utf-8")

    plot_reconstruction_scores(
        time_index=time_index,
        scores=scores,
        threshold=threshold,
        split_boundaries=split_boundaries,
        output_path=figure_path,
    )

    summary_text = build_summary_markdown(
        csv_path=csv_path,
        checkpoint_path=checkpoint_path,
        scaler_path=scaler_path,
        threshold_path=threshold_output_path,
        scores_csv_path=scores_csv_path,
        figure_path=figure_path,
        feature_names=feature_names,
        checkpoint=checkpoint,
        threshold=threshold,
        stats_df=stats_df,
        splits=splits,
        scores=scores,
    )
    summary_path.write_text(summary_text, encoding="utf-8")

    return {
        "scores": scores,
        "splits": splits,
        "threshold": threshold,
        "stats_df": stats_df,
        "scores_csv_path": scores_csv_path,
        "threshold_output_path": threshold_output_path,
        "figure_path": figure_path,
        "summary_path": summary_path,
    }


def main(argv: list[str] | None = None) -> int:
    """Entry point for CLI execution."""
    try:
        args = parse_args(argv)
        result = run_scoring_pipeline(
            csv_path=args.input,
            checkpoint_path=args.checkpoint,
            scaler_path=args.scaler,
            threshold_output_path=args.threshold_output,
            reports_dir=args.reports_dir,
        )

        print(f"Python executable: {sys.executable}")
        print(f"Calibrated threshold (p99 linear, cal window): {result['threshold']:.6f}")
        print()
        print(format_stats_table(result["stats_df"]))
        print()
        print(f"Saved scores CSV:  {result['scores_csv_path']}")
        print(f"Saved threshold:   {result['threshold_output_path']}")
        print(f"Saved figure:      {result['figure_path']}")
        print(f"Saved summary:     {result['summary_path']}")
        return 0
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
