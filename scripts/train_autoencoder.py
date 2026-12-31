"""Module 4.2: Train the static PyTorch Autoencoder baseline on normal-regime data.

Research integrity notice:
    - Sensor features are automatically selected after excluding ``time_index``,
      ``anomaly_label``, and ``regime_id``.
    - ``StandardScaler`` and the ``Autoencoder`` are fitted *exclusively* on the
      initial training window (default observations ``0-1199``).
    - Calibration (``1200-1499``), pre-drift evaluation (``1500-1999``), and
      post-drift evaluation (``2000-5999``) windows are strictly untouched: no
      transformation, validation, early stopping, thresholding, or tuning is
      performed on them in this module.
    - Synthetic anomalies inside the training window are NOT removed using
      ``anomaly_label`` because this is an unsupervised baseline.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from dataclasses import dataclass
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
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from driftguard.models import Autoencoder  # noqa: E402

DEFAULT_INPUT = Path("data/synthetic/abrupt_seed_42.csv")
DEFAULT_ARTIFACTS_DIR = Path("artifacts/autoencoder")
DEFAULT_REPORTS_DIR = Path("reports/autoencoder")

DEFAULT_TRAIN_END = 1200
DEFAULT_CALIBRATION_END = 1500
DEFAULT_HIDDEN_DIM = 8
DEFAULT_LATENT_DIM = 2

DEFAULT_EPOCHS = 100
DEFAULT_BATCH_SIZE = 64
DEFAULT_LEARNING_RATE = 0.001
DEFAULT_SEED = 42

NON_SENSOR_COLUMNS = frozenset({"time_index", "anomaly_label", "regime_id"})


@dataclass(frozen=True)
class SplitBoundaries:
    """Validated chronological boundaries (start inclusive, end exclusive except *_inclusive)."""

    train_start: int
    train_end_exclusive: int
    calibration_end_exclusive: int
    drift_start: int
    drift_end: int
    stream_end_inclusive: int

    def to_dict(self) -> dict[str, int]:
        """Return a JSON-serializable summary using inclusive ranges."""
        return {
            "train_start": self.train_start,
            "train_end_inclusive": self.train_end_exclusive - 1,
            "calibration_start": self.train_end_exclusive,
            "calibration_end_inclusive": self.calibration_end_exclusive - 1,
            "pre_drift_eval_start": self.calibration_end_exclusive,
            "pre_drift_eval_end_inclusive": self.drift_start - 1,
            "post_drift_eval_start": self.drift_start,
            "post_drift_eval_end_inclusive": self.stream_end_inclusive,
            "drift_start": self.drift_start,
            "drift_end": self.drift_end,
        }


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
        "--artifacts-dir",
        type=Path,
        default=DEFAULT_ARTIFACTS_DIR,
        help="Directory for checkpoint, scaler, and config JSON (default: %(default)s).",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=DEFAULT_REPORTS_DIR,
        help="Directory for training history CSV, loss plot, and summary (default: %(default)s).",
    )
    parser.add_argument(
        "--train-end",
        type=int,
        default=DEFAULT_TRAIN_END,
        help="Exclusive upper bound on time_index for training window (default: %(default)s).",
    )
    parser.add_argument(
        "--calibration-end",
        type=int,
        default=DEFAULT_CALIBRATION_END,
        help="Exclusive upper bound on time_index for calibration window (default: %(default)s).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_EPOCHS,
        help="Number of training epochs (default: %(default)s).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Mini-batch size for the training DataLoader (default: %(default)s).",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=DEFAULT_LEARNING_RATE,
        help="Adam optimizer learning rate (default: %(default)s).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed for Python, NumPy, and PyTorch (default: %(default)s).",
    )
    return parser.parse_args(argv)


def resolve_metadata_path(csv_path: Path, explicit_metadata: Path | None) -> Path:
    """Resolve the metadata JSON path associated with the input CSV."""
    if explicit_metadata is not None:
        return explicit_metadata
    return csv_path.with_name(f"{csv_path.stem}_metadata.json")


def set_random_seeds(seed: int) -> None:
    """Set Python, NumPy, and PyTorch random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def validate_training_config(
    epochs: int,
    batch_size: int,
    learning_rate: float,
) -> None:
    """Validate training hyperparameters before running."""
    if epochs < 1:
        raise ValueError(f"epochs must be at least 1; got {epochs}.")
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1; got {batch_size}.")
    if not math.isfinite(learning_rate) or learning_rate <= 0.0:
        raise ValueError(f"learning_rate must be finite and positive; got {learning_rate}.")


def load_stream_csv(csv_path: Path) -> pd.DataFrame:
    """Load the synthetic CSV in read-only mode and validate schema and chronological order."""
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
    """Identify numeric sensor columns in CSV order, excluding index and label columns."""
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

    ordered = sorted(drift_events, key=lambda e: (int(e["start"]), int(e["end"])))
    return metadata, int(ordered[0]["start"]), int(ordered[0]["end"])


def validate_and_extract_training_window(
    df: pd.DataFrame,
    sensor_columns: list[str],
    train_end_exclusive: int,
    calibration_end_exclusive: int,
    drift_start: int,
    drift_end: int,
) -> tuple[pd.DataFrame, SplitBoundaries, int]:
    """Validate all chronological split boundaries and return ONLY the training features.

    Returns:
        Tuple of ``(X_train_df, boundaries, training_anomaly_count_diagnostic)``.
        The anomaly count is reported purely as an offline diagnostic note; no
        observations are ever removed from ``X_train_df``.
    """
    t_min = int(df["time_index"].iloc[0])
    t_max = int(df["time_index"].iloc[-1])

    if train_end_exclusive <= t_min:
        raise ValueError(
            f"train_end ({train_end_exclusive}) must be greater than first time_index ({t_min})."
        )
    if calibration_end_exclusive <= train_end_exclusive:
        raise ValueError(
            f"calibration_end ({calibration_end_exclusive}) must be strictly greater than "
            f"train_end ({train_end_exclusive})."
        )
    if drift_start <= calibration_end_exclusive:
        raise ValueError(
            f"Initial drift (t={drift_start}) must occur strictly after training "
            f"({t_min}-{train_end_exclusive - 1}) and calibration "
            f"({train_end_exclusive}-{calibration_end_exclusive - 1}) windows "
            "to prevent drift leakage and keep pre-drift evaluation non-empty."
        )
    if drift_start > t_max:
        raise ValueError(
            f"Initial drift (t={drift_start}) must lie within stream range [{t_min}, {t_max}]."
        )

    train_mask = df["time_index"] < train_end_exclusive
    cal_mask = (df["time_index"] >= train_end_exclusive) & (
        df["time_index"] < calibration_end_exclusive
    )
    pre_mask = (df["time_index"] >= calibration_end_exclusive) & (
        df["time_index"] < drift_start
    )
    post_mask = df["time_index"] >= drift_start

    if not train_mask.any():
        raise ValueError("Training window is empty.")
    if not cal_mask.any():
        raise ValueError("Calibration window is empty.")
    if not pre_mask.any():
        raise ValueError("Pre-drift evaluation window is empty.")
    if not post_mask.any():
        raise ValueError("Post-drift evaluation window is empty.")

    train_slice = df.loc[train_mask]
    forbidden = NON_SENSOR_COLUMNS.intersection(sensor_columns)
    if forbidden:
        raise ValueError(
            f"Non-sensor column(s) cannot be used for training: {', '.join(sorted(forbidden))}"
        )

    X_train_df = train_slice[sensor_columns].copy()
    train_anomaly_count = int(train_slice["anomaly_label"].sum())

    boundaries = SplitBoundaries(
        train_start=int(train_slice["time_index"].iloc[0]),
        train_end_exclusive=train_end_exclusive,
        calibration_end_exclusive=calibration_end_exclusive,
        drift_start=drift_start,
        drift_end=drift_end,
        stream_end_inclusive=t_max,
    )
    return X_train_df, boundaries, train_anomaly_count


def fit_and_transform_training_scaler(
    X_train_df: pd.DataFrame,
    sensor_columns: list[str],
) -> tuple[StandardScaler, np.ndarray]:
    """Fit StandardScaler exclusively on training features and transform only training data."""
    forbidden = NON_SENSOR_COLUMNS.intersection(X_train_df.columns)
    if forbidden:
        raise ValueError(
            f"Non-sensor column(s) must not be passed to scaler: {', '.join(sorted(forbidden))}"
        )
    if list(X_train_df.columns) != list(sensor_columns):
        raise ValueError("Training feature order does not match sensor_columns.")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_df.to_numpy(dtype=np.float64))
    if not np.all(np.isfinite(X_train_scaled)):
        raise ValueError("Scaled training data contains NaN or infinite values.")
    return scaler, X_train_scaled


def train_autoencoder(
    X_train_scaled: np.ndarray,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    seed: int = DEFAULT_SEED,
    hidden_dim: int = DEFAULT_HIDDEN_DIM,
    latent_dim: int = DEFAULT_LATENT_DIM,
) -> tuple[Autoencoder, list[dict[str, float | int]]]:
    """Train the Autoencoder on standardized training observations using CPU Adam + MSE."""
    validate_training_config(epochs=epochs, batch_size=batch_size, learning_rate=learning_rate)
    if X_train_scaled.ndim != 2 or X_train_scaled.shape[0] == 0:
        raise ValueError(
            f"X_train_scaled must be a non-empty 2D array; got shape {X_train_scaled.shape}."
        )
    if not np.all(np.isfinite(X_train_scaled)):
        raise ValueError("X_train_scaled contains NaN or infinite values.")

    set_random_seeds(seed)
    device = torch.device("cpu")

    input_dim = int(X_train_scaled.shape[1])
    model = Autoencoder(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        latent_dim=latent_dim,
    ).to(device)

    train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32, device=device)
    dataset = TensorDataset(train_tensor)
    loader_generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=loader_generator,
    )

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    history: list[dict[str, float | int]] = []
    model.train()

    n_samples = len(dataset)
    for epoch in range(1, epochs + 1):
        running_loss = 0.0
        for (batch_x,) in loader:
            optimizer.zero_grad()
            reconstructed = model(batch_x)
            loss = criterion(reconstructed, batch_x)
            loss_value = float(loss.item())
            if not math.isfinite(loss_value):
                raise ValueError(f"Non-finite training loss encountered at epoch {epoch}: {loss_value}")
            loss.backward()
            optimizer.step()
            running_loss += loss_value * batch_x.size(0)

        epoch_loss = running_loss / n_samples
        if not math.isfinite(epoch_loss):
            raise ValueError(f"Non-finite average epoch loss at epoch {epoch}: {epoch_loss}")
        history.append({"epoch": epoch, "train_loss": float(epoch_loss)})

    model.eval()
    return model, history


def save_scaler_npz(
    scaler: StandardScaler,
    sensor_columns: list[str],
    output_path: Path,
) -> None:
    """Save fitted StandardScaler parameters and feature order as an .npz archive."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_path,
        mean=np.asarray(scaler.mean_, dtype=np.float64),
        scale=np.asarray(scaler.scale_, dtype=np.float64),
        var=np.asarray(scaler.var_, dtype=np.float64),
        n_samples_seen=np.asarray([int(scaler.n_samples_seen_)], dtype=np.int64),
        feature_names=np.asarray(sensor_columns, dtype=str),
    )


def plot_training_loss(
    history: list[dict[str, float | int]],
    metadata: dict[str, Any],
    output_path: Path,
) -> None:
    """Save the epoch-by-epoch average MSE training loss curve."""
    epochs = [int(row["epoch"]) for row in history]
    losses = [float(row["train_loss"]) for row in history]

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.plot(epochs, losses, color="#1f77b4", linewidth=2.0, label="Average training MSE loss")
    ax.scatter([epochs[0], epochs[-1]], [losses[0], losses[-1]], color="#d62728", s=28, zorder=4)
    ax.annotate(
        f"Start: {losses[0]:.4f}",
        xy=(epochs[0], losses[0]),
        xytext=(10, -4),
        textcoords="offset points",
        fontsize=8.5,
    )
    ax.annotate(
        f"End: {losses[-1]:.4f}",
        xy=(epochs[-1], losses[-1]),
        xytext=(-68, 10),
        textcoords="offset points",
        fontsize=8.5,
    )

    drift_type = str(metadata.get("drift_type", "unknown")).capitalize()
    seed = metadata.get("seed", "unknown")
    ax.set_title(
        f"Autoencoder Training Loss — {drift_type} Drift Dataset (seed={seed})",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlabel("Epoch", fontsize=10.5)
    ax.set_ylabel("Mean Squared Error (standardized space)", fontsize=10.5)
    ax.set_xlim(1, epochs[-1])
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", fontsize=9, frameon=True)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def build_training_summary(
    csv_path: Path,
    metadata_path: Path,
    checkpoint_path: Path,
    scaler_path: Path,
    config_path: Path,
    history_path: Path,
    loss_plot_path: Path,
    sensor_columns: list[str],
    boundaries: SplitBoundaries,
    model: Autoencoder,
    training_config: dict[str, Any],
    scaler: StandardScaler,
    train_anomaly_count: int,
    history: list[dict[str, float | int]],
) -> str:
    """Create a concise Markdown summary of the training run."""
    n_train = boundaries.train_end_exclusive - boundaries.train_start
    initial_loss = float(history[0]["train_loss"])
    final_loss = float(history[-1]["train_loss"])
    min_loss = min(float(row["train_loss"]) for row in history)
    reduction_pct = (
        100.0 * (initial_loss - final_loss) / initial_loss if initial_loss > 0 else float("nan")
    )
    param_count = sum(p.numel() for p in model.parameters())

    means_str = ", ".join(
        f"`{col}`: {m:.4f}" for col, m in zip(sensor_columns, scaler.mean_, strict=True)
    )
    scales_str = ", ".join(
        f"`{col}`: {s:.4f}" for col, s in zip(sensor_columns, scaler.scale_, strict=True)
    )

    lines = [
        f"# Autoencoder Training Summary: `{csv_path.name}`",
        "",
        "> **Scope & Integrity Notice:** This module performs *training only* on the initial "
        "chronological training window (`0–1199`). `time_index`, `anomaly_label`, and `regime_id` "
        "were excluded from scaling and model fitting. Calibration, anomaly-threshold selection, "
        "and pre-/post-drift evaluation are deliberately deferred to later modules.",
        "",
        "## 1. Dataset & Chronological Split",
        "",
        f"- **Input CSV:** `{csv_path.as_posix()}` (read-only, chronological order preserved)",
        f"- **Metadata JSON:** `{metadata_path.as_posix()}`",
        f"- **Sensor features ({len(sensor_columns)}):** {', '.join(f'`{c}`' for c in sensor_columns)}",
        f"- **Training window:** `{boundaries.train_start}–{boundaries.train_end_exclusive - 1}` "
        f"({n_train} observations) — **used for StandardScaler fit & model training**",
        f"- **Calibration window:** `{boundaries.train_end_exclusive}–"
        f"{boundaries.calibration_end_exclusive - 1}` — untouched in this module",
        f"- **Pre-drift evaluation window:** `{boundaries.calibration_end_exclusive}–"
        f"{boundaries.drift_start - 1}` — untouched in this module",
        f"- **Post-drift evaluation window:** `{boundaries.drift_start}–"
        f"{boundaries.stream_end_inclusive}` — untouched in this module",
        f"- **Validated drift boundary (metadata):** `t = {boundaries.drift_start}`",
        f"- **Training contamination (offline diagnostic only):** {train_anomaly_count} "
        f"synthetic anomalies ({100.0 * train_anomaly_count / n_train:.2f}%) were present in the "
        "training window and were **not** removed before fitting.",
        "",
        "## 2. Preprocessing (`StandardScaler`)",
        "",
        "- Fitted exclusively on training observations (feature order preserved).",
        f"- Fitted means: {means_str}",
        f"- Fitted standard deviations: {scales_str}",
        "",
        "## 3. Model & Training Configuration",
        "",
        f"- **Model:** `driftguard.models.Autoencoder("
        f"input_dim={model.input_dim}, hidden_dim={model.hidden_dim}, "
        f"latent_dim={model.latent_dim})` ({param_count} trainable parameters)",
        "- **Encoder:** `Linear(4, 8) → ReLU → Linear(8, 2)`",
        "- **Decoder:** `Linear(2, 8) → ReLU → Linear(8, 4)` (linear output layer)",
        f"- **Epochs:** {training_config['epochs']} (no early stopping)",
        f"- **Batch size:** {training_config['batch_size']} (training DataLoader shuffled with fixed seed)",
        f"- **Optimizer:** {training_config['optimizer']} (`lr={training_config['learning_rate']}`)",
        f"- **Loss:** {training_config['loss']}",
        f"- **Device:** `{training_config['device']}`",
        f"- **Random seed:** `{training_config['seed']}` (Python, NumPy, PyTorch, DataLoader generator)",
        "",
        "## 4. Training Loss Summary (Measured)",
        "",
        f"- **Epoch 1 average MSE:** `{initial_loss:.6f}`",
        f"- **Final epoch ({training_config['epochs']}) average MSE:** `{final_loss:.6f}`",
        f"- **Minimum average MSE observed:** `{min_loss:.6f}`",
        f"- **Relative reduction (epoch 1 → final):** `{reduction_pct:.1f}%`",
        "",
        "## 5. Saved Artifacts",
        "",
        f"- Checkpoint: `{checkpoint_path.as_posix()}`",
        f"- Scaler parameters: `{scaler_path.as_posix()}`",
        f"- Run config JSON: `{config_path.as_posix()}`",
        f"- Training history CSV: `{history_path.as_posix()}`",
        f"- Training loss plot: `{loss_plot_path.as_posix()}`",
        "",
        "## 6. Deferred Steps",
        "",
        "- Anomaly threshold calibration using window `1200–1499`.",
        "- Pre-drift (`1500–1999`) and post-drift (`2000–5999`) anomaly evaluation.",
        "",
    ]

    return "\n".join(lines)


def run_training_pipeline(
    csv_path: Path,
    metadata_path: Path,
    artifacts_dir: Path,
    reports_dir: Path,
    train_end: int = DEFAULT_TRAIN_END,
    calibration_end: int = DEFAULT_CALIBRATION_END,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Execute the full Module 4.2 training pipeline and persist all artifacts."""
    validate_training_config(epochs=epochs, batch_size=batch_size, learning_rate=learning_rate)

    df = load_stream_csv(csv_path)
    sensor_columns = identify_sensor_columns(df)
    metadata, drift_start, drift_end = load_drift_metadata(metadata_path)

    X_train_df, boundaries, train_anomaly_count = validate_and_extract_training_window(
        df=df,
        sensor_columns=sensor_columns,
        train_end_exclusive=train_end,
        calibration_end_exclusive=calibration_end,
        drift_start=drift_start,
        drift_end=drift_end,
    )

    scaler, X_train_scaled = fit_and_transform_training_scaler(X_train_df, sensor_columns)
    model, history = train_autoencoder(
        X_train_scaled=X_train_scaled,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        seed=seed,
        hidden_dim=DEFAULT_HIDDEN_DIM,
        latent_dim=DEFAULT_LATENT_DIM,
    )

    stem = csv_path.stem
    checkpoint_path = artifacts_dir / f"{stem}_checkpoint.pt"
    scaler_path = artifacts_dir / f"{stem}_scaler.npz"
    config_path = artifacts_dir / f"{stem}_config.json"

    history_path = reports_dir / f"{stem}_training_history.csv"
    loss_plot_path = reports_dir / f"{stem}_training_loss.png"
    summary_path = reports_dir / f"{stem}_training_summary.md"

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    save_scaler_npz(scaler, sensor_columns, scaler_path)

    training_config: dict[str, Any] = {
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "optimizer": "Adam",
        "learning_rate": float(learning_rate),
        "loss": "MSELoss",
        "device": "cpu",
        "seed": int(seed),
        "shuffle_train_loader": True,
        "early_stopping": False,
    }
    architecture_dict = {
        "input_dim": int(model.input_dim),
        "hidden_dim": int(model.hidden_dim),
        "latent_dim": int(model.latent_dim),
    }
    scaler_params = {
        "mean": [float(v) for v in scaler.mean_],
        "scale": [float(v) for v in scaler.scale_],
        "var": [float(v) for v in scaler.var_],
        "n_samples_seen": int(scaler.n_samples_seen_),
    }

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "architecture": architecture_dict,
        "feature_names": list(sensor_columns),
        "training_config": training_config,
        "seed": int(seed),
        "scaler_path": scaler_path.as_posix(),
        "scaler_params": scaler_params,
        "split_boundaries": boundaries.to_dict(),
        "final_train_loss": float(history[-1]["train_loss"]),
    }
    torch.save(checkpoint, checkpoint_path)

    config_payload = {
        "input_csv": csv_path.as_posix(),
        "metadata_json": metadata_path.as_posix(),
        "drift_type": metadata.get("drift_type", "unknown"),
        "feature_names": list(sensor_columns),
        "architecture": architecture_dict,
        "training_config": training_config,
        "split_boundaries": boundaries.to_dict(),
        "training_anomaly_count_diagnostic": int(train_anomaly_count),
        "scaler_path": scaler_path.as_posix(),
        "checkpoint_path": checkpoint_path.as_posix(),
        "scaler_params": scaler_params,
        "initial_train_loss": float(history[0]["train_loss"]),
        "final_train_loss": float(history[-1]["train_loss"]),
        "min_train_loss": float(min(row["train_loss"] for row in history)),
        "environment": {
            "python_executable": sys.executable,
            "python_version": sys.version.split()[0],
            "torch_version": torch.__version__,
            "sklearn_version": sklearn.__version__,
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
        },
        "integrity_note": (
            "anomaly_label and regime_id were excluded from scaling and training. "
            "Training anomalies were not removed. Calibration and evaluation windows were untouched."
        ),
    }
    config_path.write_text(json.dumps(config_payload, indent=2), encoding="utf-8")

    history_df = pd.DataFrame(history)
    history_df.to_csv(history_path, index=False)

    plot_training_loss(history, metadata, loss_plot_path)

    summary_text = build_training_summary(
        csv_path=csv_path,
        metadata_path=metadata_path,
        checkpoint_path=checkpoint_path,
        scaler_path=scaler_path,
        config_path=config_path,
        history_path=history_path,
        loss_plot_path=loss_plot_path,
        sensor_columns=sensor_columns,
        boundaries=boundaries,
        model=model,
        training_config=training_config,
        scaler=scaler,
        train_anomaly_count=train_anomaly_count,
        history=history,
    )
    summary_path.write_text(summary_text, encoding="utf-8")

    return {
        "checkpoint_path": checkpoint_path,
        "scaler_path": scaler_path,
        "config_path": config_path,
        "history_path": history_path,
        "loss_plot_path": loss_plot_path,
        "summary_path": summary_path,
        "boundaries": boundaries,
        "sensor_columns": sensor_columns,
        "train_anomaly_count": train_anomaly_count,
        "initial_train_loss": float(history[0]["train_loss"]),
        "final_train_loss": float(history[-1]["train_loss"]),
    }


def main(argv: list[str] | None = None) -> int:
    """Entry point for CLI execution."""
    try:
        args = parse_args(argv)
        csv_path = args.input
        metadata_path = resolve_metadata_path(csv_path, args.metadata)

        result = run_training_pipeline(
            csv_path=csv_path,
            metadata_path=metadata_path,
            artifacts_dir=args.artifacts_dir,
            reports_dir=args.reports_dir,
            train_end=args.train_end,
            calibration_end=args.calibration_end,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            seed=args.seed,
        )

        b: SplitBoundaries = result["boundaries"]
        print(f"Loaded stream:     {csv_path} (sensors={result['sensor_columns']})")
        print(
            f"Split bounds:      train={b.train_start}-{b.train_end_exclusive - 1}, "
            f"cal={b.train_end_exclusive}-{b.calibration_end_exclusive - 1}, "
            f"pre={b.calibration_end_exclusive}-{b.drift_start - 1}, "
            f"post={b.drift_start}-{b.stream_end_inclusive}"
        )
        print(
            f"Training losses:   epoch 1={result['initial_train_loss']:.6f}, "
            f"final={result['final_train_loss']:.6f}; "
            f"training anomalies (not removed)={result['train_anomaly_count']}"
        )
        print(f"Saved checkpoint:  {result['checkpoint_path']}")
        print(f"Saved scaler:      {result['scaler_path']}")
        print(f"Saved config:      {result['config_path']}")
        print(f"Saved history:     {result['history_path']}")
        print(f"Saved loss plot:   {result['loss_plot_path']}")
        print(f"Saved summary:     {result['summary_path']}")
        return 0
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
