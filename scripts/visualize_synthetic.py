"""Visualize a synthetic DriftGuard CSV stream using its ground-truth metadata.

Note:
    ``anomaly_label``, ``regime_id``, and ``drift_events`` are strictly reserved
    for visualization and offline evaluation. They are never used as model inputs.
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
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

DEFAULT_INPUT = Path("data/synthetic/abrupt_seed_42.csv")
DEFAULT_OUTPUT_DIR = Path("reports/figures")
NON_SENSOR_COLUMNS = frozenset({"time_index", "anomaly_label", "regime_id"})

STATE_COLORS: dict[int, str] = {
    0: "#4c78a8",  # muted blue for initial operating state
    1: "#f28e2b",  # muted orange for shifted operating state
    2: "#54a24b",  # muted green if extra states appear
    3: "#e45756",  # muted red if extra states appear
}
TRANSITION_COLOR = "#9467bd"  # muted purple for gradual/incremental transitions
DRIFT_LINE_COLOR = "#222222"
RAW_SERIES_COLOR = "#5c6b73"
ROLLING_MEAN_COLOR = "#1f77b4"
ANOMALY_COLOR = "#d62728"


@dataclass(frozen=True)
class DriftEvent:
    """Validated representation of a single drift event from metadata JSON."""

    drift_type: str
    start: float
    end: float
    from_state: int
    to_state: int


@dataclass(frozen=True)
class ShadeSegment:
    """Contiguous time interval representing an operating state or transition."""

    start: float
    end: float
    kind: str  # "state" or "transition"
    state_id: int | None = None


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
        "--output",
        type=Path,
        default=None,
        help="Optional output PNG path. Defaults to reports/figures/<input_stem>.png.",
    )
    parser.add_argument(
        "--rolling-window",
        type=int,
        default=100,
        help="Window size (observations) for the overlaid rolling mean (default: %(default)s).",
    )
    return parser.parse_args(argv)


def resolve_metadata_path(csv_path: Path, explicit_metadata: Path | None) -> Path:
    """Determine the metadata JSON path associated with a synthetic CSV."""
    if explicit_metadata is not None:
        return explicit_metadata
    return csv_path.with_name(f"{csv_path.stem}_metadata.json")


def resolve_output_path(csv_path: Path, explicit_output: Path | None) -> Path:
    """Determine the output figure path for a given synthetic CSV."""
    if explicit_output is not None:
        return explicit_output
    return DEFAULT_OUTPUT_DIR / f"{csv_path.stem}.png"


def load_stream_csv(csv_path: Path) -> pd.DataFrame:
    """Load the synthetic CSV while preserving chronological ordering and integrity."""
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

    required_columns = {"time_index", "anomaly_label"}
    missing = required_columns.difference(df.columns)
    if missing:
        missing_str = ", ".join(sorted(missing))
        raise ValueError(f"CSV is missing required column(s): {missing_str}")

    if df["time_index"].isna().any():
        raise ValueError("Column 'time_index' contains missing values.")
    if not pd.api.types.is_numeric_dtype(df["time_index"]):
        raise ValueError("Column 'time_index' must be numeric.")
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
    """Identify numeric sensor feature columns, excluding index and ground-truth labels."""
    sensor_columns = [col for col in df.columns if col not in NON_SENSOR_COLUMNS]
    if not sensor_columns:
        raise ValueError(
            "No sensor columns found after excluding "
            f"{sorted(NON_SENSOR_COLUMNS)}."
        )

    non_numeric = [col for col in sensor_columns if not pd.api.types.is_numeric_dtype(df[col])]
    if non_numeric:
        raise ValueError(
            f"Sensor column(s) must be numeric, found non-numeric: {', '.join(non_numeric)}"
        )

    return sensor_columns


def load_metadata(metadata_path: Path) -> tuple[dict[str, Any], list[DriftEvent]]:
    """Load and validate metadata JSON and its drift event definitions."""
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata JSON file not found: {metadata_path}")
    if not metadata_path.is_file():
        raise ValueError(f"Metadata path is not a file: {metadata_path}")

    try:
        raw_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in metadata file '{metadata_path}': {exc}") from exc

    if not isinstance(raw_metadata, dict):
        raise ValueError(f"Metadata root must be a JSON object: {metadata_path}")

    raw_events = raw_metadata.get("drift_events")
    if not isinstance(raw_events, list):
        raise ValueError("Metadata JSON must contain a 'drift_events' list.")

    required_keys = {"start", "end", "from_state", "to_state"}
    events: list[DriftEvent] = []
    for idx, entry in enumerate(raw_events):
        if not isinstance(entry, dict):
            raise ValueError(f"drift_events[{idx}] must be a JSON object.")
        missing = required_keys.difference(entry)
        if missing:
            raise ValueError(
                f"drift_events[{idx}] is missing required key(s): {', '.join(sorted(missing))}"
            )
        start = float(entry["start"])
        end = float(entry["end"])
        if end < start:
            raise ValueError(
                f"drift_events[{idx}] has end ({end}) < start ({start})."
            )
        events.append(
            DriftEvent(
                drift_type=str(entry.get("drift_type", raw_metadata.get("drift_type", "unknown"))),
                start=start,
                end=end,
                from_state=int(entry["from_state"]),
                to_state=int(entry["to_state"]),
            )
        )

    events.sort(key=lambda event: (event.start, event.end))
    return raw_metadata, events


def build_state_segments(
    events: list[DriftEvent],
    x_min: float,
    x_max: float,
) -> list[ShadeSegment]:
    """Convert ordered drift events into contiguous background-shading segments."""
    if not events:
        return [ShadeSegment(start=x_min, end=x_max, kind="state", state_id=0)]

    segments: list[ShadeSegment] = []
    current_pos = x_min
    current_state = events[0].from_state

    for event in events:
        event_start = max(x_min, min(event.start, x_max))
        event_end = max(x_min, min(event.end, x_max))

        if event_start > current_pos:
            segments.append(
                ShadeSegment(
                    start=current_pos,
                    end=event_start,
                    kind="state",
                    state_id=current_state,
                )
            )

        if event_end > event_start:
            segments.append(
                ShadeSegment(
                    start=event_start,
                    end=event_end,
                    kind="transition",
                )
            )

        current_pos = max(current_pos, event_end)
        current_state = event.to_state

    if current_pos < x_max:
        segments.append(
            ShadeSegment(
                start=current_pos,
                end=x_max,
                kind="state",
                state_id=current_state,
            )
        )

    return segments


def get_state_color(state_id: int) -> str:
    """Return a consistent muted color for an operating state ID."""
    fallback_palette = list(STATE_COLORS.values())
    return STATE_COLORS.get(state_id, fallback_palette[state_id % len(fallback_palette)])


def apply_drift_overlays(
    ax: plt.Axes,
    segments: list[ShadeSegment],
    events: list[DriftEvent],
) -> None:
    """Shade operating states/transitions and draw vertical dashed drift markers."""
    for seg in segments:
        if seg.kind == "transition":
            ax.axvspan(
                seg.start,
                seg.end,
                color=TRANSITION_COLOR,
                alpha=0.14,
                linewidth=0,
                zorder=0,
            )
        elif seg.state_id is not None:
            ax.axvspan(
                seg.start,
                seg.end,
                color=get_state_color(seg.state_id),
                alpha=0.10,
                linewidth=0,
                zorder=0,
            )

    marked_positions: set[float] = set()
    for event in events:
        for pos in (event.start, event.end):
            if pos not in marked_positions:
                ax.axvline(
                    pos,
                    color=DRIFT_LINE_COLOR,
                    linestyle="--",
                    linewidth=1.2,
                    alpha=0.85,
                    zorder=2,
                )
                marked_positions.add(pos)


def build_state_legend_handles(
    segments: list[ShadeSegment],
    events: list[DriftEvent],
) -> list[Patch | Line2D]:
    """Build deduplicated legend handles for operating states and drift boundaries."""
    handles: list[Patch | Line2D] = []
    seen_states: set[int] = set()
    has_transition = False

    for seg in segments:
        if seg.kind == "transition":
            has_transition = True
        elif seg.state_id is not None and seg.state_id not in seen_states:
            seen_states.add(seg.state_id)
            label = (
                f"State {seg.state_id} (initial)"
                if events and seg.state_id == events[0].from_state
                else f"State {seg.state_id}"
            )
            handles.append(
                Patch(
                    facecolor=get_state_color(seg.state_id),
                    edgecolor="none",
                    alpha=0.25,
                    label=label,
                )
            )

    if has_transition:
        handles.append(
            Patch(
                facecolor=TRANSITION_COLOR,
                edgecolor="none",
                alpha=0.28,
                label="Drift transition",
            )
        )

    if events:
        has_interval = any(event.end > event.start for event in events)
        drift_label = "Drift start / end" if has_interval else "Drift event"
        handles.append(
            Line2D(
                [0],
                [0],
                color=DRIFT_LINE_COLOR,
                linestyle="--",
                linewidth=1.2,
                label=drift_label,
            )
        )

    return handles


def plot_synthetic_stream(
    df: pd.DataFrame,
    sensor_columns: list[str],
    metadata: dict[str, Any],
    events: list[DriftEvent],
    output_path: Path,
    rolling_window: int,
) -> None:
    """Create vertically stacked sensor plots plus ground-truth anomaly subplot."""
    time_index = df["time_index"]
    x_min = float(time_index.iloc[0])
    x_max = float(time_index.iloc[-1])
    segments = build_state_segments(events, x_min, x_max)

    n_sensors = len(sensor_columns)
    n_rows = n_sensors + 1
    height_ratios = [*([1.0] * n_sensors), 0.55]

    fig, axes = plt.subplots(
        nrows=n_rows,
        ncols=1,
        sharex=True,
        figsize=(13, 2.35 * n_sensors + 1.9),
        gridspec_kw={"height_ratios": height_ratios},
    )

    for ax, col in zip(axes[:-1], sensor_columns, strict=True):
        series = df[col]
        rolling_mean = series.rolling(window=rolling_window, min_periods=1).mean()

        apply_drift_overlays(ax, segments, events)
        ax.plot(
            time_index,
            series,
            color=RAW_SERIES_COLOR,
            linewidth=0.45,
            alpha=0.55,
            label="Raw reading",
            zorder=1,
        )
        ax.plot(
            time_index,
            rolling_mean,
            color=ROLLING_MEAN_COLOR,
            linewidth=1.5,
            label=f"{rolling_window}-obs rolling mean",
            zorder=3,
        )

        ax.set_ylabel(col, fontsize=10)
        ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)
        ax.legend(loc="upper right", fontsize=8, frameon=True, framealpha=0.9)

    anomaly_ax = axes[-1]
    anomaly_labels = df["anomaly_label"].astype(int)
    apply_drift_overlays(anomaly_ax, segments, events)
    anomaly_ax.fill_between(
        time_index,
        0,
        anomaly_labels,
        step="post",
        color=ANOMALY_COLOR,
        alpha=0.75,
        label="anomaly_label (ground truth)",
        zorder=3,
    )
    anomaly_ax.step(
        time_index,
        anomaly_labels,
        where="post",
        color=ANOMALY_COLOR,
        linewidth=0.9,
        zorder=3,
    )
    anomaly_ax.set_ylim(-0.08, 1.5)
    anomaly_ax.set_yticks([0, 1])
    anomaly_ax.set_ylabel("Anomaly\nlabel", fontsize=10)
    anomaly_ax.set_xlabel("Time index (chronological observation)", fontsize=10.5)
    anomaly_ax.set_xlim(x_min, x_max)
    anomaly_ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)
    anomaly_ax.legend(loc="upper right", fontsize=8, frameon=True, framealpha=0.9)

    drift_type = str(metadata.get("drift_type", "unknown")).capitalize()
    seed = metadata.get("seed", "unknown")
    n_samples = len(df)
    anomaly_count = int(anomaly_labels.sum())
    title = (
        f"DriftGuard Synthetic Stream — {drift_type} Drift "
        f"(seed={seed}, n={n_samples}, anomalies={anomaly_count})"
    )
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.985)

    state_handles = build_state_legend_handles(segments, events)
    if state_handles:
        fig.legend(
            handles=state_handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.945),
            ncol=len(state_handles),
            fontsize=9,
            frameon=True,
            framealpha=0.92,
        )

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.91))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    """Entry point for CLI execution."""
    try:
        args = parse_args(argv)
        if args.rolling_window < 1:
            raise ValueError(
                f"--rolling-window must be at least 1, got {args.rolling_window}."
            )

        csv_path = args.input
        metadata_path = resolve_metadata_path(csv_path, args.metadata)
        output_path = resolve_output_path(csv_path, args.output)

        df = load_stream_csv(csv_path)
        sensor_columns = identify_sensor_columns(df)
        metadata, events = load_metadata(metadata_path)

        plot_synthetic_stream(
            df=df,
            sensor_columns=sensor_columns,
            metadata=metadata,
            events=events,
            output_path=output_path,
            rolling_window=args.rolling_window,
        )

        print(f"Loaded stream:  {csv_path} ({len(df)} rows, {len(sensor_columns)} sensors)")
        print(f"Loaded metadata:{metadata_path} ({len(events)} drift event(s))")
        print(f"Saved figure:   {output_path}")
        return 0
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
