"""Offline statistical analysis of normal sensor distributions across drift regimes.

Research integrity notice:
    This script uses ``anomaly_label`` (to select normal observations where
    ``anomaly_label == 0``) and ``regime_id`` (to split observations by operating
    state) strictly for *offline diagnostic analysis*. Neither column is used as
    a predictive feature, detector input, or online adaptation signal.
"""

from __future__ import annotations

import argparse
import itertools
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from scipy.stats import ks_2samp as _scipy_ks_2samp
    from scipy.stats import wasserstein_distance as _scipy_wasserstein_distance

    STAT_BACKEND = "scipy"
except ModuleNotFoundError:  # pragma: no cover - depends on environment
    _scipy_ks_2samp = None
    _scipy_wasserstein_distance = None
    STAT_BACKEND = "numpy_exact_fallback"

DEFAULT_INPUT = Path("data/synthetic/abrupt_seed_42.csv")
DEFAULT_OUTPUT_DIR = Path("reports/distribution_analysis")
NON_SENSOR_COLUMNS = frozenset({"time_index", "anomaly_label", "regime_id"})
SEED_SUFFIX_PATTERN = re.compile(r"_seed_\d+$")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Path to input synthetic CSV (default: %(default)s).",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help=(
            "Optional output path for the statistics CSV. "
            "Defaults to reports/distribution_analysis/<prefix>_statistics.csv."
        ),
    )
    parser.add_argument(
        "--output-summary",
        type=Path,
        default=None,
        help=(
            "Optional output path for the Markdown summary. "
            "Defaults to reports/distribution_analysis/<prefix>_summary.md."
        ),
    )
    return parser.parse_args(argv)


def derive_output_prefix(csv_path: Path) -> str:
    """Strip a trailing '_seed_<digits>' suffix so outputs stay cleanly named."""
    return SEED_SUFFIX_PATTERN.sub("", csv_path.stem)


def resolve_output_paths(
    csv_path: Path,
    explicit_csv: Path | None,
    explicit_summary: Path | None,
) -> tuple[Path, Path]:
    """Resolve output paths for the statistics CSV and Markdown summary."""
    prefix = derive_output_prefix(csv_path)
    stats_path = explicit_csv or (DEFAULT_OUTPUT_DIR / f"{prefix}_statistics.csv")
    summary_path = explicit_summary or (DEFAULT_OUTPUT_DIR / f"{prefix}_summary.md")
    return stats_path, summary_path


def load_and_validate_csv(csv_path: Path) -> pd.DataFrame:
    """Load the CSV in read-only mode and validate schema and chronological order."""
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

    required_columns = {"anomaly_label", "regime_id"}
    missing = required_columns.difference(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required column(s): {', '.join(sorted(missing))}")

    if "time_index" in df.columns:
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

    if df["regime_id"].isna().any():
        raise ValueError("Column 'regime_id' contains missing values.")
    if not pd.api.types.is_integer_dtype(df["regime_id"]):
        if not pd.api.types.is_numeric_dtype(df["regime_id"]):
            raise ValueError("Column 'regime_id' must contain integer regime identifiers.")
        if not np.all(np.isfinite(df["regime_id"])) or not np.all(
            df["regime_id"] == np.floor(df["regime_id"])
        ):
            raise ValueError("Column 'regime_id' must contain integer-valued identifiers.")

    return df


def identify_sensor_columns(df: pd.DataFrame) -> list[str]:
    """Identify numeric sensor feature columns, excluding index and label columns."""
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

    return sensor_columns


def _kolmogorov_survival(lam: float) -> float:
    """Compute the Kolmogorov distribution survival function Q_KS(lam) accurately."""
    if lam <= 1e-4:
        return 1.0
    if lam > 1.18:
        total = 0.0
        for k in range(1, 1001):
            term = math.exp(-2.0 * (k * k) * (lam * lam))
            total += term if k % 2 == 1 else -term
            if term < 1e-15:
                break
        return float(min(max(2.0 * total, 0.0), 1.0))

    # Jacobi theta dual series converges rapidly for small/moderate lambda.
    prefactor = math.sqrt(2.0 * math.pi) / lam
    total = 0.0
    for k in range(1, 1001):
        odd = 2 * k - 1
        term = math.exp(-(odd * odd) * (math.pi * math.pi) / (8.0 * lam * lam))
        total += term
        if term < 1e-15:
            break
    return float(min(max(1.0 - prefactor * total, 0.0), 1.0))


def compute_ks_two_sample(sample_a: np.ndarray, sample_b: np.ndarray) -> tuple[float, float]:
    """Compute two-sample Kolmogorov-Smirnov statistic and p-value."""
    if _scipy_ks_2samp is not None:
        result = _scipy_ks_2samp(sample_a, sample_b)
        return float(result.statistic), float(result.pvalue)

    sorted_a = np.sort(sample_a)
    sorted_b = np.sort(sample_b)
    combined = np.concatenate([sorted_a, sorted_b])

    cdf_a = np.searchsorted(sorted_a, combined, side="right") / sorted_a.size
    cdf_b = np.searchsorted(sorted_b, combined, side="right") / sorted_b.size
    statistic = float(np.max(np.abs(cdf_a - cdf_b)))

    if statistic == 0.0:
        return 0.0, 1.0

    n_eff = (sorted_a.size * sorted_b.size) / (sorted_a.size + sorted_b.size)
    sqrt_n = math.sqrt(n_eff)
    # Stephens (1970) finite-sample adjustment to the asymptotic Kolmogorov argument.
    lam = (sqrt_n + 0.12 + 0.11 / sqrt_n) * statistic
    p_value = _kolmogorov_survival(lam)
    return statistic, p_value


def compute_wasserstein_1d(sample_a: np.ndarray, sample_b: np.ndarray) -> float:
    """Compute exact 1D Wasserstein-1 (Earth Mover's) distance between two samples."""
    if _scipy_wasserstein_distance is not None:
        return float(_scipy_wasserstein_distance(sample_a, sample_b))

    sorted_a = np.sort(sample_a)
    sorted_b = np.sort(sample_b)
    combined = np.concatenate([sorted_a, sorted_b])
    combined.sort()

    deltas = np.diff(combined)
    if deltas.size == 0:
        return 0.0

    cdf_a = np.searchsorted(sorted_a, combined[:-1], side="right") / sorted_a.size
    cdf_b = np.searchsorted(sorted_b, combined[:-1], side="right") / sorted_b.size
    return float(np.sum(np.abs(cdf_a - cdf_b) * deltas))


def analyze_normal_distributions(
    df: pd.DataFrame,
    sensor_columns: list[str],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compare normal sensor distributions across every ascending pair of regime IDs."""
    # Offline diagnostic filter ONLY: exclude injected anomalies (anomaly_label == 1).
    normal_df = df.loc[df["anomaly_label"] == 0].copy()
    if normal_df.empty:
        raise ValueError("No normal observations found (anomaly_label == 0).")

    normal_df["regime_id"] = normal_df["regime_id"].astype(int)
    regime_ids = sorted(int(r) for r in normal_df["regime_id"].unique())
    if len(regime_ids) < 2:
        raise ValueError(
            f"At least 2 distinct regime_id values are required among normal observations; "
            f"found {regime_ids}."
        )

    regime_frames: dict[int, pd.DataFrame] = {}
    regime_counts: dict[int, int] = {}
    for regime_id in regime_ids:
        # Boolean selection preserves chronological ordering within each regime.
        subset = normal_df.loc[normal_df["regime_id"] == regime_id]
        if len(subset) < 2:
            raise ValueError(
                f"Regime {regime_id} has fewer than 2 normal observations ({len(subset)}); "
                "cannot compute sample standard deviation."
            )
        regime_frames[regime_id] = subset
        regime_counts[regime_id] = int(len(subset))

    # Validate sensor values are finite in the normal subsets.
    for col in sensor_columns:
        col_values = normal_df[col].to_numpy(dtype=float)
        if not np.all(np.isfinite(col_values)):
            raise ValueError(
                f"Sensor column '{col}' contains NaN or infinite values among normal observations."
            )

    rows: list[dict[str, Any]] = []
    for regime_a, regime_b in itertools.combinations(regime_ids, 2):
        frame_a = regime_frames[regime_a]
        frame_b = regime_frames[regime_b]

        for sensor in sensor_columns:
            values_a = frame_a[sensor].to_numpy(dtype=float)
            values_b = frame_b[sensor].to_numpy(dtype=float)

            mean_a = float(np.mean(values_a))
            mean_b = float(np.mean(values_b))
            std_a = float(np.std(values_a, ddof=1))
            std_b = float(np.std(values_b, ddof=1))
            abs_mean_diff = abs(mean_b - mean_a)
            ks_stat, ks_p_value = compute_ks_two_sample(values_a, values_b)
            wasserstein = compute_wasserstein_1d(values_a, values_b)

            rows.append(
                {
                    "sensor": sensor,
                    "regime_a": regime_a,
                    "regime_b": regime_b,
                    "n_a": int(values_a.size),
                    "n_b": int(values_b.size),
                    "mean_a": mean_a,
                    "mean_b": mean_b,
                    "std_a": std_a,
                    "std_b": std_b,
                    "abs_mean_diff": abs_mean_diff,
                    "ks_statistic": ks_stat,
                    "ks_p_value": ks_p_value,
                    "wasserstein_distance": wasserstein,
                }
            )

    results_df = pd.DataFrame(rows)
    context = {
        "total_observations": int(len(df)),
        "normal_observations": int(len(normal_df)),
        "excluded_anomalies": int(len(df) - len(normal_df)),
        "regime_ids": regime_ids,
        "regime_counts": regime_counts,
        "n_pairs": len(list(itertools.combinations(regime_ids, 2))),
        "stat_backend": STAT_BACKEND,
    }
    return results_df, context


def format_results_table(results_df: pd.DataFrame) -> str:
    """Format the results DataFrame cleanly for terminal display."""
    display_df = results_df.copy()
    for col in ("mean_a", "mean_b", "std_a", "std_b", "abs_mean_diff", "ks_statistic", "wasserstein_distance"):
        display_df[col] = display_df[col].map(lambda v: f"{v:.4f}")
    display_df["ks_p_value"] = display_df["ks_p_value"].map(lambda v: f"{v:.3e}")

    with pd.option_context(
        "display.max_columns",
        None,
        "display.max_rows",
        None,
        "display.width",
        160,
    ):
        return display_df.to_string(index=False)


def build_markdown_summary(
    csv_path: Path,
    stats_path: Path,
    results_df: pd.DataFrame,
    context: dict[str, Any],
) -> str:
    """Generate a concise Markdown summary highlighting the largest distribution shifts."""
    ranked_w = results_df.sort_values("wasserstein_distance", ascending=False).reset_index(drop=True)
    ranked_ks = results_df.sort_values("ks_statistic", ascending=False).reset_index(drop=True)
    ranked_mean = results_df.sort_values("abs_mean_diff", ascending=False).reset_index(drop=True)

    largest_w = ranked_w.iloc[0]
    smallest_w = ranked_w.iloc[-1]
    largest_ks = ranked_ks.iloc[0]
    largest_mean = ranked_mean.iloc[0]

    regime_summary = ", ".join(
        f"`regime {rid}`: {context['regime_counts'][rid]} normal obs"
        for rid in context["regime_ids"]
    )
    backend_note = (
        "`scipy.stats` (`ks_2samp`, `wasserstein_distance`)"
        if context["stat_backend"] == "scipy"
        else "exact NumPy fallback (`scipy` was not installed in this environment)"
    )

    lines = [
        f"# Distribution Analysis Summary: `{csv_path.name}`",
        "",
        "> **Offline diagnostic notice:** `anomaly_label == 0` and `regime_id` are used strictly "
        "to inspect normal-state distribution shifts offline. Neither column is a predictive "
        "feature or input to any anomaly detector, drift detector, or adaptation procedure.",
        "",
        "## Dataset Overview",
        "",
        f"- **Input file:** `{csv_path.as_posix()}` (read-only, chronological order preserved)",
        f"- **Total observations:** {context['total_observations']}",
        f"- **Normal observations analysed:** {context['normal_observations']} "
        f"({context['excluded_anomalies']} labelled anomalies excluded)",
        f"- **Normal observations per regime:** {regime_summary}",
        f"- **Regime pairs compared:** {context['n_pairs']}",
        f"- **Statistics table:** `{stats_path.as_posix()}`",
        f"- **Statistical backend:** {backend_note}",
        "",
        "## Largest Distribution Changes",
        "",
        f"- **Largest Wasserstein distance:** `{largest_w['sensor']}` "
        f"(regime {int(largest_w['regime_a'])} vs {int(largest_w['regime_b'])}) — "
        f"**{largest_w['wasserstein_distance']:.4f}** "
        f"(mean {largest_w['mean_a']:.4f} → {largest_w['mean_b']:.4f}, "
        f"std {largest_w['std_a']:.4f} → {largest_w['std_b']:.4f})",
        f"- **Largest KS statistic:** `{largest_ks['sensor']}` "
        f"(regime {int(largest_ks['regime_a'])} vs {int(largest_ks['regime_b'])}) — "
        f"**{largest_ks['ks_statistic']:.4f}** (p = {largest_ks['ks_p_value']:.3e})",
        f"- **Largest absolute mean shift:** `{largest_mean['sensor']}` "
        f"(regime {int(largest_mean['regime_a'])} vs {int(largest_mean['regime_b'])}) — "
        f"**{largest_mean['abs_mean_diff']:.4f}**",
        f"- **Smallest Wasserstein distance:** `{smallest_w['sensor']}` "
        f"(regime {int(smallest_w['regime_a'])} vs {int(smallest_w['regime_b'])}) — "
        f"**{smallest_w['wasserstein_distance']:.4f}** "
        f"(KS = {smallest_w['ks_statistic']:.4f}, p = {smallest_w['ks_p_value']:.3e})",
        "",
        "## Ranking by Wasserstein Distance",
        "",
        "| Rank | Sensor | Regimes | Abs mean diff | Std A → B | KS stat | KS p-value | Wasserstein |",
        "| ---: | :--- | :--- | ---: | :--- | ---: | ---: | ---: |",
    ]

    for idx, row in ranked_w.iterrows():
        lines.append(
            f"| {idx + 1} | `{row['sensor']}` | {int(row['regime_a'])} vs {int(row['regime_b'])} | "
            f"{row['abs_mean_diff']:.4f} | {row['std_a']:.4f} → {row['std_b']:.4f} | "
            f"{row['ks_statistic']:.4f} | {row['ks_p_value']:.3e} | "
            f"{row['wasserstein_distance']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Interpretation Caveat",
            "",
            "A very small KS p-value only indicates strong statistical evidence that two samples "
            "were not drawn from the exact same distribution. With large sample sizes "
            "(thousands of observations per regime), even tiny, operationally negligible shifts "
            "can produce extremely small p-values. Always evaluate **effect sizes** "
            "(Wasserstein distance, KS statistic, and changes in mean and standard deviation) "
            "alongside downstream anomaly-detection impact rather than relying on p-values alone.",
            "",
        ]
    )

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Entry point for CLI execution."""
    try:
        args = parse_args(argv)
        csv_path = args.input
        stats_path, summary_path = resolve_output_paths(
            csv_path, args.output_csv, args.output_summary
        )

        df = load_and_validate_csv(csv_path)
        sensor_columns = identify_sensor_columns(df)
        results_df, context = analyze_normal_distributions(df, sensor_columns)

        stats_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        results_df.to_csv(stats_path, index=False)

        summary_text = build_markdown_summary(csv_path, stats_path, results_df, context)
        summary_path.write_text(summary_text, encoding="utf-8")

        print(
            f"Offline diagnostic complete for {csv_path} "
            f"({context['normal_observations']} normal / {context['total_observations']} total rows; "
            f"regimes={context['regime_ids']}; backend={context['stat_backend']})"
        )
        print("Note: anomaly_label and regime_id were used for offline diagnostics only.")
        print()
        print(format_results_table(results_df))
        print()
        print(f"Saved statistics CSV: {stats_path}")
        print(f"Saved summary report: {summary_path}")
        return 0
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
