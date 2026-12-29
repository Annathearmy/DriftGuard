"""Controlled multivariate streams for anomaly-detection drift experiments.

The generator deliberately separates two phenomena:
1. normal-state distribution changes (drift), and
2. labelled point anomalies injected into the stream.

This separation gives experiments known ground truth. The generated data is
synthetic and must not be described as real industrial sensor data.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

DriftType = Literal["abrupt", "gradual", "incremental", "recurring"]
FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class DriftEvent:
    """Ground-truth description of one normal-state transition.

    `start` and `end` are inclusive sample indices describing the transition
    interval. For abrupt transitions, start == end.
    """

    drift_type: str
    start: int
    end: int
    from_state: int
    to_state: int

    def to_dict(self) -> dict[str, int | str]:
        return asdict(self)


@dataclass(frozen=True)
class SyntheticStream:
    """A generated stream and its ground-truth annotations."""

    X: FloatArray
    anomaly_labels: IntArray
    regime_ids: IntArray
    drift_events: tuple[DriftEvent, ...]
    feature_names: tuple[str, ...]
    seed: int
    drift_type: str

    @property
    def n_samples(self) -> int:
        return int(self.X.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.X.shape[1])


def _state_parameters(n_features: int) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Return means and marginal standard deviations for two normal states."""
    feature_index = np.arange(n_features)
    alternating_sign = np.where(feature_index % 2 == 0, 1.0, -1.0)

    mean_0 = np.zeros(n_features, dtype=np.float64)
    mean_1 = alternating_sign * np.linspace(1.5, 2.5, n_features)
    scale_0 = np.ones(n_features, dtype=np.float64)
    scale_1 = np.linspace(0.75, 1.5, n_features, dtype=np.float64)
    return mean_0, mean_1, scale_0, scale_1


def _correlation_cholesky(n_features: int) -> FloatArray:
    """Construct a modest, positive-definite equicorrelation matrix."""
    correlation = np.full((n_features, n_features), 0.15, dtype=np.float64)
    np.fill_diagonal(correlation, 1.0)
    return np.linalg.cholesky(correlation)


def generate_synthetic_stream(
    *,
    n_samples: int = 6_000,
    n_features: int = 4,
    drift_type: DriftType = "abrupt",
    anomaly_fraction: float = 0.01,
    drift_start: int | None = None,
    transition_width: int | None = None,
    anomaly_magnitude: float = 7.0,
    seed: int = 42,
) -> SyntheticStream:
    """Generate a labelled multivariate stream with known drift and anomalies.

    Parameters
    ----------
    n_samples:
        Number of sequential observations.
    n_features:
        Number of sensor-like dimensions.
    drift_type:
        One of ``abrupt``, ``gradual``, ``incremental`` or ``recurring``.
    anomaly_fraction:
        Fraction of observations to replace with sparse point anomalies.
    drift_start:
        First transition index. Defaults to one third of the stream.
    transition_width:
        Number of samples in a gradual/incremental transition. Defaults to
        one tenth of the stream. It is ignored for abrupt and recurring drift.
    anomaly_magnitude:
        Magnitude of the injected change in one randomly selected feature,
        expressed in that feature's local standard-deviation units.
    seed:
        Random seed for reproducible generation.

    Notes
    -----
    The generated labels describe the data-generating process. They must only
    be used for evaluation, never as inputs to a drift detector or model update.
    """
    valid_drift_types = {"abrupt", "gradual", "incremental", "recurring"}
    if drift_type not in valid_drift_types:
        raise ValueError(f"drift_type must be one of {sorted(valid_drift_types)}")
    if n_samples < 100:
        raise ValueError("n_samples must be at least 100")
    if n_features < 1:
        raise ValueError("n_features must be at least 1")
    if not 0.0 <= anomaly_fraction < 0.5:
        raise ValueError("anomaly_fraction must be in [0.0, 0.5)")
    if anomaly_magnitude <= 0:
        raise ValueError("anomaly_magnitude must be positive")

    rng = np.random.default_rng(seed)
    start = n_samples // 3 if drift_start is None else int(drift_start)
    width = max(2, n_samples // 10) if transition_width is None else int(transition_width)

    if not 1 <= start < n_samples - 2:
        raise ValueError("drift_start must be between 1 and n_samples - 3")
    if width < 2:
        raise ValueError("transition_width must be at least 2")
    if start + width >= n_samples and drift_type in {"gradual", "incremental"}:
        raise ValueError("drift_start + transition_width must be less than n_samples")

    mean_0, mean_1, scale_0, scale_1 = _state_parameters(n_features)
    cholesky = _correlation_cholesky(n_features)
    time_index = np.arange(n_samples)
    regime_ids = np.zeros(n_samples, dtype=np.int64)
    drift_events: list[DriftEvent] = []

    means = np.zeros((n_samples, n_features), dtype=np.float64)
    scales = np.ones((n_samples, n_features), dtype=np.float64)

    if drift_type == "abrupt":
        regime_ids[start:] = 1
        means[:] = mean_0
        scales[:] = scale_0
        means[start:] = mean_1
        scales[start:] = scale_1
        drift_events.append(DriftEvent("abrupt", start, start, 0, 1))

    elif drift_type == "gradual":
        end = start + width
        transition_probability = np.clip((time_index - start) / width, 0.0, 1.0)
        regime_ids = (rng.random(n_samples) < transition_probability).astype(np.int64)
        regime_ids[:start] = 0
        regime_ids[end:] = 1
        means = np.where(regime_ids[:, None] == 1, mean_1, mean_0)
        scales = np.where(regime_ids[:, None] == 1, scale_1, scale_0)
        drift_events.append(DriftEvent("gradual", start, end, 0, 1))

    elif drift_type == "incremental":
        end = start + width
        progress = np.clip((time_index - start) / width, 0.0, 1.0)[:, None]
        means = mean_0 + progress * (mean_1 - mean_0)
        scales = scale_0 + progress * (scale_1 - scale_0)
        regime_ids = (time_index > end).astype(np.int64)
        drift_events.append(DriftEvent("incremental", start, end, 0, 1))

    else:  # recurring: state 0 -> state 1 -> state 0
        second_start = (2 * n_samples) // 3
        if second_start <= start:
            raise ValueError("stream is too short for the requested recurring transitions")
        regime_ids[start:second_start] = 1
        means = np.where(regime_ids[:, None] == 1, mean_1, mean_0)
        scales = np.where(regime_ids[:, None] == 1, scale_1, scale_0)
        drift_events.extend(
            [
                DriftEvent("recurring", start, start, 0, 1),
                DriftEvent("recurring", second_start, second_start, 1, 0),
            ]
        )

    # Draw correlated observations around the time-varying normal distribution.
    standard_noise = rng.normal(size=(n_samples, n_features)) @ cholesky.T
    X = means + standard_noise * scales

    # Inject sparse point anomalies after generating the normal stream.
    # Each anomaly perturbs one randomly selected feature by a large amount.
    n_anomalies = int(round(n_samples * anomaly_fraction))
    anomaly_labels = np.zeros(n_samples, dtype=np.int64)
    if n_anomalies:
        anomaly_indices = rng.choice(n_samples, size=n_anomalies, replace=False)
        anomaly_features = rng.integers(0, n_features, size=n_anomalies)
        anomaly_signs = rng.choice(np.array([-1.0, 1.0]), size=n_anomalies)
        anomaly_labels[anomaly_indices] = 1
        X[anomaly_indices, anomaly_features] += (
            anomaly_signs * anomaly_magnitude * scales[anomaly_indices, anomaly_features]
        )

    feature_names = tuple(f"sensor_{i + 1}" for i in range(n_features))
    return SyntheticStream(
        X=X.astype(np.float64, copy=False),
        anomaly_labels=anomaly_labels,
        regime_ids=regime_ids,
        drift_events=tuple(drift_events),
        feature_names=feature_names,
        seed=int(seed),
        drift_type=drift_type,
    )
