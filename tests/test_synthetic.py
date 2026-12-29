import numpy as np
import pytest

from driftguard.data import generate_synthetic_stream


@pytest.mark.parametrize("drift_type", ["abrupt", "gradual", "incremental", "recurring"])
def test_stream_shape_and_labels(drift_type: str) -> None:
    stream = generate_synthetic_stream(
        n_samples=1_000,
        n_features=5,
        drift_type=drift_type,
        anomaly_fraction=0.02,
        seed=7,
    )

    assert stream.X.shape == (1_000, 5)
    assert stream.anomaly_labels.shape == (1_000,)
    assert stream.regime_ids.shape == (1_000,)
    assert set(np.unique(stream.anomaly_labels)).issubset({0, 1})
    assert set(np.unique(stream.regime_ids)).issubset({0, 1})
    assert int(stream.anomaly_labels.sum()) == 20
    assert np.isfinite(stream.X).all()
    assert len(stream.drift_events) == (2 if drift_type == "recurring" else 1)


def test_generator_is_reproducible() -> None:
    first = generate_synthetic_stream(seed=123)
    second = generate_synthetic_stream(seed=123)

    np.testing.assert_array_equal(first.X, second.X)
    np.testing.assert_array_equal(first.anomaly_labels, second.anomaly_labels)
    np.testing.assert_array_equal(first.regime_ids, second.regime_ids)


def test_different_seeds_change_the_stream() -> None:
    first = generate_synthetic_stream(seed=1)
    second = generate_synthetic_stream(seed=2)

    assert not np.array_equal(first.X, second.X)


def test_invalid_parameters_raise_clear_errors() -> None:
    with pytest.raises(ValueError, match="n_samples"):
        generate_synthetic_stream(n_samples=50)
    with pytest.raises(ValueError, match="anomaly_fraction"):
        generate_synthetic_stream(anomaly_fraction=0.8)
    with pytest.raises(ValueError, match="drift_type"):
        generate_synthetic_stream(drift_type="unknown")  # type: ignore[arg-type]
