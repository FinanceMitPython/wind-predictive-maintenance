import numpy as np
import pytest

from windpm.models import DETECTORS, make_detector, smooth


def _correlated(n, rng):
    """Three sensors driven by one latent variable, plus noise."""
    latent = rng.uniform(-1, 1, n)
    return np.column_stack([latent, 2 * latent, -latent]) + rng.normal(0, 0.05, (n, 3))


def test_smooth_is_causal():
    x = np.array([0, 0, 0, 6, 0, 0, 0, 0, 0], dtype=float)
    s = smooth(x, window=3)
    assert s[:3].tolist() == [0, 0, 0]
    assert s[3] == pytest.approx(2.0)


@pytest.mark.parametrize("name", list(DETECTORS))
def test_detector_threshold_gives_few_alarms_on_normal_data(name):
    rng = np.random.default_rng(1)
    det = make_detector(name).fit(_correlated(3000, rng))
    _, flags = det.predict(_correlated(1000, rng))
    assert det.threshold_ > 0
    assert flags.mean() < 0.05


@pytest.mark.parametrize("name", ["pca", "autoencoder"])
def test_relation_models_flag_broken_sensor_relations(name):
    rng = np.random.default_rng(2)
    det = make_detector(name).fit(_correlated(3000, rng))
    broken = _correlated(500, rng)
    broken[:, 1] = -broken[:, 1]  # values stay in range, the relation breaks
    _, flags = det.predict(broken)
    assert flags.mean() > 0.5


def test_zscore_baseline_misses_relation_break():
    """The baseline only sees marginal distributions, which is the point of the comparison."""
    rng = np.random.default_rng(2)
    det = make_detector("zscore").fit(_correlated(3000, rng))
    broken = _correlated(500, rng)
    broken[:, 1] = -broken[:, 1]
    _, flags = det.predict(broken)
    assert flags.mean() < 0.1


def test_fit_requires_enough_rows():
    with pytest.raises(ValueError):
        make_detector("zscore").fit(np.zeros((10, 3)))


def test_threshold_rises_with_quantile():
    rng = np.random.default_rng(3)
    det = make_detector("pca").fit(_correlated(2000, rng))
    assert det.threshold_ == det.threshold_at(0.99)
    assert det.threshold_at(0.95) < det.threshold_ < det.threshold_at(0.999)
