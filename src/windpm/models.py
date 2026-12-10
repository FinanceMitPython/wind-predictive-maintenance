"""Anomaly detectors trained on normal behaviour.

All detectors share the same procedure, so differences in the results come from
the scoring model only:

1. The normal-status training rows are split chronologically. The first 80 %
   fit the model, the last 20 % set the threshold.
2. Inputs are clipped to the 0.1-99.9 % range of the fit data (fit data only)
   and standardised.
3. The raw anomaly score is smoothed with a causal rolling mean over one hour
   (six 10-minute values).
4. The threshold is the 99 % quantile of the smoothed scores on the
   threshold split. A point is flagged as anomalous above the threshold.

Detectors:

* ``ZScoreBaseline``: root mean square of the standardised values. It looks at
  every sensor on its own and ignores relations between sensors.
* ``PCADetector``: reconstruction error of a linear model with the principal
  components that explain 95 % of the variance.
* ``AutoencoderDetector``: reconstruction error of a small fully connected
  autoencoder (scikit-learn ``MLPRegressor`` trained to reproduce its input).
  This is the normal behaviour model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

SMOOTHING_WINDOW = 6
THRESHOLD_QUANTILE = 0.99
THRESHOLD_SPLIT = 0.2
# Quantiles evaluated in the sensitivity analysis. Results are reported for
# THRESHOLD_QUANTILE only, which was fixed before the first evaluation run.
SENSITIVITY_QUANTILES = (0.95, 0.975, 0.99, 0.995, 0.999)


def smooth(scores: np.ndarray, window: int = SMOOTHING_WINDOW) -> np.ndarray:
    """Causal rolling mean, so a value depends only on the present and the past."""
    return pd.Series(scores).rolling(window, min_periods=1).mean().to_numpy()


class Detector:
    name = "detector"
    label = "Detector"

    def __init__(self, random_state: int = 0) -> None:
        self.random_state = random_state
        self.threshold_: float | None = None

    # model-specific part -------------------------------------------------
    def _fit(self, z: np.ndarray) -> None:
        raise NotImplementedError

    def _raw_score(self, z: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    # shared part ----------------------------------------------------------
    def fit(self, x: np.ndarray) -> Detector:
        if len(x) < 100:
            raise ValueError("need at least 100 training rows")
        split = int(len(x) * (1 - THRESHOLD_SPLIT))
        x_fit, x_thr = x[:split], x[split:]
        self.lower_, self.upper_ = np.percentile(x_fit, [0.1, 99.9], axis=0)
        self.scaler_ = StandardScaler().fit(np.clip(x_fit, self.lower_, self.upper_))
        self.scaler_.scale_[self.scaler_.scale_ < 1e-8] = 1.0
        self._fit(self.scaler_.transform(np.clip(x_fit, self.lower_, self.upper_)))
        self.threshold_scores_ = self.score(x_thr)
        self.threshold_ = self.threshold_at(THRESHOLD_QUANTILE)
        return self

    def threshold_at(self, quantile: float) -> float:
        """Threshold for another quantile of the held-out normal scores."""
        return float(np.quantile(self.threshold_scores_, quantile))

    def raw_score(self, x: np.ndarray) -> np.ndarray:
        return self._raw_score(self.scaler_.transform(x))

    def score(self, x: np.ndarray) -> np.ndarray:
        """Smoothed anomaly score, rows in chronological order."""
        return smooth(self.raw_score(x))

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        scores = self.score(x)
        return scores, scores > self.threshold_


class ZScoreBaseline(Detector):
    name = "zscore"
    label = "Z-score baseline"

    def _fit(self, z: np.ndarray) -> None:
        pass

    def _raw_score(self, z: np.ndarray) -> np.ndarray:
        return np.sqrt(np.mean(z**2, axis=1))


class PCADetector(Detector):
    name = "pca"
    label = "PCA reconstruction"

    def __init__(self, variance: float = 0.95, random_state: int = 0) -> None:
        super().__init__(random_state)
        self.variance = variance

    def _fit(self, z: np.ndarray) -> None:
        self.pca_ = PCA(n_components=self.variance, random_state=self.random_state).fit(z)

    def _raw_score(self, z: np.ndarray) -> np.ndarray:
        recon = self.pca_.inverse_transform(self.pca_.transform(z))
        return np.sqrt(np.mean((z - recon) ** 2, axis=1))


class AutoencoderDetector(Detector):
    name = "autoencoder"
    label = "Autoencoder (NBM)"

    def __init__(
        self,
        hidden: tuple[int, ...] = (64, 16, 64),
        max_train_rows: int = 30_000,
        max_iter: int = 200,
        random_state: int = 0,
    ) -> None:
        super().__init__(random_state)
        self.hidden = hidden
        self.max_train_rows = max_train_rows
        self.max_iter = max_iter

    def _fit(self, z: np.ndarray) -> None:
        rng = np.random.default_rng(self.random_state)
        if len(z) > self.max_train_rows:
            z = z[rng.choice(len(z), self.max_train_rows, replace=False)]
        self.net_ = MLPRegressor(
            hidden_layer_sizes=self.hidden,
            activation="tanh",
            learning_rate_init=1e-3,
            batch_size=256,
            alpha=1e-4,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=10,
            max_iter=self.max_iter,
            random_state=self.random_state,
        ).fit(z, z)

    def _raw_score(self, z: np.ndarray) -> np.ndarray:
        recon = self.net_.predict(z)
        return np.sqrt(np.mean((z - recon) ** 2, axis=1))


DETECTORS = {cls.name: cls for cls in (ZScoreBaseline, PCADetector, AutoencoderDetector)}


def make_detector(name: str, random_state: int = 0) -> Detector:
    return DETECTORS[name](random_state=random_state)
