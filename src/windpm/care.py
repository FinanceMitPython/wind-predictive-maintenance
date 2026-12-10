"""CARE score for early fault detection.

Implements the score from Gück et al. (2024), "CARE to Compare: A Real-World
Benchmark Dataset for Early Fault Detection in Wind Turbine Data", Data 9(12):138,
https://doi.org/10.3390/data9120138.

The definitions follow the authors' reference implementation
(``energy_fault_detector.evaluation.care_score``, AEFDI/EnergyFaultDetector, MIT):

* **Coverage**: point-wise F0.5 score on anomaly events.
* **Accuracy**: point-wise accuracy on normal events.
* **Reliability**: event-wise F0.5 score. An event counts as detected when the
  criticality counter reaches the threshold (default 72, i.e. 12 hours of
  10-minute data) before the end of the event window.
* **Earliness**: weighted share of detected points inside the anomaly window.
  Points in the first quarter of the window have weight 1, the weight then
  decreases linearly to 0 at the fault.

The CARE score is the weighted mean (weights 1, 2, 1, 1). If no event is
detected at all the score is 0; if the mean accuracy on normal events is 0.5
or lower, the score is that accuracy.

Point-wise metrics only use timestamps with normal operating status. The whole
prediction section is evaluated, also after the event window.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

CRITICALITY_THRESHOLD = 72
MAX_CRITICALITY = 1000
WEIGHTS = {"coverage": 1.0, "accuracy": 2.0, "reliability": 1.0, "earliness": 1.0}
BETA = 0.5


def criticality(
    anomalies: np.ndarray,
    normal: np.ndarray | None = None,
    max_criticality: int = MAX_CRITICALITY,
) -> np.ndarray:
    """Bounded counter: +1 per anomalous normal-status point, -1 per normal one.

    Points with abnormal status leave the counter unchanged.
    """
    anomalies = np.asarray(anomalies, dtype=bool)
    normal = np.ones_like(anomalies) if normal is None else np.asarray(normal, dtype=bool)
    if anomalies.shape != normal.shape:
        raise ValueError("anomalies and normal must have the same shape")
    deltas = np.where(normal & anomalies, 1, np.where(normal & ~anomalies, -1, 0))
    out = np.empty(len(deltas), dtype=np.int64)
    c = 0
    for i, d in enumerate(deltas):
        c = min(max_criticality, max(0, c + d))
        out[i] = c
    return out


def earliness_weights(n: int, start_of_descend: tuple[int, int] = (1, 4)) -> np.ndarray:
    """Weights for the Earliness score, as in the reference implementation."""
    numerator, denominator = start_of_descend
    frac = numerator / denominator
    if denominator <= 0 or not 0 <= frac < 1:
        raise ValueError("start_of_descend must describe a fraction in [0, 1)")
    scale = int(denominator)
    length = n * scale
    cp = int(length * frac)
    x = np.linspace(0, scale, length)
    w = np.zeros(length)
    w[:cp] = scale
    w[cp:] = scale / (1 - frac) - x[cp:] / (1 - frac)
    return w[::scale] / scale


def fbeta(tp: int, fp: int, fn: int, beta: float = BETA) -> float:
    """F-beta score with the convention 0 when there is no true positive."""
    if tp == 0:
        return 0.0
    b2 = beta * beta
    return (1 + b2) * tp / ((1 + b2) * tp + b2 * fn + fp)


@dataclass
class EventResult:
    event_id: int
    label: str
    detected: bool
    max_criticality: int
    first_detection: int | None
    coverage: float
    accuracy: float
    earliness: float
    tp: int
    fp: int
    tn: int
    fn: int

    def to_dict(self) -> dict:
        return asdict(self)


def evaluate_event(
    event_id: int,
    label: str,
    predicted: np.ndarray,
    in_event: np.ndarray,
    normal: np.ndarray | None = None,
    threshold: int = CRITICALITY_THRESHOLD,
) -> EventResult:
    """Score the point-wise predictions of one event dataset.

    Args:
        event_id: Event identifier.
        label: ``"anomaly"`` or ``"normal"``.
        predicted: Boolean anomaly flags for every point of the prediction section.
        in_event: Boolean mask of the event window (``event_start`` to ``event_end``).
        normal: Boolean mask of normal operating status. ``None`` treats all points as
            normal, which is the recommended setting for wind farm A.
        threshold: Criticality threshold for the event-wise decision.
    """
    if label not in ("anomaly", "normal"):
        raise ValueError("label must be 'anomaly' or 'normal'")
    predicted = np.asarray(predicted, dtype=bool)
    in_event = np.asarray(in_event, dtype=bool)
    normal = np.ones_like(predicted) if normal is None else np.asarray(normal, dtype=bool)
    if not in_event.any():
        raise ValueError(f"event {event_id}: empty event window")

    event_idx = np.flatnonzero(in_event)
    end = event_idx[-1] + 1
    crit = criticality(predicted[:end], normal[:end])
    hits = np.flatnonzero(crit >= threshold)
    detected = hits.size > 0

    truth = in_event if label == "anomaly" else np.zeros_like(in_event)
    t, p = truth[normal], predicted[normal]
    tp = int(np.sum(t & p))
    fp = int(np.sum(~t & p))
    tn = int(np.sum(~t & ~p))
    fn = int(np.sum(t & ~p))
    accuracy = (tp + tn) / max(1, tp + fp + tn + fn)

    if label == "anomaly":
        coverage = fbeta(tp, fp, fn)
        window = predicted[event_idx[0] : end]
        w = earliness_weights(len(window))
        earliness = float(np.sum(window * w) / np.sum(w))
    else:
        coverage = float("nan")
        earliness = float("nan")

    return EventResult(
        event_id=int(event_id),
        label=label,
        detected=bool(detected),
        max_criticality=int(crit.max()) if crit.size else 0,
        first_detection=int(hits[0]) if detected else None,
        coverage=float(coverage),
        accuracy=float(accuracy),
        earliness=earliness,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
    )


def care_score(results: list[EventResult], weights: dict[str, float] = WEIGHTS) -> dict:
    """Aggregate event results to the four sub-scores and the CARE score."""
    anomaly = [r for r in results if r.label == "anomaly"]
    normal = [r for r in results if r.label == "normal"]
    if not anomaly or not normal:
        raise ValueError("CARE needs at least one anomaly and one normal event")

    coverage = float(np.mean([r.coverage for r in anomaly]))
    earliness = float(np.mean([r.earliness for r in anomaly]))
    accuracy = float(np.mean([r.accuracy for r in normal]))
    tp = sum(r.detected for r in anomaly)
    fp = sum(r.detected for r in normal)
    fn = len(anomaly) - tp
    reliability = fbeta(tp, fp, fn)

    parts = {
        "coverage": coverage,
        "accuracy": accuracy,
        "reliability": reliability,
        "earliness": earliness,
    }
    if tp + fp == 0:
        care = 0.0
    elif accuracy <= 0.5:
        care = accuracy
    else:
        care = sum(parts[k] * weights[k] for k in parts) / sum(weights.values())

    return {
        "care": float(care),
        **parts,
        "events": len(results),
        "anomaly_events": len(anomaly),
        "normal_events": len(normal),
        "detected_anomalies": int(tp),
        "false_alarms": int(fp),
    }
