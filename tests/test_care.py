import numpy as np
import pytest

from windpm.care import (
    care_score,
    criticality,
    earliness_weights,
    evaluate_event,
    fbeta,
)


def test_criticality_counts_up_and_down_and_is_bounded():
    pred = np.array([1, 1, 1, 0, 0, 0, 0, 1], dtype=bool)
    assert criticality(pred).tolist() == [1, 2, 3, 2, 1, 0, 0, 1]
    assert criticality(np.ones(10, bool), max_criticality=4).max() == 4


def test_criticality_ignores_abnormal_status():
    pred = np.array([1, 1, 1, 0], dtype=bool)
    normal = np.array([1, 0, 1, 0], dtype=bool)
    assert criticality(pred, normal).tolist() == [1, 1, 2, 2]


def test_earliness_weights_match_reference_values():
    w = earliness_weights(4)
    assert w == pytest.approx([1.0, 0.97778, 0.62222, 0.26667], abs=1e-4)


def test_earliness_weights_shape():
    w = earliness_weights(400)
    assert np.allclose(w[:100], 1.0)
    assert np.all(np.diff(w) <= 1e-12)
    assert w[-1] < 0.01


def test_fbeta_edge_cases():
    assert fbeta(0, 5, 5) == 0.0
    assert fbeta(10, 0, 0) == 1.0
    # precision 1, recall 0.5 -> F0.5 = 1.25 * 0.5 / (0.25 + 0.5)
    assert fbeta(5, 0, 5) == pytest.approx(1.25 * 0.5 / 0.75)


def _events(n=300, window=(150, 250)):
    in_event = np.zeros(n, bool)
    in_event[window[0] : window[1]] = True
    full = np.ones(n, bool)
    return in_event, full


def test_perfect_detector_scores_one():
    in_event, full = _events()
    anomaly = evaluate_event(1, "anomaly", in_event, in_event)
    normal = evaluate_event(2, "normal", np.zeros_like(in_event), full)
    assert anomaly.detected and not normal.detected
    score = care_score([anomaly, normal])
    assert score["care"] == pytest.approx(1.0)
    assert score["reliability"] == 1.0


def test_detector_without_alarms_scores_zero():
    in_event, full = _events()
    silent = np.zeros_like(in_event)
    score = care_score(
        [evaluate_event(1, "anomaly", silent, in_event), evaluate_event(2, "normal", silent, full)]
    )
    assert score["care"] == 0.0


def test_always_alarming_detector_is_capped_by_accuracy():
    in_event, full = _events()
    loud = np.ones_like(in_event)
    score = care_score(
        [evaluate_event(1, "anomaly", loud, in_event), evaluate_event(2, "normal", loud, full)]
    )
    assert score["accuracy"] == 0.0
    assert score["care"] == 0.0


def test_late_detection_has_lower_earliness():
    in_event, _ = _events()
    early = in_event.copy()
    late = np.zeros_like(in_event)
    late[200:250] = True
    assert (
        evaluate_event(1, "anomaly", early, in_event).earliness
        > evaluate_event(1, "anomaly", late, in_event).earliness
    )


def test_detection_after_event_end_does_not_count():
    in_event, _ = _events(window=(100, 150))
    pred = np.zeros_like(in_event)
    pred[160:] = True
    assert not evaluate_event(1, "anomaly", pred, in_event).detected


def test_abnormal_points_are_excluded_from_pointwise_metrics():
    in_event, _ = _events()
    pred = np.zeros_like(in_event)
    pred[:50] = True
    normal = np.ones_like(in_event)
    normal[:50] = False
    res = evaluate_event(1, "normal", pred, in_event, normal)
    assert res.fp == 0
    assert res.accuracy == 1.0


def test_care_requires_both_event_types():
    in_event, _ = _events()
    with pytest.raises(ValueError):
        care_score([evaluate_event(1, "anomaly", in_event, in_event)])
