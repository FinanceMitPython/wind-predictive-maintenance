import numpy as np
import pandas as pd

from windpm.export import downsample


def _series(n=2000):
    time = pd.date_range("2020-01-01", periods=n, freq="10min")
    score = np.zeros(n)
    score[1234] = 5.0  # a single spike must survive downsampling
    in_event = np.zeros(n, bool)
    in_event[1500:1800] = True
    return pd.DataFrame(
        {"time": time, "score": score, "criticality": np.arange(n) % 80, "in_event": in_event}
    )


def test_downsample_size_and_peaks():
    s = _series()
    fault = s.loc[s["in_event"], "time"].max()
    step, pts = downsample(s, fault, target=300)
    assert step == 7
    assert len(pts["t_h"]) <= 300
    assert max(pts["score"]) == 5.0
    assert max(pts["criticality"]) == 79
    assert sum(pts["in_event"]) > 0


def test_downsample_time_is_relative_to_fault():
    s = _series()
    fault = s.loc[s["in_event"], "time"].max()
    _, pts = downsample(s, fault, target=300)
    assert pts["t_h"][0] < 0
    assert pts["t_h"] == sorted(pts["t_h"])
    in_event_t = [t for t, e in zip(pts["t_h"], pts["in_event"], strict=True) if e]
    assert max(in_event_t) <= 0
