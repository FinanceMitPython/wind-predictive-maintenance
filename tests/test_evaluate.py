import numpy as np
import pandas as pd
import pytest

from windpm.care import evaluate_event
from windpm.evaluate import run_event, summarise, uses_status_mask


def _rows(model, seed, detect_anomaly):
    in_event = np.zeros(300, bool)
    in_event[150:250] = True
    pred = in_event.copy() if detect_anomaly else np.zeros_like(in_event)
    rows = []
    for event_id, label, p in [(1, "anomaly", pred), (2, "normal", np.zeros_like(pred))]:
        res = evaluate_event(event_id, label, p, in_event)
        rows.append({"quantile": 0.99, "model": model, "seed": seed, "farm": "Z", **res.to_dict()})
    return rows


def test_summarise_averages_over_seeds():
    events = pd.DataFrame(
        _rows("autoencoder", 0, True) + _rows("autoencoder", 1, False) + _rows("zscore", 0, True)
    )
    summary = summarise(events).set_index("model")
    assert summary.loc["zscore", "care"] == pytest.approx(1.0)
    assert summary.loc["autoencoder", "care"] == pytest.approx(0.5)
    assert summary.loc["autoencoder", "seeds"] == 2
    assert summary.loc["autoencoder", "care_std"] > 0


def test_status_mask_is_not_used_for_farm_a():
    assert not uses_status_mask("A")
    assert uses_status_mask("B")


def test_run_event_end_to_end(data_dir, tmp_path):
    rows = run_event("Z", 7, ["zscore", "pca"], [0], data_dir, tmp_path / "scores")
    assert {r["model"] for r in rows} == {"zscore", "pca"}
    assert all(r["event_id"] == 7 for r in rows)
    assert (tmp_path / "scores" / "pca_seed0" / "Z_7.parquet").exists()
