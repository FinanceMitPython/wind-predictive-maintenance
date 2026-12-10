"""Small JSON export of results for the project website.

Writes ``export/website.json`` with the CARE metrics per model and wind farm and
one example event as a downsampled time series (a few hundred points). Times are
given in hours relative to the end of the anomaly window, because the dataset
timestamps are anonymised.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from windpm.care import CRITICALITY_THRESHOLD
from windpm.models import DETECTORS, SMOOTHING_WINDOW, THRESHOLD_QUANTILE
from windpm.plots import load_series, pick_example

REPORTS = Path("reports")
TARGET_POINTS = 300

DATASET = {
    "name": "CARE to Compare: Wind Turbine SCADA Data For Early Fault Detection",
    "version": "v6",
    "authors": "Christian Gück, Cyriana Roelofs",
    "doi": "10.5281/zenodo.14006163",
    "url": "https://doi.org/10.5281/zenodo.14006163",
    "paper_doi": "10.3390/data9120138",
    "license": "CC BY-SA 4.0",
    "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
}


def downsample(series: pd.DataFrame, fault_time: pd.Timestamp, target: int = TARGET_POINTS):
    """Fixed-size bins over the prediction section.

    Score and criticality are the maximum within each bin, so threshold crossings
    stay visible after downsampling.
    """
    step = max(1, math.ceil(len(series) / target))
    groups = np.arange(len(series)) // step
    hours = (series["time"] - fault_time).dt.total_seconds() / 3600
    frame = pd.DataFrame(
        {
            "t_h": hours,
            "score": series["score"],
            "criticality": series["criticality"],
            "in_event": series["in_event"],
        }
    ).groupby(groups)
    binned = frame.agg(
        t_h=("t_h", "first"),
        score=("score", "max"),
        criticality=("criticality", "max"),
        in_event=("in_event", "any"),
    )
    return step, {
        "t_h": [round(float(v), 2) for v in binned["t_h"]],
        "score": [round(float(v), 4) for v in binned["score"]],
        "criticality": [int(v) for v in binned["criticality"]],
        "in_event": [bool(v) for v in binned["in_event"]],
    }


def _num(value, digits: int = 4):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return round(float(value), digits)


def build_export(reports: Path = REPORTS) -> dict:
    results = reports / "results"
    events = pd.read_csv(results / "events.csv")
    summary = pd.read_csv(results / "summary.csv")

    metrics = [
        {
            "model": row.model,
            "label": DETECTORS[row.model].label,
            "farm": row.farm,
            "care": _num(row.care),
            "care_std": _num(row.care_std),
            "seeds": int(row.seeds),
            "coverage": _num(row.coverage),
            "accuracy": _num(row.accuracy),
            "reliability": _num(row.reliability),
            "earliness": _num(row.earliness),
            "anomaly_events": int(row.anomaly_events),
            "detected_anomalies": _num(row.detected_anomalies, 2),
            "normal_events": int(row.normal_events),
            "false_alarms": _num(row.false_alarms, 2),
        }
        for row in summary.itertuples()
    ]

    ex = pick_example(events)
    series = load_series(reports, "autoencoder", 0, ex["farm"], int(ex["event_id"]))
    window = series.loc[series["in_event"], "time"]
    fault_time = window.max()
    step, points = downsample(series, fault_time)
    lead = _num(ex["lead_time_h"], 2)

    return {
        "schema_version": 1,
        "generated": date.today().isoformat(),
        "project": {
            "title": "Wind turbine predictive maintenance",
            "summary": (
                "Normal behaviour models for early fault detection on wind turbine SCADA data, "
                "evaluated with the CARE score."
            ),
        },
        "dataset": {**DATASET, "farms_evaluated": sorted(events["farm"].unique().tolist())},
        "method": {
            "models": {name: cls.label for name, cls in DETECTORS.items()},
            "threshold": f"{THRESHOLD_QUANTILE:.0%} quantile of held-out normal training scores",
            "smoothing": f"causal rolling mean over {SMOOTHING_WINDOW} x 10 min",
            "criticality_threshold": CRITICALITY_THRESHOLD,
            "care_weights": {"coverage": 1, "accuracy": 2, "reliability": 1, "earliness": 1},
        },
        "metrics": metrics,
        "example": {
            "model": "autoencoder",
            "seed": 0,
            "farm": ex["farm"],
            "event_id": int(ex["event_id"]),
            "description": ex["description"] if isinstance(ex["description"], str) else "",
            "selection": "detected anomaly event with the highest earliness (seed 0)",
            "time_unit": "hours relative to the end of the anomaly window (fault)",
            "resolution_minutes": 10 * step,
            "aggregation": "max per bin",
            "threshold": _num(ex["threshold"]),
            "criticality_threshold": CRITICALITY_THRESHOLD,
            "event_window_h": [
                round((window.min() - fault_time).total_seconds() / 3600, 2),
                0.0,
            ],
            "detected": bool(ex["detected"]),
            "first_detection_h": None if lead is None else -lead,
            "lead_time_h": lead,
            "n_points": len(points["t_h"]),
            "series": points,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export results for the website")
    parser.add_argument("--reports", type=Path, default=REPORTS)
    parser.add_argument("--out", type=Path, default=Path("export/website.json"))
    args = parser.parse_args(argv)
    data = build_export(args.reports)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    size = args.out.stat().st_size / 1024
    print(f"Wrote {args.out} ({size:.1f} KiB, {data['example']['n_points']} points)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
