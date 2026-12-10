"""Train all detectors on every event dataset and compute CARE scores.

Usage::

    windpm-evaluate --farms A B --seeds 0 1 2

Writes ``reports/results/events.csv`` (one row per model, seed and event),
``reports/results/summary.csv`` (CARE score per model and wind farm),
``reports/results/sensitivity.csv`` (the same for other threshold quantiles)
and the score time series to ``reports/scores/`` (not committed).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from windpm.care import CRITICALITY_THRESHOLD, EventResult, care_score, criticality, evaluate_event
from windpm.data import DATA_DIR, load_event_info, prepare_event
from windpm.models import (
    DETECTORS,
    SENSITIVITY_QUANTILES,
    THRESHOLD_QUANTILE,
    make_detector,
)

REPORTS = Path("reports")


def uses_status_mask(farm: str) -> bool:
    """Wind farm A status labels come from a failure log and are not used for evaluation.

    This follows the dataset authors' guidance (Zenodo notes and FAQ).
    """
    return farm != "A"


def run_event(
    farm: str, event_id: int, models: list[str], seeds: list[int], data_dir: Path, out_dir: Path
) -> list[dict]:
    event = prepare_event(farm, event_id, data_dir)
    normal = event.test_normal if uses_status_mask(farm) else None
    rows = []
    for name in models:
        for seed in seeds if name == "autoencoder" else seeds[:1]:
            start = time.perf_counter()
            det = make_detector(name, random_state=seed).fit(event.x_train)
            seconds = time.perf_counter() - start
            scores = det.score(event.x_test)
            for q in SENSITIVITY_QUANTILES:
                threshold = det.threshold_at(q)
                flags = scores > threshold
                res = evaluate_event(event.event_id, event.label, flags, event.in_event, normal)
                rows.append(_row(res, event, name, seed, q, threshold, seconds))
                if q != THRESHOLD_QUANTILE:
                    continue
                crit = criticality(flags, np.ones_like(flags) if normal is None else normal)
                series = pd.DataFrame(
                    {
                        "time": event.test_time,
                        "score": scores,
                        "anomaly": flags,
                        "criticality": crit,
                        "in_event": event.in_event,
                        "status": event.test_status,
                    }
                )
                target = out_dir / f"{name}_seed{seed}"
                target.mkdir(parents=True, exist_ok=True)
                series.to_parquet(target / f"{farm}_{event_id}.parquet", index=False)
    return rows


def _row(
    res: EventResult, event, model: str, seed: int, q: float, threshold: float, seconds: float
) -> dict:
    lead_h = np.nan
    if res.first_detection is not None:
        lead_h = (event.event_end - event.test_time[res.first_detection]).total_seconds() / 3600
    return {
        "model": model,
        "seed": seed,
        "quantile": q,
        "farm": event.farm,
        **res.to_dict(),
        "description": event.description,
        "n_features": len(event.features),
        "n_train": len(event.x_train),
        "n_test": len(event.x_test),
        "threshold": threshold,
        "lead_time_h": lead_h,
        "fit_seconds": round(seconds, 2),
    }


def summarise(events: pd.DataFrame) -> pd.DataFrame:
    """CARE score per quantile, model, seed and farm, then mean and std over seeds."""
    records = []
    keys = ["quantile", "model", "seed", "farm"]
    for values, group in events.groupby(keys):
        results = [_to_result(r) for r in group.itertuples()]
        records.append({**dict(zip(keys, values, strict=True)), **care_score(results)})
    per_seed = pd.DataFrame(records)
    metrics = ["care", "coverage", "accuracy", "reliability", "earliness"]
    counts = ["events", "anomaly_events", "normal_events", "detected_anomalies", "false_alarms"]
    agg = per_seed.groupby(["quantile", "model", "farm"]).agg(
        **{m: (m, "mean") for m in metrics + counts},
        care_std=("care", "std"),
        seeds=("seed", "nunique"),
    )
    agg["care_std"] = agg["care_std"].fillna(0.0)
    return agg.reset_index()


def _to_result(row) -> EventResult:
    fields = EventResult.__dataclass_fields__
    values = {k: getattr(row, k) for k in fields}
    if pd.isna(values["first_detection"]):
        values["first_detection"] = None
    return EventResult(**values)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate detectors with the CARE score")
    parser.add_argument("--farms", nargs="+", default=["A", "B"])
    parser.add_argument("--models", nargs="+", default=list(DETECTORS), choices=list(DETECTORS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out", type=Path, default=REPORTS)
    parser.add_argument("--jobs", type=int, default=-2)
    args = parser.parse_args(argv)

    tasks = [
        (farm, int(event_id))
        for farm in args.farms
        for event_id in load_event_info(farm, args.data_dir).index
    ]
    print(f"Evaluating {len(tasks)} event datasets with models {args.models}, seeds {args.seeds}")
    batches = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(run_event)(farm, eid, args.models, args.seeds, args.data_dir, args.out / "scores")
        for farm, eid in tasks
    )
    events = pd.DataFrame([row for batch in batches for row in batch])
    events = events.sort_values(["quantile", "model", "seed", "farm", "event_id"])
    results = args.out / "results"
    results.mkdir(parents=True, exist_ok=True)
    allq = summarise(events)
    allq.to_csv(results / "sensitivity.csv", index=False, float_format="%.4f")
    main_q = np.isclose(events["quantile"], THRESHOLD_QUANTILE)
    events[main_q].to_csv(results / "events.csv", index=False, float_format="%.6g")
    summary = allq[np.isclose(allq["quantile"], THRESHOLD_QUANTILE)]
    summary.to_csv(results / "summary.csv", index=False, float_format="%.4f")
    print(f"Criticality threshold {CRITICALITY_THRESHOLD}, quantile {THRESHOLD_QUANTILE}")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
