"""Figures for the README, built from the evaluation outputs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from windpm.care import CRITICALITY_THRESHOLD  # noqa: E402
from windpm.models import DETECTORS  # noqa: E402

# Categorical slots 1-3 of the validated reference palette, fixed per model.
MODEL_COLORS = {"zscore": "#257de0", "pca": "#f47230", "autoencoder": "#00b894"}
LABEL_COLORS = {"normal": "#257de0", "anomaly": "#f47230"}
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
WINDOW = "#fde3d6"

REPORTS = Path("reports")


def _style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT_2,
            "axes.titlecolor": TEXT,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": TEXT_2,
            "ytick.color": TEXT_2,
            "legend.frameon": False,
            "figure.dpi": 150,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
        }
    )


def care_by_model(summary: pd.DataFrame, path: Path) -> None:
    """Grouped bars: CARE score per wind farm and model."""
    farms = sorted(summary["farm"].unique())
    models = [m for m in DETECTORS if m in set(summary["model"])]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    width = 0.8 / len(models)
    x = np.arange(len(farms))
    for i, model in enumerate(models):
        rows = summary[summary["model"] == model].set_index("farm").loc[farms]
        pos = x + (i - (len(models) - 1) / 2) * width
        ax.bar(
            pos,
            rows["care"],
            width * 0.92,
            color=MODEL_COLORS[model],
            label=DETECTORS[model].label,
            zorder=2,
        )
        if (rows["care_std"] > 0).any():
            ax.errorbar(
                pos, rows["care"], yerr=rows["care_std"], fmt="none", ecolor=TEXT, lw=1, capsize=3
            )
        for p, v, sd in zip(pos, rows["care"], rows["care_std"], strict=True):
            ax.text(p, v + sd + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color=TEXT)
    ax.set_xticks(x, [f"Wind farm {f}" for f in farms])
    ax.set_ylim(0, 1)
    ax.set_ylabel("CARE score")
    ax.grid(axis="x", visible=False)
    ax.set_title("CARE score by detector and wind farm")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.text(
        0.0,
        -0.04,
        "Higher is better. Autoencoder: mean and std over 3 seeds.",
        color=TEXT_2,
        fontsize=8,
    )
    fig.savefig(path)
    plt.close(fig)


def event_overview(events: pd.DataFrame, model: str, path: Path, seed: int = 0) -> None:
    """Maximum criticality per event before the fault, against the detection threshold."""
    rows = events[(events["model"] == model) & (events["seed"] == seed)]
    farms = sorted(rows["farm"].unique())
    fig, axes = plt.subplots(1, len(farms), figsize=(7, 3.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, farm in zip(axes, farms, strict=True):
        sub = rows[rows["farm"] == farm]
        for j, label in enumerate(["normal", "anomaly"]):
            vals = sub.loc[sub["label"] == label, "max_criticality"].clip(lower=1)
            jitter = np.random.default_rng(j).uniform(-0.12, 0.12, len(vals))
            ax.scatter(
                np.full(len(vals), j) + jitter,
                vals,
                s=36,
                color=LABEL_COLORS[label],
                edgecolor="white",
                linewidth=1.2,
                zorder=3,
            )
        ax.axhline(CRITICALITY_THRESHOLD, color=TEXT, lw=1, ls="--", zorder=2)
        ax.set_yscale("log")
        ax.set_xticks([0, 1], ["normal", "anomaly"])
        ax.set_xlim(-0.5, 1.5)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"Wind farm {farm}", fontweight="normal", fontsize=10)
    axes[0].set_ylabel("max. criticality before event end")
    axes[0].text(-0.45, CRITICALITY_THRESHOLD * 1.1, "threshold 72", ha="left", fontsize=8)
    fig.suptitle(
        f"Event-wise decision, {DETECTORS[model].label}",
        x=0.02,
        ha="left",
        fontweight="bold",
        fontsize=11,
    )
    fig.text(
        0.02,
        -0.03,
        "One dot per event dataset. Above the line counts as detected. Values below 1 shown at 1.",
        color=TEXT_2,
        fontsize=8,
    )
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def example_event(series: pd.DataFrame, meta: pd.Series, path: Path) -> None:
    """Anomaly score and criticality over the prediction section of one event."""
    hours = (series["time"] - meta["event_end_time"]).dt.total_seconds() / 3600
    days = hours / 24
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(8, 4.6), sharex=True, gridspec_kw={"height_ratios": [3, 2]}
    )
    start = days[series["in_event"]].min()
    end = days[series["in_event"]].max()
    for ax in (ax1, ax2):
        ax.axvspan(start, end, color=WINDOW, zorder=0, lw=0)
    ax1.plot(days, series["score"], color=MODEL_COLORS["autoencoder"], lw=1.2, zorder=2)
    ax1.axhline(meta["threshold"], color=TEXT, lw=1, ls="--", zorder=3)
    ax1.text(days.iloc[0], meta["threshold"], " threshold", va="bottom", fontsize=8, color=TEXT)
    ax1.set_ylabel("anomaly score")
    ax1.text(start, ax1.get_ylim()[1], " labelled anomaly window", va="top", fontsize=8)
    ax1.set_title(
        f"Wind farm {meta['farm']}, event {meta['event_id']}: {meta['description']}", loc="left"
    )
    ax2.plot(days, series["criticality"], color=TEXT_2, lw=1.2, zorder=2)
    ax2.axhline(CRITICALITY_THRESHOLD, color=TEXT, lw=1, ls="--", zorder=3)
    ax2.set_ylabel("criticality")
    ax2.set_xlabel("days relative to end of anomaly window (fault)")
    if not np.isnan(meta["lead_time_h"]):
        first = -meta["lead_time_h"] / 24
        ax2.axvline(first, color=TEXT, lw=1, zorder=3)
        ax2.text(
            first,
            ax2.get_ylim()[1],
            f" detected {meta['lead_time_h'] / 24:.1f} days before fault",
            va="top",
            fontsize=8,
        )
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def load_series(reports: Path, model: str, seed: int, farm: str, event_id: int) -> pd.DataFrame:
    path = reports / "scores" / f"{model}_seed{seed}" / f"{farm}_{event_id}.parquet"
    return pd.read_parquet(path)


def pick_example(events: pd.DataFrame, model: str = "autoencoder", seed: int = 0) -> pd.Series:
    """The detected anomaly event with the highest earliness for the given model and seed."""
    rows = events[
        (events["model"] == model)
        & (events["seed"] == seed)
        & (events["label"] == "anomaly")
        & events["detected"]
    ]
    if rows.empty:
        rows = events[
            (events["model"] == model) & (events["seed"] == seed) & (events["label"] == "anomaly")
        ]
    return rows.sort_values("earliness", ascending=False).iloc[0]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create README figures")
    parser.add_argument("--reports", type=Path, default=REPORTS)
    args = parser.parse_args(argv)
    _style()
    results = args.reports / "results"
    figures = args.reports / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    events = pd.read_csv(results / "events.csv")
    summary = pd.read_csv(results / "summary.csv")

    care_by_model(summary, figures / "care_by_model.png")
    event_overview(events, "autoencoder", figures / "event_overview.png")

    ex = pick_example(events)
    series = load_series(args.reports, "autoencoder", 0, ex["farm"], int(ex["event_id"]))
    meta = ex.copy()
    meta["event_end_time"] = series.loc[series["in_event"], "time"].max()
    example_event(series, meta, figures / "example_event.png")
    print(f"Figures written to {figures}; example event {ex['farm']}-{ex['event_id']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
