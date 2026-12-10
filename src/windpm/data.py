"""Loading and preprocessing of CARE to Compare event datasets.

Each event dataset is one CSV file with a training section and a prediction
section for one turbine. The prediction section contains exactly one event,
either an anomaly window that ends with a fault or a normal period.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path("data")
NORMAL_STATUS = (0, 2)  # normal operation and idling, see dataset README
META_COLUMNS = ("time_stamp", "asset_id", "id", "train_test", "status_type_id")
STATUS_NAMES = {
    0: "Normal operation",
    1: "Derated operation",
    2: "Idling",
    3: "Service",
    4: "Downtime",
    5: "Other",
}


def farm_dir(farm: str, data_dir: Path = DATA_DIR) -> Path:
    return Path(data_dir) / f"Wind Farm {farm}"


@lru_cache(maxsize=8)
def load_event_info(farm: str, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    info = pd.read_csv(farm_dir(farm, data_dir) / "event_info.csv", sep=";")
    info["event_start"] = pd.to_datetime(info["event_start"])
    info["event_end"] = pd.to_datetime(info["event_end"])
    info["farm"] = farm
    return info.set_index("event_id").sort_index()


@lru_cache(maxsize=8)
def load_feature_description(farm: str, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    desc = pd.read_csv(farm_dir(farm, data_dir) / "feature_description.csv", sep=";")
    desc["unit"] = desc["unit"].astype(str).str.replace("�", "°", regex=False)
    return desc.set_index("sensor_name")


def load_dataset(farm: str, event_id: int, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    path = farm_dir(farm, data_dir) / "datasets" / f"{event_id}.csv"
    df = pd.read_csv(path, sep=";")
    df["time_stamp"] = pd.to_datetime(df["time_stamp"])
    return df.sort_values("id").reset_index(drop=True)


def sensor_of(column: str) -> str:
    """``sensor_12_avg`` -> ``sensor_12``."""
    return column.rsplit("_", 1)[0]


def candidate_columns(df: pd.DataFrame, desc: pd.DataFrame) -> list[str]:
    """10-minute averages of all sensors that are not cumulative counters.

    Min, max and standard deviation channels are left out: the dataset FAQ notes
    implausible values in some of them, and the averages carry most of the signal.
    """
    cols = []
    for col in df.columns:
        if col in META_COLUMNS or not col.endswith("_avg"):
            continue
        sensor = sensor_of(col)
        if sensor in desc.index and bool(desc.loc[sensor, "is_counter"]):
            continue
        cols.append(col)
    return cols


def build_features(df: pd.DataFrame, columns: list[str], desc: pd.DataFrame) -> pd.DataFrame:
    """Numeric model inputs. Angles become sine and cosine so 359° and 1° are close."""
    out = {}
    for col in columns:
        sensor = sensor_of(col)
        values = df[col].astype(float)
        if sensor in desc.index and bool(desc.loc[sensor, "is_angle"]):
            rad = np.deg2rad(values)
            out[f"{col}_sin"] = np.sin(rad)
            out[f"{col}_cos"] = np.cos(rad)
        else:
            out[col] = values
    return pd.DataFrame(out, index=df.index)


def usable_columns(
    train: pd.DataFrame, max_nan_frac: float = 0.05, min_unique: int = 10
) -> list[str]:
    """Drop features that are mostly missing or nearly constant in the training data."""
    keep = []
    for col in train.columns:
        series = train[col]
        if series.isna().mean() > max_nan_frac:
            continue
        if series.nunique(dropna=True) < min_unique:
            continue
        keep.append(col)
    return keep


@dataclass
class EventData:
    """Model-ready arrays for one event dataset."""

    farm: str
    event_id: int
    label: str
    description: str
    features: list[str]
    x_train: np.ndarray  # normal-status rows of the training section
    x_test: np.ndarray  # all rows of the prediction section
    test_time: pd.DatetimeIndex
    test_status: np.ndarray
    test_normal: np.ndarray
    in_event: np.ndarray
    event_start: pd.Timestamp  # first timestamp of the event window in this file
    event_end: pd.Timestamp  # last timestamp of the event window (time of the fault)


def prepare_event(farm: str, event_id: int, data_dir: Path = DATA_DIR) -> EventData:
    info = load_event_info(farm, data_dir).loc[event_id]
    desc = load_feature_description(farm, data_dir)
    df = load_dataset(farm, event_id, data_dir)

    feats = build_features(df, candidate_columns(df, desc), desc)
    is_train = (df["train_test"] == "train").to_numpy()
    is_normal = df["status_type_id"].isin(NORMAL_STATUS).to_numpy()

    columns = usable_columns(feats[is_train & is_normal])
    feats = feats[columns].ffill()
    medians = feats[is_train & is_normal].median()
    feats = feats.fillna(medians)

    test = df.loc[~is_train]
    # The anonymised timestamps in event_info.csv do not always match those in the
    # dataset file, so the event window is located by row id.
    in_event = test["id"].between(info["event_start_id"], info["event_end_id"]).to_numpy()

    return EventData(
        farm=farm,
        event_id=int(event_id),
        label=str(info["event_label"]),
        description="" if pd.isna(info["event_description"]) else str(info["event_description"]),
        features=columns,
        x_train=feats[is_train & is_normal].to_numpy(dtype=float),
        x_test=feats[~is_train].to_numpy(dtype=float),
        test_time=pd.DatetimeIndex(test["time_stamp"]),
        test_status=test["status_type_id"].to_numpy(),
        test_normal=is_normal[~is_train],
        in_event=in_event,
        event_start=test["time_stamp"][in_event].min(),
        event_end=test["time_stamp"][in_event].max(),
    )
