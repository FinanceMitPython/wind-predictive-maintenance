"""A tiny synthetic wind farm in the CARE to Compare file layout."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def _write_farm(root: Path, n_train: int = 600, n_test: int = 200) -> Path:
    farm = root / "Wind Farm Z"
    (farm / "datasets").mkdir(parents=True)
    pd.DataFrame(
        {
            "sensor_name": ["wind_speed_0", "power_1", "sensor_2", "sensor_3", "sensor_4"],
            "statistics_type": ["average,std_dev", "average", "average", "average", "average"],
            "description": ["Wind speed", "Power", "Nacelle direction", "Counter", "Constant"],
            "unit": ["m/s", "kW", "�", "kWh", "-"],
            "is_angle": [False, False, True, False, False],
            "is_counter": [False, False, False, True, False],
        }
    ).to_csv(farm / "feature_description.csv", sep=";", index=False)

    rng = np.random.default_rng(0)
    n = n_train + n_test
    wind = rng.uniform(3, 15, n)
    df = pd.DataFrame(
        {
            "time_stamp": pd.date_range("2020-01-01", periods=n, freq="10min").astype(str),
            "asset_id": 1,
            "id": np.arange(n),
            "train_test": ["train"] * n_train + ["prediction"] * n_test,
            "status_type_id": np.where(np.arange(n) % 50 == 0, 4, 0),
            "wind_speed_0_avg": wind,
            "wind_speed_0_std": rng.normal(1, 0.1, n),
            "power_1_avg": 20 * wind**2 + rng.normal(0, 5, n),
            "sensor_2_avg": rng.uniform(0, 360, n),
            "sensor_3_avg": np.cumsum(rng.uniform(0, 1, n)),
            "sensor_4_avg": 1.0,
        }
    )
    df.loc[5, "power_1_avg"] = np.nan
    df.to_csv(farm / "datasets" / "7.csv", sep=";", index=False)

    start, end = n_train + 50, n_train + 150
    pd.DataFrame(
        {
            "event_id": [7],
            "event_label": ["anomaly"],
            # shifted like the anonymised timestamps in the real event_info files
            "event_start": ["2019-03-01 00:00:00"],
            "event_start_id": [start],
            "event_end": ["2019-03-02 00:00:00"],
            "event_end_id": [end],
            "event_description": ["Synthetic fault"],
        }
    ).to_csv(farm / "event_info.csv", sep=";", index=False)
    return root


@pytest.fixture()
def data_dir(tmp_path: Path) -> Path:
    return _write_farm(tmp_path)
