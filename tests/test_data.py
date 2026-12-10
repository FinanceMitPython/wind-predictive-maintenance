import numpy as np

from windpm.data import load_feature_description, prepare_event


def test_prepare_event_selects_and_transforms_features(data_dir):
    event = prepare_event("Z", 7, data_dir)
    # averages only, counter and constant column dropped, angle split into sin/cos
    assert event.features == [
        "wind_speed_0_avg",
        "power_1_avg",
        "sensor_2_avg_sin",
        "sensor_2_avg_cos",
    ]
    assert not np.isnan(event.x_train).any()
    assert not np.isnan(event.x_test).any()


def test_prepare_event_splits_train_and_prediction(data_dir):
    event = prepare_event("Z", 7, data_dir)
    # status 4 rows (every 50th) are removed from training only
    assert len(event.x_train) == 600 - 12
    assert len(event.x_test) == 200
    assert event.in_event.sum() == 101
    assert event.test_normal.sum() == 200 - 4
    assert event.label == "anomaly"
    assert event.description == "Synthetic fault"


def test_feature_description_fixes_degree_sign(data_dir):
    desc = load_feature_description("Z", data_dir)
    assert desc.loc["sensor_2", "unit"] == "°"


def test_event_window_times_come_from_the_dataset(data_dir):
    event = prepare_event("Z", 7, data_dir)
    window = event.test_time[event.in_event]
    assert event.event_start == window.min()
    assert event.event_end == window.max()
