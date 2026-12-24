from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pm25.data import FEATURES, clean, interpolated_days, load_long, make_samples, split, to_cube
from pm25.evaluate import errors, skill_interval
from pm25.models import Climatology, boosting, city_graph, persistence

DATA = Path(__file__).resolve().parents[1] / "data" / "bth_air_quality_2017_2023.csv"


@pytest.fixture(scope="module")
def prepared():
    return to_cube(clean(load_long(DATA)))


def test_inputs_end_before_the_target_day(prepared):
    cube, dates, _ = prepared
    for horizon in (1, 3):
        s = make_samples(cube, dates, horizon=horizon)
        assert ((s.target_dates - s.last_input_dates).days == horizon).all()


def test_changing_the_future_does_not_change_inputs(prepared):
    cube, dates, _ = prepared
    before = make_samples(cube, dates)
    altered = cube.copy()
    altered[1000:] = -999.0
    after = make_samples(altered, dates)
    past = before.last_input_dates < dates[1000]
    np.testing.assert_array_equal(before.X[past], after.X[past])


def test_gap_filling_uses_only_the_past():
    df = load_long(DATA)
    cut = pd.Timestamp("2021-06-30")
    filled = clean(df)
    pd.testing.assert_frame_equal(filled[filled.date <= cut], clean(df[df.date <= cut]))


def test_aqi_is_not_a_feature():
    assert "AQI" not in FEATURES


def test_splits_are_ordered_and_disjoint(prepared):
    cube, dates, _ = prepared
    train, valid, test = split(make_samples(cube, dates))
    assert train.target_dates.max() < valid.target_dates.min()
    assert valid.target_dates.max() < test.target_dates.min()
    assert test.target_dates.year.unique().tolist() == [2023] and len(test.y) == 365 - 11  # 11 interpolated days dropped


def test_persistence_is_todays_value(prepared):
    cube, dates, _ = prepared
    s = make_samples(cube, dates)
    np.testing.assert_array_equal(persistence(s)[1:], s.y[:-1])


def test_graph_rows_sum_to_one_and_near_cities_weigh_more():
    g = city_graph(np.array([[0, 120, 320], [120, 0, 280], [320, 280, 0]], float))
    np.testing.assert_allclose(g.sum(axis=1), 1)
    assert g[0, 0] > g[0, 1] > g[0, 2]


def test_metrics_on_known_values():
    y = np.array([[0.0], [100.0]])
    assert errors(y, y) == {"RMSE": 0.0, "MAE": 0.0}
    assert errors(y, y + 3) == {"RMSE": 3.0, "MAE": 3.0}
    rng = np.random.default_rng(0)
    y = rng.normal(size=(200, 1))
    assert skill_interval(y, y + 1, y + 1)[0] == pytest.approx(0)


def test_models_return_one_forecast_per_city(prepared):
    cube, dates, _ = prepared
    train, _, test = split(make_samples(cube, dates))
    assert Climatology().fit(train).predict(test).shape == test.y.shape
    assert boosting(6, 0.06).fit(train).predict(test).shape == test.y.shape


def test_interpolated_days_are_never_targets(prepared):
    cube, dates, _ = prepared
    flags = interpolated_days(cube)
    assert flags[dates.get_loc(pd.Timestamp("2023-10-25"))]
    assert not flags[dates.get_loc(pd.Timestamp("2023-01-15"))]
    for part in split(make_samples(cube, dates, window=7, horizon=1)):
        assert not set(part.target_dates) & set(dates[flags])


def test_straight_runs_are_flagged_but_short_ones_are_not():
    pm = np.array([10, 30, 12, 20, 30, 40, 50, 60, 5, 7, 9, 40], dtype=float)
    cube = np.zeros((len(pm), 1, len(FEATURES)))
    cube[:, 0, FEATURES.index("PM2.5")] = pm
    assert interpolated_days(cube).tolist() == [False] * 4 + [True] * 3 + [False] * 5
