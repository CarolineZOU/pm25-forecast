"""Load the raw table, clean it, and build leak-free forecasting samples."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

CITIES = {"T": "Tianjin", "B": "Beijing", "S": "Shijiazhuang"}
POLLUTANTS = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3"]
WEATHER = ["temperature", "pressure", "humidity", "wind_speed", "dew_point", "precipitation"]
FEATURES = POLLUTANTS + WEATHER  # AQI is dropped: it is computed from PM2.5 itself.
_RENAME = {"tem": "temperature", "pre": "pressure", "hum": "humidity", "speed": "wind_speed",
           "dewpoint": "dew_point", "precipitation": "precipitation"}

TRAIN_END = "2021-12-31"
VALID_END = "2022-12-31"


def load_long(path: str | Path) -> pd.DataFrame:
    """Read the wide file (one column per city and variable) into a tidy date x city table."""
    raw = pd.read_csv(path)
    raw["date"] = pd.to_datetime(raw["date"].astype(str), format="%Y%m%d")
    parts = []
    for prefix, city in CITIES.items():
        cols = {c: _RENAME.get(c[2:], c[2:]) for c in raw.columns if c.startswith(f"{prefix}_")}
        part = raw[["date", *cols]].rename(columns=cols)
        part.insert(1, "city", city)
        parts.append(part)
    return pd.concat(parts, ignore_index=True).sort_values(["date", "city"], ignore_index=True)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fill gaps with past values only, so nothing from the future reaches an earlier day."""
    out = df.copy()
    out.loc[out["PM10"] <= 0, "PM10"] = np.nan
    out[FEATURES] = out.groupby("city")[FEATURES].ffill()
    return out


def to_cube(df: pd.DataFrame) -> tuple[np.ndarray, pd.DatetimeIndex, list[str]]:
    """Return an array of shape (days, cities, features) plus its date and city labels."""
    cities = list(CITIES.values())
    wide = df.pivot(index="date", columns="city", values=FEATURES)
    full = pd.date_range(wide.index.min(), wide.index.max(), freq="D")
    if len(full) != len(wide):
        raise ValueError("the daily series has missing dates")
    cube = np.stack([wide.xs(c, axis=1, level="city")[FEATURES].to_numpy(float) for c in cities], axis=1)
    return cube, pd.DatetimeIndex(wide.index), cities


def interpolated_days(cube: np.ndarray, min_run: int = 5) -> np.ndarray:
    """Flag days whose PM2.5 sits on a straight line for `min_run` or more days in any city.

    The source table fills some outages (for example 20 Oct - 1 Nov 2023) by linear
    interpolation. Those values were never measured, so they are never used as targets.
    """
    pm = cube[:, :, FEATURES.index("PM2.5")]
    flat = np.abs(np.diff(pm, n=2, axis=0)) < 0.51          # (days - 2, cities)
    flags = np.zeros(pm.shape, dtype=bool)
    for c in range(pm.shape[1]):
        start = None
        for i, f in enumerate([*flat[:, c], False]):
            if f and start is None:
                start = i
            elif not f and start is not None:
                if i - start + 2 >= min_run:
                    flags[start + 1:i + 1, c] = True      # interior points of the straight run
                start = None
    return flags.any(axis=1)


@dataclass
class Samples:
    """Forecasting samples. X[i] ends at `horizon` days before target_dates[i]."""
    X: np.ndarray             # (n, window, cities, features)
    season: np.ndarray        # (n, 2) sine and cosine of the target day of year
    y: np.ndarray             # (n, cities) PM2.5 on the target day
    target_dates: pd.DatetimeIndex
    last_input_dates: pd.DatetimeIndex
    measured: np.ndarray      # (n,) False when the target day was filled by interpolation

    def subset(self, mask: np.ndarray) -> "Samples":
        return Samples(self.X[mask], self.season[mask], self.y[mask],
                       self.target_dates[mask], self.last_input_dates[mask], self.measured[mask])


def make_samples(cube: np.ndarray, dates: pd.DatetimeIndex, window: int = 7, horizon: int = 1) -> Samples:
    if window < 1 or horizon < 1:
        raise ValueError("window and horizon must be at least 1")
    ends = np.arange(window - 1, len(dates) - horizon)
    X = np.stack([cube[e - window + 1:e + 1] for e in ends])
    y = cube[ends + horizon, :, FEATURES.index("PM2.5")]
    target = dates[ends + horizon]
    angle = 2 * np.pi * target.dayofyear.to_numpy() / 365.25
    measured = ~interpolated_days(cube)[ends + horizon]
    return Samples(X, np.column_stack([np.sin(angle), np.cos(angle)]), y, target, dates[ends], measured)


def split(s: Samples) -> tuple[Samples, Samples, Samples]:
    """Split by target date: 2017-2021 train, 2022 validation, 2023 test.

    Interpolated target days are dropped from every split.
    """
    d, ok = s.target_dates, s.measured
    train = (d <= TRAIN_END) & ok
    valid = (d > TRAIN_END) & (d <= VALID_END) & ok
    return s.subset(train), s.subset(valid), s.subset((d > VALID_END) & ok)
