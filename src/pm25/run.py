"""Run the whole experiment: python -m pm25.run"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import models
from .data import clean, load_long, make_samples, split, to_cube
from .evaluate import errors, skill_interval

ROOT = Path(__file__).resolve().parents[2]
DISTANCE_KM = np.array([[0, 120, 320], [120, 0, 280], [320, 280, 0]], dtype=float)  # T, B, S
SEEDS = range(5)


def rmse(y, p):
    return errors(y, p)["RMSE"]


def pick(candidates, train, valid):
    """Choose settings on 2022 only; the 2023 test year is never consulted."""
    scored = [(rmse(valid.y, make().fit(train).predict(valid)), i) for i, make in enumerate(candidates)]
    return candidates[min(scored)[1]]


def forecast_all(horizon: int, cube, dates) -> tuple[dict, object, list]:
    train, valid, test = split(make_samples(cube, dates, window=7, horizon=horizon))
    preds = {"Persistence": models.persistence(test),
             "Monthly average": models.Climatology().fit(train).predict(test)}
    best = pick([lambda l=l, r=r: models.boosting(l, r) for l in (6, 15) for r in (0.03, 0.06)], train, valid)
    preds["Gradient boosting"] = best().fit(train).predict(test)
    runs = [models.GraphForecaster(models.city_graph(DISTANCE_KM), seed=s).fit(train, valid).predict(test)
            for s in SEEDS]
    preds["Graph network"] = np.mean(runs, axis=0)
    scores = [rmse(test.y, r) for r in runs]
    return preds, test, [round(min(scores), 2), round(max(scores), 2)]


def main() -> None:
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    df = clean(load_long(ROOT / "data" / "bth_air_quality_2017_2023.csv"))
    cube, dates, cities = to_cube(df)
    table, per_city, spreads = [], [], {}
    for horizon in (1, 3):
        preds, test, spreads[f"{horizon} day"] = forecast_all(horizon, cube, dates)
        for name, p in preds.items():
            row = {"horizon_days": horizon, "model": name, **errors(test.y, p)}
            for base, tag in (("Persistence", "persistence"), ("Monthly average", "monthly")):
                if base != name:
                    gain, low, high = skill_interval(test.y, p, preds[base])
                    row |= {f"cut_vs_{tag}": gain, f"cut_vs_{tag}_low": low, f"cut_vs_{tag}_high": high}
            table.append(row)
            per_city += [{"horizon_days": horizon, "model": name, "city": c, **errors(test.y[:, [i]], p[:, [i]])}
                         for i, c in enumerate(cities)]
        if horizon == 1:
            frame = pd.DataFrame(test.y, index=test.target_dates, columns=[f"{c}|actual" for c in cities])
            for name, p in preds.items():
                for i, c in enumerate(cities):
                    frame[f"{c}|{name}"] = p[:, i]
            frame.round(2).to_csv(out / "test_predictions_1day.csv", index_label="date")
    cuts = [f"cut_vs_{tag}{end}" for tag in ("persistence", "monthly") for end in ("", "_low", "_high")]
    table = pd.DataFrame(table)[["horizon_days", "model", "RMSE", "MAE", *cuts]].round(3)
    table.to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(per_city).round(3).to_csv(out / "metrics_by_city.csv", index=False)
    (out / "graph_network_seed_range.json").write_text(json.dumps(spreads, indent=2) + "\n")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
