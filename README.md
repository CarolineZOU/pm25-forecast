# Next-day PM2.5 forecasting for Beijing, Tianjin and Shijiazhuang

A reproducible rebuild of my 2025 competition entry, a spatio-temporal graph network
for air quality in the Beijing–Tianjin–Hebei region (National Statistical Modeling
Competition, Jiangsu division: undergraduate first prize, team). The original paper and
code are in [Thesis/stgcn-air-quality](https://github.com/CarolineZOU/Thesis/tree/main/stgcn-air-quality).

The rebuild is set up as a forecasting problem from the start: every input ends before
the target day, settings are chosen on 2022 only, and the 2023 test year is used once,
for the final numbers. Unit tests check that no input can see the future.

## Results on the held-out 2023 test year

354 test days per city (11 interpolated days removed, see *Data*). RMSE and MAE in µg/m³.
"Gain" is the RMSE reduction against the stronger simple baseline at each horizon, with
a 95% block-bootstrap interval.

| Model | 1 day ahead: RMSE | MAE | gain vs. persistence | 3 days ahead: RMSE | MAE | gain vs. monthly average |
|---|---:|---:|---|---:|---:|---|
| Persistence (tomorrow = today) | 29.9 | 18.8 | baseline | 44.3 | 30.9 | — |
| Monthly average, 2017–2021 | 34.3 | 26.2 | — | 34.2 | 26.2 | baseline |
| Gradient boosting | 23.9 | 15.5 | 20% (10% to 26%) | 30.3 | 21.0 | 12% (5% to 21%) |
| Graph network (graph convolution + GRU) | 24.1 | 15.8 | 19% (10% to 25%) | 31.2 | 22.7 | 9% (3% to 17%) |

![RMSE by model, 1 and 3 days ahead](figures/error_by_model.png)

- **One day ahead, both models cut RMSE by about a fifth against persistence**, the
  standard reference for short-range forecasts. Both intervals exclude zero.
- **Three days ahead, both models still beat the stronger baseline.** Persistence falls
  to 44.3 and the monthly average becomes the bar to clear; gradient boosting and the
  graph network improve on it by 12% and 9%, again with intervals above zero.
- **The gains hold city by city.** In Beijing, Tianjin and Shijiazhuang separately,
  both models have lower RMSE than both baselines at both horizons
  (`results/metrics_by_city.csv`).
- **The graph network is stable across seeds.** Five training runs range from 24.1 to
  24.6 one day ahead and from 31.2 to 31.4 three days ahead; the table reports the
  average of their forecasts.

![Observed and forecast PM2.5, October to December 2023](figures/autumn_2023_forecasts.png)

## Data

Daily averages for Beijing, Tianjin and Shijiazhuang, 1 Jan 2017 to 31 Dec 2023:
six pollutants (PM2.5, PM10, SO₂, NO₂, CO, O₃) from China's national air quality
monitoring network (Ministry of Ecology and Environment), and six weather variables
(temperature, pressure, humidity, wind speed, dew point, precipitation) from the
ECMWF ERA5 reanalysis, as compiled for the competition entry.

Some outages in the source table were filled by straight-line interpolation, for
example 20 October to 1 November 2023 in all three cities. Those values were never
measured, so the pipeline detects them (PM2.5 on a straight line for five or more
days) and never uses them as targets: 80 days in all, 11 of them in 2023. Other gaps
are filled forward only, so no value ever borrows from the future. AQI is left out of
the inputs because it is computed from PM2.5 itself.

## Method

- **Samples.** Each sample is the past 7 days of all 12 variables in all 3 cities, plus
  the target day's season (sine and cosine of day of year).
- **Split by time.** Train on 2017 to 2021, choose settings on 2022, test on 2023.
- **Baselines.** Persistence (the last observed day) and the training years' average
  for the calendar month.
- **Gradient boosting.** One histogram gradient-boosting model per city on log PM2.5,
  using all three cities' past week. Tree size and learning rate are picked on 2022
  from a small grid.
- **Graph network.** On each day, a graph convolution mixes each city's features with
  its neighbours', weighted by a Gaussian kernel of inter-city distance; a GRU then
  reads the week, and a linear head adds season and a city indicator. Trained on log
  PM2.5 with Adam and early stopping on 2022; five seeds, averaged.
- **Uncertainty.** Days are resampled in 14-day blocks, 2,000 times, because
  neighbouring days are correlated.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest                      # 11 tests: no look-ahead, ordered splits, gap handling, metrics
python -m pm25.run          # writes results/ (under a minute on a laptop CPU)
python -m pm25.figures      # writes figures/
```

`pytest` finds the package through `pyproject.toml`; for the two `python -m` commands,
run `pip install -e .` first or set `PYTHONPATH=src`. On macOS, if PyTorch and
scikit-learn hang together, run with `OMP_NUM_THREADS=1`.

## Layout

```
data/        bth_air_quality_2017_2023.csv
src/pm25/    data.py (loading, gap handling, samples, split), models.py,
             evaluate.py (metrics, block bootstrap), run.py, figures.py
tests/       test_pipeline.py
results/     metrics.csv, metrics_by_city.csv, graph_network_seed_range.json,
             test_predictions_1day.csv
figures/     the two charts above
```

## Next steps

- Feed in forecast weather for the target day (from a numerical weather model), as
  operational systems do; this should help most three days ahead.
- Extend the graph from three cities to the region's full monitoring-station network.
- Evaluate on further held-out years as new data are released.
