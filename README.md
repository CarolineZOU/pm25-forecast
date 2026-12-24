# PM2.5 forecasts for Beijing, Tianjin and Shijiazhuang

This project predicts daily PM2.5 in three northern Chinese cities, one and three days
ahead. It grew out of a paper my team wrote in 2025 for the National Statistical Modeling
Competition (undergraduate first prize, Jiangsu division). The paper and its code are in
[Thesis/stgcn-air-quality](https://github.com/CarolineZOU/Thesis/tree/main/stgcn-air-quality).

For this version I rewrote the pipeline so that a forecast only uses data from before the
target day. I trained on 2017–2021, picked settings on 2022 and kept 2023 for the final test.

## Results

Test year 2023, 354 days per city. RMSE and MAE are in µg/m³. "Gain" is how much lower the
RMSE is than the better of the two simple baselines, with a 95% bootstrap interval.

| Model | 1 day ahead: RMSE | MAE | gain vs. persistence | 3 days ahead: RMSE | MAE | gain vs. monthly average |
|---|---:|---:|---|---:|---:|---|
| Persistence (same as the last observed day) | 29.9 | 18.8 | baseline | 44.3 | 30.9 | |
| Monthly average, 2017–2021 | 34.3 | 26.2 | | 34.2 | 26.2 | baseline |
| Gradient boosting | 23.9 | 15.5 | 20% (10% to 26%) | 30.3 | 21.0 | 12% (5% to 21%) |
| Graph network (graph convolution + GRU) | 24.1 | 15.8 | 19% (10% to 25%) | 31.2 | 22.7 | 9% (3% to 17%) |

![RMSE by model, 1 and 3 days ahead](figures/error_by_model.png)

For the next day, both models have about a fifth less error than persistence. Three days
ahead, persistence is no longer much use (RMSE 44.3), so I compare with the monthly
average instead; the gain is smaller but still there.

Both models also beat both baselines in each city separately
([metrics_by_city.csv](results/metrics_by_city.csv)). I trained the graph network with five
random seeds, and its RMSE stayed between 24.1 and 24.6 for one day and between 31.2 and
31.4 for three days. The table uses the average of the five forecasts.

![Observed and forecast PM2.5, October to December 2023](figures/autumn_2023_forecasts.png)

## Data

Daily averages for the three cities from 1 January 2017 to 31 December 2023:

- six pollutants (PM2.5, PM10, SO₂, NO₂, CO, O₃) from China's national air quality
  monitoring network;
- six weather variables (temperature, pressure, humidity, wind speed, dew point,
  precipitation) from the ECMWF ERA5 reanalysis.

Some gaps in the source table had been filled with straight lines, for example 20 October
to 1 November 2023 in all three cities. Nobody measured those values, so I don't use them
as targets. The code flags PM2.5 that sits on a straight line for five days or more, which
removes 80 days in total and 11 in 2023. Other gaps are filled with the last known value.
I left AQI out of the inputs because it is calculated from PM2.5.

## Method

- **Input:** the past 7 days of all 12 variables in all 3 cities, plus the time of year.
- **Baselines:** the last observed day, and the 2017–2021 average for that month.
- **Gradient boosting:** one scikit-learn histogram model per city, fitted to log PM2.5.
  Tree size and learning rate come from a small grid search on 2022.
- **Graph network:** a graph convolution mixes the three cities' features for each day,
  with closer cities weighted more. A GRU then reads the week, and a linear layer gives
  the forecast. Trained in PyTorch with Adam, with early stopping on 2022.
- **Intervals:** block bootstrap with 14-day blocks and 2,000 resamples, because pollution
  on one day is correlated with the next.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest                      # 11 tests
python -m pm25.run          # writes results/, under a minute on a laptop CPU
python -m pm25.figures      # writes figures/
```

If PyTorch and scikit-learn hang on macOS, set `OMP_NUM_THREADS=1`.
Gradient boosting results can change slightly with the scikit-learn version (about 0.01 in
RMSE when I checked).

## Files

```
data/        bth_air_quality_2017_2023.csv
src/pm25/    data.py, models.py, evaluate.py, run.py, figures.py
tests/       test_pipeline.py
results/     metrics, by-city metrics, seed range, one-day test predictions
figures/     the two charts above
```

## What I'd try next

- Use weather forecasts for the target day. I expect this to help most at three days.
- Add more cities or individual monitoring stations to the graph.
- Test on 2024 and later data.
