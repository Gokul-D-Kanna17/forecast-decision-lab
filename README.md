# ForecastDecisionLab

Compare demand forecasts by the operating decisions they induce, not just
prediction error. This v0.2.0 toolkit is an independent implementation
with synthetic inputs, no borrowed thesis data or code, and no runtime
dependencies. It is not a validated production inventory planner.

```sh
python -m pip install .
forecast-decision-lab run examples/demo.json --out demo-output
python -m unittest discover -s tests -v
```

Without installation, prefix the equivalent `python -m forecast_decision_lab`
and test commands with `PYTHONPATH=src`.

The CLI writes per-day state to `daily.csv`, scenario-specific metrics and ranks
to `summary.json`, and the resolved settings, Python version and output
SHA-256 digests to `manifest.json`. It refuses to overwrite an existing
experiment. Use `examples/demo.json` as a starting point. For custom demand,
pass an array of nonnegative daily integers as `demand` and set
`burn_in`, `shock_start`, and `shock_end` to fit the series. Shock indexes are
zero-based with an exclusive end; set start and end equal to turn shocks off.

## Experimental contract

- One item, one location, observed unconstrained demand, full backordering
  and no capacity constraints; one-day review and positive integer lead time.
- Each day receives due orders first, fills old backlog before new demand,
  then orders up to the ceiling of nominal lead-time forecast demand plus a
  fixed safety stock. Inventory position includes all outstanding orders
  and subtracts backlog. The policy does not anticipate unknown delay values.
- Demand, supply and combined shocks share the normal scenario's sample path.
  Demand shocks add a fixed number of units. Supply shocks delay orders
  placed during the window by a fixed
  number of days (orders can arrive out of sequence).
- Models see only demand observed through the order day. The benchmark scores
  one-day-ahead MAE for target days in the evaluation window; decisions use
  the full nominal lead-time horizon. The first day has no forecast error.
  The secondary lead-window MAE scores absolute error of the cumulative
  nominal lead-time total using only wholly observed evaluation windows.
  It is null if no full window is available.
- Fill rate is the share of contemporaneous units immediately served; zero
  evaluated demand gives null fill rate. Cost is a weighted sum of end-of-day
  stock and backlog. There is no terminal inventory or backlog adjustment.
- Ranks are within each scenario, with exact ties and competition ranking.
  Regret is the difference from the least expensive tested model, not an
  optimality claim. One paired path is descriptive, not an inferential test.

The Python API accepts any callable with signature
`forecaster(history: tuple[int, ...], horizon: int) -> Sequence[float]` in
`forecast_decision_lab.simulation.replay`. Supply a causal fit/predict adapter
when benchmarking your own model, and do not close over future actuals.
Three core baselines are persistence, trailing mean, and seasonal naive.
Multi-item, perishability, multi-echelon, and service-target calibration are
outside this first iteration.

## Further reading

- [Python API and assumptions](docs/API.md)
- [Synthetic rank-reversal notebook](examples/rank_reversal.ipynb)

## Replicated benchmarks

```sh
forecast-decision-lab run examples/replicated.json --out paired-output
python -m pip install '.[ml]'
forecast-decision-lab run examples/replicated_ml.json --out ridge-output
```

The Ridge adapter refits at each forecast origin using only observed lags.
It falls back to the last observed value on short or constant histories.
The ML example is intentionally small for a smoke test, not a basis for a
conclusion about forecasting accuracy. Fix a reference model before running
a comparison. Read the [reproduction guide](docs/REPRODUCTION.md) for precise
output interpretation and a hash-locked Linux installation.
