# Python API

`forecast_decision_lab.simulation.replay(demand, forecaster, *, lead_time,
initial_stock=0, safety_stock=0, receipt_delays=None)` returns one `Day`
per input observation. A demand or receipt-delay trace is a sequence of
nonnegative integers; nominal lead time is a positive integer in days.
An order placed at the end of day t reaches the start of day t + lead_time
+ receipt_delays[t]. The target stock position is based on nominal lead time,
not future realized delays. Remaining pipeline and backlog at experiment end
are traceable but not assigned a terminal cost.

A forecaster is a callable with signature
`(history: tuple[int, ...], horizon: int) -> Sequence[float]` and must produce
finite, nonnegative predictions for the requested horizon. Its first value
predicts tomorrow. Refit or update a machine-learning estimator on rows built
from that history only; preprocessing and selection must also respect the
forecast origin. Passing a callable does not let the package detect future
data captured by the caller or upstream training pipeline.

`forecast_decision_lab.benchmark.summarize(days, *, burn_in=0,
holding_cost=1, backlog_cost=5)` produces an `Outcome` for the scoring
window; warm-up days still affect inventory state. Costs are per end-of-day
unit. Choose cost weights before a comparison, and record units in an external
study protocol. `rank_results({model_name: outcome, ...})` compares outcomes
for the same scenario and window; it does not itself enforce the pairing.
Use the CLI to keep trace and configuration fixed across models.

For a concrete worked example see
[`examples/rank_reversal.ipynb`](../examples/rank_reversal.ipynb).

## Replicated comparisons

Use the CLI configuration with more than one synthetic replication to compare
each model against a preselected reference. For each replication, all models
share the same base demand path and use the same scenario transformation.
The experimental unit for uncertainty is the whole trace, not days or
model-scenario rows. Scenarios that reuse a base seed are not independent.
Fixed user-provided demand arrays are single-trace experiments, not repeated
sampling from a generator.

Report candidate minus reference, not the difference of two unpaired means.
For error and cost, a negative delta favors the candidate; for fill rate,
a positive delta favors it. Stock and backlog are quantities, not percentages.
Undefined fill rates are paired out. Review eligible-pair counts, and do not
substitute zero for missing comparisons.
