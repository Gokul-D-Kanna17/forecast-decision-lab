"""Summarize paired results on a common scoring window."""
from collections import Counter
from dataclasses import asdict, dataclass
from math import isfinite
from statistics import fmean
from .simulation import Day, checked_int


@dataclass(frozen=True)
class Outcome:
    mae: float
    fill_rate: float | None
    mean_stock: float
    mean_backlog: float
    mean_cost: float
    forecast_pairs: int
    lead_window_mae: float | None = None
    lead_window_pairs: int = 0


def summarize(days: list[Day], *, burn_in: int = 0, holding_cost: float = 1,
              backlog_cost: float = 5) -> Outcome:
    checked_int(burn_in, "burn_in")
    if len(days) <= max(1, burn_in):
        raise ValueError("not enough days for evaluation")
    for value in (holding_cost, backlog_cost):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value < 0:
            raise ValueError("unit costs must be finite and nonnegative")
    evaluation = days[burn_in:]
    errors = [abs(days[t-1].next_forecast[0] - days[t].demand)
              for t in range(max(1, burn_in), len(days))]
    lead_errors = []
    for t in range(max(1, burn_in), len(days)):
        forecast = days[t-1].next_forecast
        target_end = t + len(forecast)
        if target_end <= len(days):
            lead_errors.append(abs(sum(forecast) - sum(d.demand for d in days[t:target_end])))
    total_demand = sum(d.demand for d in evaluation)
    return Outcome(fmean(errors),
                   sum(d.immediate_fill for d in evaluation) / total_demand if total_demand else None,
                   fmean(d.end_stock for d in evaluation),
                   fmean(d.end_backlog for d in evaluation),
                   fmean(holding_cost*d.end_stock + backlog_cost*d.end_backlog for d in evaluation),
                   len(errors), fmean(lead_errors) if lead_errors else None, len(lead_errors))


def rank_results(outcomes: dict[str, Outcome]) -> dict[str, dict]:
    """Competition ranks (exact ties; with gaps), and absolute cost regret."""
    if not outcomes:
        raise ValueError("at least one outcome is required")
    counts_mae = Counter(x.mae for x in outcomes.values())
    counts_cost = Counter(x.mean_cost for x in outcomes.values())
    def ranks(counts):
        rank = 1
        result = {}
        for value, count in sorted(counts.items()):
            result[value] = rank
            rank += count
        return result
    mae_ranks, cost_ranks = ranks(counts_mae), ranks(counts_cost)
    best = min(counts_cost)
    return {name: {**asdict(x), "mae_rank": mae_ranks[x.mae],
                   "cost_rank": cost_ranks[x.mean_cost],
                   "rank_gap": cost_ranks[x.mean_cost] - mae_ranks[x.mae],
                   "cost_regret_per_day": x.mean_cost - best}
            for name, x in outcomes.items()}
