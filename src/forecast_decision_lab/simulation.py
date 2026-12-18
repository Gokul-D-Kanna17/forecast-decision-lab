"""Causal daily single-item backorder replay."""
from dataclasses import dataclass
from math import ceil, isfinite
from typing import Callable, Sequence

Forecaster = Callable[[tuple[int, ...], int], Sequence[float]]


def checked_int(value: object, name: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


@dataclass(frozen=True)
class Day:
    day: int
    demand: int
    arrivals: int
    immediate_fill: int
    backlog_fill: int
    end_stock: int
    end_backlog: int
    order: int
    pipeline: int
    next_forecast: tuple[float, ...]


def replay(demand: Sequence[int], forecaster: Forecaster, *, lead_time: int,
           initial_stock: int = 0, safety_stock: int = 0,
           receipt_delays: Sequence[int] | None = None) -> list[Day]:
    """Receive, serve existing backlog then new demand, forecast, and order.

    Nominal lead L places today's order at the start of day t+L, adjusted
    by an exogenous order-day delay. Unknown future delays are not shown
    to the forecast or the policy. Policy uses the nominal L-day forecast.
    """
    lead = checked_int(lead_time, "lead_time", 1)
    stock = checked_int(initial_stock, "initial_stock")
    safety = checked_int(safety_stock, "safety_stock")
    path = tuple(checked_int(x, "demand") for x in demand)
    if not path:
        raise ValueError("demand must not be empty")
    delays = (0,) * len(path) if receipt_delays is None else tuple(
        checked_int(x, "receipt delay") for x in receipt_delays)
    if len(delays) != len(path):
        raise ValueError("receipt_delays must match demand length")
    pending: dict[int, int] = {}
    pipeline = backlog = 0
    days = []
    for t, new in enumerate(path):
        incoming = pending.pop(t, 0)
        stock += incoming
        pipeline -= incoming
        served_old = min(stock, backlog)
        stock -= served_old
        backlog -= served_old
        served_new = min(stock, new)
        stock -= served_new
        backlog += new - served_new
        raw = tuple(forecaster(path[:t + 1], lead))
        if len(raw) != lead or any(isinstance(v, bool) or not isinstance(v, (int, float))
                                   or not isfinite(v) or v < 0 for v in raw):
            raise ValueError("forecast must contain lead_time finite nonnegative numbers")
        forecasts = tuple(float(v) for v in raw)
        target = ceil(sum(forecasts)) + safety
        order = max(0, target - (stock + pipeline - backlog))
        if order:
            arrival_day = t + lead + delays[t]
            pending[arrival_day] = pending.get(arrival_day, 0) + order
            pipeline += order
        days.append(Day(t, new, incoming, served_new, served_old, stock, backlog,
                        order, pipeline, forecasts))
    return days
