"""Paired trace-level comparisons; no pooling across scenarios."""
from dataclasses import asdict
from math import sqrt
import random
from statistics import fmean, stdev
from typing import Sequence

from .benchmark import Outcome

METRICS = ("mae", "lead_window_mae", "fill_rate", "mean_stock", "mean_backlog", "mean_cost")


def paired_statistics(differences: Sequence[float], *, seed: int,
                      draws: int = 2000) -> dict:
    """Summarize differences; a percentile bootstrap resamples whole pairs."""
    if type(draws) is not int or draws < 2:
        raise ValueError("bootstrap draws must be an integer >= 2")
    n = len(differences)
    result = dict(n=n, mean=fmean(differences) if n else None,
                  sample_sd=None, standard_error=None, ci95_percentile=None)
    if n < 2:
        return result
    sd = stdev(differences)
    rng = random.Random(seed)
    means = sorted(fmean(rng.choices(differences, k=n)) for _ in range(draws))
    def percentile(probability):
        index = probability * (len(means) - 1)
        low = int(index)
        fraction = index - low
        return means[low] + fraction*(means[min(low + 1, len(means) - 1)] - means[low])
    result.update(sample_sd=sd, standard_error=sd/sqrt(n),
                  ci95_percentile=[percentile(0.025), percentile(0.975)])
    return result


def summarize_cohort(traces: dict[int, dict[str, Outcome]], reference: str,
                     *, seed: int) -> dict:
    """Group outcomes by the same seed before calculating any contrast."""
    if not traces:
        raise ValueError("at least one trace is required")
    model_names = tuple(next(iter(traces.values())))
    if reference not in model_names or any(set(row) != set(model_names) for row in traces.values()):
        raise ValueError("all paired traces must contain the same models and reference")
    model_results = {}
    for model in model_names:
        means, contrasts = {}, {}
        for metric in METRICS:
            values = [getattr(row[model], metric) for _, row in sorted(traces.items())]
            refs = [getattr(row[reference], metric) for _, row in sorted(traces.items())]
            known = [value for value in values if value is not None]
            means[metric] = fmean(known) if known else None
            if model != reference:
                differences = [value - ref for value, ref in zip(values, refs)
                               if value is not None and ref is not None]
                contrasts[metric] = paired_statistics(differences, seed=seed)
        model_results[model] = dict(means=means, model_minus_reference=contrasts)
    return dict(models=model_results,
                traces={s: {k: asdict(v) for k, v in row.items()} for s, row in traces.items()})
