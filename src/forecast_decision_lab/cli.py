"""Run a reproducible paired benchmark using JSON experiment settings."""
import argparse
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import sys
import platform

from . import __version__
from .benchmark import rank_results, summarize
from .models import registry, SklearnRidge
from .replication import summarize_cohort
from .simulation import checked_int, replay

DEFAULT = dict(days=120, seed=7, base_demand=8, lead_time=3, initial_stock=24,
               safety_stock=4, burn_in=14, holding_cost=1, backlog_cost=5,
               shock_start=40, shock_end=55, demand_increase=10, receipt_delay=3,
               models=["naive", "moving_average", "seasonal_naive"], demand=None,
               replications=1, reference_model=None)


def parse_config(path: Path) -> dict:
    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate config key: {key}")
            result[key] = value
        return result
    raw = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_keys)
    if not isinstance(raw, dict):
        raise ValueError("config must be a JSON object")
    if unknown := raw.keys() - DEFAULT.keys():
        raise ValueError(f"unknown config fields: {', '.join(sorted(unknown))}")
    config = DEFAULT | raw
    for name in ("seed", "base_demand", "days", "lead_time", "initial_stock", "safety_stock",
                 "burn_in", "shock_start", "shock_end", "demand_increase", "receipt_delay", "replications"):
        checked_int(config[name], name, {"days": 2, "lead_time": 1, "replications": 1}.get(name, 0))
    custom = config["demand"]
    if custom is not None:
        if not isinstance(custom, list) or len(custom) < 2:
            raise ValueError("custom demand must be an array of at least two daily values")
        for value in custom:
            checked_int(value, "demand")
        if "days" in raw and raw["days"] != len(custom):
            raise ValueError("days does not match custom demand length")
        config["days"] = len(custom)
    if "burn_in" not in raw:
        config["burn_in"] = min(config["burn_in"], config["days"] - 1)
    if "shock_start" not in raw:
        config["shock_start"] = min(config["shock_start"], config["days"])
    if "shock_end" not in raw:
        config["shock_end"] = max(config["shock_start"], min(config["shock_end"], config["days"]))
    if not config["burn_in"] < config["days"]:
        raise ValueError("burn_in must be less than days")
    if not config["shock_start"] <= config["shock_end"] <= config["days"]:
        raise ValueError("require 0 <= shock_start <= shock_end <= days")
    names = config["models"]
    if (not isinstance(names, list) or not names or
        any(not isinstance(n, str) or n not in registry() for n in names)
            or len(set(names)) != len(names)):
        raise ValueError("models must list distinct registered models")
    reps = config["replications"]
    reference = config["reference_model"]
    if reps > 1 and (custom is not None or len(names) < 2 or reference is None):
        raise ValueError("multiple replications require synthetic demand, at least two models and an explicit reference_model")
    if reference is not None and (not isinstance(reference, str) or reference not in names):
        raise ValueError("reference_model must be one of the selected models")
    if reps > 100 or 4*reps*config["days"]*len(names) > 500_000:
        raise ValueError("benchmark limit: 100 replications and 500,000 daily rows")
    return config


def _trace(config: dict, seed: int, index: int, rows: list) -> dict:
    rng = random.Random(seed)
    baseline = config["demand"] if config["demand"] is not None else [
        max(0, config["base_demand"] + rng.randint(-2, 2)) for _ in range(config["days"])]
    in_shock = [config["shock_start"] <= t < config["shock_end"] for t in range(config["days"])]
    raise_demand = [d + config["demand_increase"] * active for d, active in zip(baseline, in_shock)]
    supply_delay = [config["receipt_delay"] * active for active in in_shock]
    results = {}
    models = registry()
    for scenario, demand, delays in (("normal", baseline, None), ("demand", raise_demand, None),
                                     ("supply", baseline, supply_delay), ("combined", raise_demand, supply_delay)):
        metrics = {}
        for name in config["models"]:
            records = replay(demand, models[name], receipt_delays=delays,
                             **{k: config[k] for k in ("lead_time", "initial_stock", "safety_stock")})
            metrics[name] = summarize(records, **{k: config[k] for k in ("burn_in", "holding_cost", "backlog_cost")})
            for record in records:
                row = asdict(record)
                row["next_forecast"] = json.dumps(row["next_forecast"], separators=(",", ":"))
                identity = dict(replication=index, seed=seed) if config["reference_model"] is not None else {}
                rows.append(dict(scenario=scenario, model=name, **identity, **row))
        results[scenario] = metrics
    return results


def execute(config: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    daily, summary = out / "daily.csv", out / "summary.json"
    manifest = out / "manifest.json"
    if any(p.exists() or p.is_symlink() for p in (daily, summary, manifest)):
        raise ValueError("output files already exist; use a different directory")
    if "sklearn_ridge" in config["models"]:
        SklearnRidge._ridge_class()
    rows: list[dict] = []
    seed = config["seed"]
    num = config["replications"]
    if config["reference_model"] is None:
        results = {name: rank_results(metrics)
                   for name, metrics in _trace(config, seed, 0, rows).items()}
    else:
        cohorts: dict = {}
        for index in range(num):
            trace_seed = seed + index
            for name, metrics in _trace(config, trace_seed, index, rows).items():
                cohorts.setdefault(name, {})[trace_seed] = metrics
        reference = config["reference_model"]
        results = dict(schema_version=2, reference_model=reference, replications=num,
                       scenarios={name: summarize_cohort(group, reference, seed=seed)
                                  for name, group in cohorts.items()})
    with daily.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    def write_json(path, data):
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
    write_json(summary, results)
    dependencies = {}
    if "sklearn_ridge" in config["models"]:
        from importlib.metadata import version
        dependencies = {name: version(name) for name in ("scikit-learn", "numpy", "scipy")}
    write_json(manifest, dict(version=__version__, python=platform.python_version(),
                              dependencies=dependencies, config=config,
                              sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                      for p in (daily, summary)}))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    run = subs.add_parser("run", help="run a paired benchmark")
    run.add_argument("config", type=Path)
    run.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        execute(parse_config(args.config), args.out)
    except (OSError, ValueError, OverflowError) as error:
        print(f"forecast-decision-lab: {error}", file=sys.stderr)
        return 2
    return 0
