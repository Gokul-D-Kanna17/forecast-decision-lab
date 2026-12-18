import csv
import importlib.util
import json
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
import unittest

from forecast_decision_lab.cli import main, parse_config
from forecast_decision_lab.models import SklearnRidge
from forecast_decision_lab.replication import paired_statistics
from forecast_decision_lab.simulation import replay


class MultiTraceTests(unittest.TestCase):
    def config(self, tmp, **kwargs):
        config = Path(tmp) / "config.json"
        config.write_text(json.dumps(kwargs), encoding="utf-8")
        return config

    def test_cohort_matches_seed_level_differences(self):
        with TemporaryDirectory() as tmp:
            config = self.config(tmp, days=30, burn_in=7, shock_start=10, shock_end=15,
                                 replications=4, reference_model="naive")
            a, b = [Path(tmp)/name for name in ("a", "b")]
            for out in (a, b):
                self.assertEqual(main(["run", str(config), "--out", str(out)]), 0)
            for name in ("daily.csv", "summary.json", "manifest.json"):
                self.assertEqual((a/name).read_bytes(), (b/name).read_bytes())
            with (a/"daily.csv").open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 4*3*4*30)
            by_key = {}
            for row in rows:
                by_key.setdefault((row["scenario"], row["seed"], row["day"]), set()).add(row["demand"])
            self.assertTrue(all(len(demand) == 1 for demand in by_key.values()))
            summary = json.loads((a/"summary.json").read_text())
            self.assertEqual(summary["schema_version"], 2)
            result = summary["scenarios"]["normal"]
            expected = fmean(r["moving_average"]["mean_cost"] - r["naive"]["mean_cost"]
                             for r in result["traces"].values())
            actual = result["models"]["moving_average"]["model_minus_reference"]["mean_cost"]
            self.assertEqual(actual["n"], 4)
            self.assertEqual(actual["mean"], expected)

    def test_n1_and_undefined_fill(self):
        with TemporaryDirectory() as tmp:
            config = self.config(tmp, demand=[0, 0, 0], reference_model="naive")
            out = Path(tmp)/"out"
            self.assertEqual(main(["run", str(config), "--out", str(out)]), 0)
            summary = json.loads((out/"summary.json").read_text())
            contrast = summary["scenarios"]["normal"]["models"]["moving_average"]["model_minus_reference"]
            self.assertEqual(contrast["fill_rate"]["n"], 0)
            self.assertIsNone(contrast["fill_rate"]["mean"])
            self.assertEqual(contrast["mae"]["n"], 1)
            for key in ("sample_sd", "standard_error", "ci95_percentile"):
                self.assertIsNone(contrast["mae"][key])

    def test_bootstrap_exact_constant_and_repeatable(self):
        same = paired_statistics([2.0, 2.0, 2.0], seed=3)
        self.assertEqual(same["ci95_percentile"], [2, 2])
        self.assertEqual(same["sample_sd"], 0)
        data = [-20.0, 5.0, 9.0, 22.0]
        self.assertEqual(paired_statistics(data, seed=10), paired_statistics(data, seed=10))

    def test_config_boundaries(self):
        invalid = [{"replications": 2}, {"replications": True},
                   {"replications": 101, "reference_model": "naive"}, {"reference_model": "unknown"},
                   {"days": 120, "demand": [1, 2]}, {"models": ["naive", "naive"]},
                   {"demand": [1, 2], "replications": 2, "reference_model": "naive"},
                   {"days": 30, "shock_start": 20, "shock_end": 10}]
        with TemporaryDirectory() as tmp:
            for opts in invalid:
                with self.subTest(opts=opts), self.assertRaises(ValueError):
                    parse_config(self.config(tmp, **opts))
            self.assertEqual(parse_config(self.config(tmp, demand=[1, 2, 3]))["days"], 3)
            path = Path(tmp)/"dup.json"
            path.write_text('{"seed":2,"seed":3}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                parse_config(path)

    def test_custom_forecaster_contract(self):
        for bad in ([False], [float("inf")], [-1], [], ["2"], [1, 2]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                replay([1, 2], lambda h, l: bad, lead_time=1)
        with self.assertRaises(ValueError):
            replay([1, 2], lambda h, l: [1], lead_time=1, receipt_delays=[1])

    @unittest.skipUnless(importlib.util.find_spec("sklearn"), "scikit-learn optional extra not installed")
    def test_real_sklearn_recursive_forecast_and_prefix_isolation(self):
        model = SklearnRidge(lag=3)
        same = [3, 10, 4, 8, 1, 12, 4, 8, 2, 11, 6, 8]
        a = replay(same + [99], model, lead_time=2)
        b = replay(same + [0], model, lead_time=2)
        self.assertEqual(a[:-1], b[:-1])
        self.assertNotEqual(a[-2].next_forecast, (8.0, 8.0))
        self.assertTrue(all(f >= 0 for row in a for f in row.next_forecast))
