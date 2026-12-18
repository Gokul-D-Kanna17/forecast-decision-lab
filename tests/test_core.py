from pathlib import Path
import tempfile
import unittest

from forecast_decision_lab.benchmark import Outcome, rank_results, summarize
from forecast_decision_lab.cli import main
from forecast_decision_lab.models import SeasonalNaive, naive
from forecast_decision_lab.simulation import replay


class ReplayTests(unittest.TestCase):
    def test_inventory_and_flow_conservation(self):
        days = replay([5, 1, 0, 7, 2, 3], naive, lead_time=2,
                      initial_stock=3, receipt_delays=[1, 0, 0, 2, 0, 0])
        stock, backlog, pipeline = 3, 0, 0
        for day in days:
            self.assertEqual(day.end_stock, stock + day.arrivals - day.backlog_fill - day.immediate_fill)
            self.assertEqual(day.end_backlog, backlog + day.demand - day.backlog_fill - day.immediate_fill)
            self.assertEqual(day.pipeline, pipeline + day.order - day.arrivals)
            self.assertGreaterEqual(min(day.end_stock, day.end_backlog, day.pipeline), 0)
            self.assertEqual(day.end_stock * day.end_backlog, 0)
            stock, backlog, pipeline = day.end_stock, day.end_backlog, day.pipeline

    def test_prefix_independent_of_future(self):
        kwargs = dict(lead_time=2, initial_stock=3)
        a = replay([3, 2, 5, 100], SeasonalNaive(2), **kwargs)
        b = replay([3, 2, 5, 0], SeasonalNaive(2), **kwargs)
        self.assertEqual(a[:3], b[:3])

    def test_backlog_first(self):
        days = replay([2, 2, 0], naive, lead_time=1)
        self.assertEqual((days[0].order, days[1].arrivals, days[1].backlog_fill,
                          days[1].immediate_fill), (4, 4, 2, 2))

    def test_zero_demand(self):
        days = replay([0, 0, 0], naive, lead_time=1)
        result = summarize(days)
        self.assertIsNone(result.fill_rate)
        self.assertEqual((result.mae, result.mean_cost), (0, 0))

    def test_lead_window_uses_only_complete_evaluation_windows(self):
        days = replay([1, 2, 4, 8], naive, lead_time=2)
        result = summarize(days, burn_in=2)
        self.assertEqual((result.mae, result.forecast_pairs), (3, 2))
        self.assertEqual((result.lead_window_mae, result.lead_window_pairs), (8, 1))
        result = summarize(days, burn_in=3)
        self.assertIsNone(result.lead_window_mae)
        self.assertEqual(result.lead_window_pairs, 0)

    def test_invalid_forecast_and_lead(self):
        with self.assertRaises(ValueError):
            replay([0], naive, lead_time=0)
        with self.assertRaises(ValueError):
            replay([0], lambda h, l: [float("nan")], lead_time=1)

    def test_ranking_ties_and_disagreement(self):
        x = rank_results({"a": Outcome(1, .9, 0, 1, 5, 4),
                          "b": Outcome(2, 1, 2, 0, 2, 4),
                          "c": Outcome(1, 1, 3, 0, 3, 4)})
        self.assertEqual([x[n]["mae_rank"] for n in "abc"], [1, 3, 1])
        self.assertEqual(x["a"]["cost_regret_per_day"], 3)
        self.assertEqual(x["b"]["rank_gap"], -2)

    def test_cli_files_reproducible(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = [Path(tmp)/name for name in ("a", "b")]
            config = Path(__file__).resolve().parents[1] / "examples" / "demo.json"
            for d in (a, b):
                self.assertEqual(main(["run", str(config), "--out", str(d)]), 0)
            for name in ("daily.csv", "summary.json", "manifest.json"):
                self.assertEqual((a/name).read_bytes(), (b/name).read_bytes())
