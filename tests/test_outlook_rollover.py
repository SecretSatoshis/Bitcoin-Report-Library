"""Rollover of annual price targets with uninterrupted market observations."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from agent21_examples import build_agent21_examples
from data_definitions import PRICE_OUTLOOK_CASES, price_outlook_for
from freshness import assert_price_outlook_current
from tests.test_agent21_examples import weekly_candles
from validate_outputs import RowBounds, validate_outputs


class OutlookRolloverTests(unittest.TestCase):
    def validate(self, table, date):
        with tempfile.TemporaryDirectory() as directory:
            table.to_csv(Path(directory) / "price_outlook.csv", index=False)
            return validate_outputs(directory, date, rules={"price_outlook.csv": RowBounds(1, 100)})

    def test_december_and_january_keep_separate_forecasts_and_the_same_technical_dates(self):
        december = price_outlook_for("2026-12-31")
        january = price_outlook_for("2027-01-01")
        for date, table, targets in [
            ("2026-12-31", december, [70000, 120000, 160000]),
            ("2027-01-01", january, [50000, 80000, 120000]),
        ]:
            self.assertEqual(self.validate(table, date), [])
            self.assertEqual(sorted(table.loc[table.type == "case", "price"]), targets)
            self.assertEqual(set(table.outlook_status), {"approved"})
        self.assertEqual(self.validate(december.drop(columns="outlook_status"), "2026-12-31"), [])
        pd.testing.assert_frame_equal(
            december[december.type != "case"].drop(columns="outlook_year"),
            january[january.type != "case"].drop(columns="outlook_year"),
        )
        self.assertEqual(january.start_date.nunique(), 8)

    def test_january_fresh_examples_with_and_without_approved_prices(self):
        date = "2027-01-01"
        dates = pd.date_range("2025-12-31", date)
        data = pd.DataFrame({
            "price_close": 49202.87, "realized_price": 51000,
            "sth_realized_price": 52000, "realizedcap_multiple_3": 153000,
        }, index=dates)
        data.loc[date, "price_close"] = 49500  # synthetic close
        for status in ("pending", "approved"):
            with self.subTest(status=status), patch.dict(PRICE_OUTLOOK_CASES):
                if status == "pending":
                    del PRICE_OUTLOOK_CASES[2027]
                table = price_outlook_for(date)
                self.assertEqual(self.validate(table, date), [])
                examples = build_agent21_examples(data, weekly_candles(dates), table, 2027, date)
                self.assertEqual(examples["cost_basis"]["close"], 49500)
                outlook = examples["outlook"]
                self.assertEqual(outlook["status"], status)
                self.assertEqual(outlook["previous_year_close"], 49202.87)
                self.assertEqual(outlook["days_left_in_year"], 364)
                self.assertEqual(outlook["nearest_support"]["price"], 46228.97)
                self.assertEqual([c["price"] for c in outlook["cases"]],
                                 [] if status == "pending" else [120000, 80000, 50000])
                if status == "pending":
                    self.assertTrue(self.validate(table.drop(columns="outlook_status"), date))

    def test_reject_stale_partial_or_mislabeled_cases(self):
        date = "2027-01-01"
        table = price_outlook_for(date)
        old = price_outlook_for("2026-12-31")
        for bad in [
            old, old.assign(outlook_year=2027), table.iloc[1:], table.assign(outlook_status="pending"),
            table.assign(price=0), table.assign(price=float("inf")), table.assign(label="Bull Case"),
        ]:
            self.assertTrue(self.validate(bad, date))
        with patch.dict(PRICE_OUTLOOK_CASES, {2027: (80000, 50000, 120000)}):
            with self.assertRaises(ValueError):
                price_outlook_for(date)
        with patch.dict(PRICE_OUTLOOK_CASES, clear=True):
            with self.assertRaises(RuntimeError):
                assert_price_outlook_current(date, table.assign(outlook_status="pending"))
