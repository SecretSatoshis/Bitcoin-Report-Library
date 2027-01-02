"""Offline regressions for the release and its downstream receipts."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import requests
from etf import common

import annual_data
import build_release_page
import cycles
import freshness
import metrics
import release_manifest
import release_receipt
import report_tables
import validate_outputs


class ReleaseHardeningTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_release_identity_covers_same_day_changes(self):
        target = self.root / "etf_totals_daily.csv"
        target.write_text("value\n1\n")
        old = release_manifest.write_release_manifest(self.root, "2027-01-01")
        self.assertEqual(old["etf_sessions"][-1], "2026-12-31")
        self.assertEqual(old["revision"], release_manifest.release_revision(dict(old, generated_at="later")))
        target.write_text("value\n2\n")
        new = release_manifest.write_release_manifest(self.root, "2027-01-01")
        self.assertEqual(old["release_id"], new["release_id"])
        self.assertNotEqual(old["revision"], new["revision"])

    def test_receipt_needs_matching_generation_revision_and_served_bytes(self):
        contents = b"<html>ETF</html>"
        sample = {"html_sha256": hashlib.sha256(contents).hexdigest()}
        build = {"source_revision": "new", "source_generated_at": "today",
                 "charts": {release_receipt.SAMPLE: sample}}
        def check(revision, date, html):
            return release_receipt.ready("charts", revision, date, Mock(side_effect=[json.dumps(build), html]))
        self.assertTrue(check("new", "today", contents))
        self.assertFalse(check("old", "today", contents))
        self.assertFalse(check("new", "earlier", contents))
        self.assertFalse(check("new", "today", b"stale"))
        pages = Mock(return_value=json.dumps({"revision": "new", "generated_at": "today"}))
        self.assertFalse(release_receipt.ready("pages", "old", "today", pages))
        self.assertTrue(release_receipt.ready("pages", "new", "today", pages))

    def test_candidate_failure_restores_prior_and_retry_replaces_the_generation(self):
        old, new = self.root / "old", self.root / "new"
        for folder in old, new:
            folder.mkdir()
            (folder / "value").write_text(folder.name)
        rename = os.replace
        def interrupted(source, destination):
            if source == new.resolve():
                raise OSError("disk full")
            rename(source, destination)
        with patch("release_manifest.os.replace", side_effect=interrupted), self.assertRaises(OSError):
            release_manifest.install_release(new, old)
        self.assertEqual((old / "value").read_text(), "old")
        self.assertEqual((new / "value").read_text(), "new")
        release_manifest.install_release(new, old)
        self.assertEqual((old / "value").read_text(), "new")
        self.assertEqual(list(self.root.iterdir()), [old])

    def test_full_publish_gate_rejects_an_absent_etf_and_candle_bundle(self):
        errors = validate_outputs.validate_outputs(self.root, "2027-01-01", require_release_manifest=True)
        self.assertIn("etf_snapshots.csv", errors[0])
        self.assertIn("bitcoin_candles.csv.gz", errors[0])

    def test_unavailable_stock_is_explicit_and_must_be_blank(self):
        day = pd.Timestamp("2027-01-01")
        frame = pd.DataFrame({"price_close": [100.], "market_cap": [500.]}, index=[day])
        rows = report_tables.create_asset_valuation_table(
            frame, day, observation_dates={"2222.SR_market_cap": "2026-10-30"})
        stock = rows[rows.Asset == "Saudi Aramco"].copy()
        self.assertEqual(stock.Coverage.iloc[0], "unavailable")
        self.assertEqual(stock["Stock Close Date"].iloc[0], "2026-10-30")
        errors = []
        validate_outputs._validate_relative_value_comparison({"relative_value_comparison.csv": stock}, errors)
        self.assertEqual(errors, [])
        stock["Market Cap (USD)"] = 200
        validate_outputs._validate_relative_value_comparison({"relative_value_comparison.csv": stock}, errors)
        self.assertTrue(errors)

    def test_resolved_lows_partition_both_early_and_late_boundaries(self):
        dates = pd.date_range("2026-01-01", periods=16)
        prices = pd.DataFrame({"price_close": [8.] * len(dates)}, index=dates)
        prices.iloc[[0, 5, 13], 0] = [1., 2., 3.]
        with (patch.object(cycles, "BITCOIN_CYCLE_LOW_DATES", dates[[0, 6, 12]]),
              patch.object(cycles, "PEAK_SEARCH_DAYS", 2)):
            result = cycles.compute_cycle_lows(prices)
        self.assertEqual(result.observation_date.tolist(), dates.tolist())
        self.assertEqual(result.groupby("Cycle").size().tolist(), [5, 8, 3])
        errors = []
        validate_outputs._validate_cycle_contracts({"cycle_low_data.csv": result}, errors)
        self.assertEqual(errors, [])
        result.loc[1, "days_since_cycle_low"] = 2
        validate_outputs._validate_cycle_contracts({"cycle_low_data.csv": result}, errors)
        self.assertTrue(any("consecutive" in error for error in errors))

    def test_sparse_correlation_rejected_weekend_returns_counted(self):
        data = pd.DataFrame({"a": [1., 4., 3., 5.], "b": [3., 5., 1., 4.]},
                            index=pd.to_datetime(["2026-01-01", "2026-12-28", "2026-12-29", "2026-12-30"]))
        sparse = metrics.create_correlation_matrix_data(data.index[-1], list(data), data, period=30)
        self.assertTrue(pd.isna(sparse.at["a", "b"]))
        data.index = pd.to_datetime(["2026-12-18", "2026-12-21", "2026-12-22", "2026-12-23"])
        dense = metrics.create_correlation_matrix_data(data.index[-1], list(data), data, period=5)
        self.assertTrue(np.isfinite(dense.at["a", "b"]))
        self.assertEqual(dense.attrs["paired_returns"]["a"]["b"], 3)

    def test_coverage_uses_the_domain_field(self):
        for name, csv, first, last in [
            ("annual_reference_data.csv", "year,retrieved_date\n1960,2026-10-01\n2025,2026-10-01", "1960", "2025"),
            ("price_outlook.csv", "outlook_year,level_date\n2027,2026-10-01", "2027", "2027"),
            ("candles.csv", "observation_date,period_end\n2027-01-01,2027-01-31", "2027-01-01", "2027-01-01"),
        ]:
            path = self.root / name
            path.write_text(csv)
            info = build_release_page.describe(path)
            self.assertEqual((info["first"], info["last"]), (first, last))

    def test_malformed_observations_fail_and_provider_null_markers_are_excluded(self):
        for year, value in [(2025.5, 1), (2025, "???"), (2025, float("inf")), (2025, np.nan)]:
            with self.subTest(year=year, value=value), self.assertRaises(annual_data.SourceFormatError):
                annual_data._checked(pd.DataFrame({"year": [2024, year], "value": [100, value]}), "test")
        fred = Mock(text="observation_date,MEHOINUSA646N\n2023-01-01,.\n2024-01-01,5\n")
        bank = Mock()
        bank.json.return_value = [{}, [{"date": "2023", "value": None}, {"date": "2024", "value": 5}]]
        with patch("annual_data._get_with_retries", side_effect=[fred, bank]):
            for frame in (annual_data._fred_median_income(), annual_data._world_bank("test")):
                self.assertEqual(annual_data._checked(frame, "test").year.tolist(), [2024])
        with (patch.dict(annual_data.FETCHED_SERIES, {"world_population": lambda: pd.DataFrame(
                {"year": [2028], "value": [100]})}, clear=True), self.assertRaises(annual_data.SourceFormatError)):
            annual_data.get_annual_reference_data("2027-01-01")

    def test_zero_days_never_carries_an_observation(self):
        data = pd.DataFrame({"AAPL_close": [1., None, None], "cm_efficiency_j_gh": [2., None, None],
                             "cm_efficiency_source_date": ["2027-01-01", None, None]},
                            index=pd.date_range("2027-01-01", periods=3))
        for age in (0, 1, 2):
            filled = freshness.forward_fill_market_data(data, age, age)
            self.assertEqual(filled.AAPL_close.count(), age + 1)
            self.assertEqual(filled.cm_efficiency_j_gh.count(), age + 1)

    def test_etf_headers_and_transient_status_budget_are_preserved(self):
        unavailable, success = requests.Response(), requests.Response()
        unavailable.status_code, success.status_code = 425, 200
        with (patch("http_policy.requests.get", side_effect=[unavailable, success]) as request,
              patch("http_policy.time.sleep") as sleep):
            self.assertIs(common.get("https://example.invalid/", headers={"User-Agent": "test"}), success)
            sleep.assert_called_once_with(2)
            self.assertEqual(request.call_args.kwargs["headers"]["User-Agent"], "test")
            self.assertEqual(request.call_count, 2)
