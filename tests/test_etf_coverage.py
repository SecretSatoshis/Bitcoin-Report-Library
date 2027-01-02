"""Cross-table regressions for the ETF release and trade-date convention."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd

import etf
from etf import build, funds
from etf.common import is_us_trading_day
from etf.quality import session_totals, verify_series


class TradingDates(TestCase):
    def test_special_closures_and_launch(self):
        self.assertFalse(is_us_trading_day("2025-01-09"))
        self.assertFalse(is_us_trading_day("2026-11-26"))
        self.assertTrue(is_us_trading_day("2026-11-27"))
        days = pd.bdate_range("2026-11-24", "2026-11-30")
        history = pd.DataFrame({"date": days[[0, 2, 4]]})
        calendar = build._calendar(history, pd.DataFrame({"as_of": []}), days[-1])
        self.assertEqual(calendar.tolist(), days[[0, 1, 3, 4]].tolist())
        # On the early close after Thanksgiving, settlement reports the Wednesday trade.
        s = pd.DataFrame({"as_of": ["2026-11-26", "2026-11-27", "2026-11-27"],
                          "fund": ["GBTC", "GBTC", "IBIT"]})
        snaps = build._trade_date_snapshots(s, calendar)
        self.assertEqual(snaps.date.tolist(), [days[1], days[3]])

    def test_settlement_shift_uses_an_expected_session_even_if_history_skips_it(self):
        calendar = pd.bdate_range("2026-12-28", periods=3)
        history = pd.DataFrame({"date": pd.to_datetime(["2026-12-28", "2026-12-30", "2026-12-31"]),
                                "fund": "IBIT", "shares_outstanding": [100., 120., 125.],
                                "reference_price": 100., "nav": 10.})
        snap = pd.DataFrame(columns=["fund", "date", "btc_held"])
        sec = pd.DataFrame(columns=["fund", "trade_date", "reported_btc"])
        rows = build._issuer_fund("IBIT", history, snap, sec, calendar)
        self.assertTrue(pd.isna(rows.shares_outstanding.iloc[0]))
        self.assertEqual(rows.shares_outstanding.iloc[1:].tolist(), [120., 125.])

    def test_missing_tbit_day_and_recovery_do_not_duplicate_the_redemption(self):
        days = pd.bdate_range("2026-12-28", periods=3)
        rows = pd.DataFrame({"date": days, "fund": "ARKB", "btc_held": [10., 10., 8.99],
                             "btc_source": ["issuer history", "carried forward", "issuer history"],
                             "shares_outstanding": [100., np.nan, 90.], "nav": [10., np.nan, 11.],
                             "price_usd": [100., 100., 110.], "flow_btc": [0., 0., -1.01],
                             "flow_usd": [0., 0., -111.1], "other_change_btc": 0.})
        feed = pd.Series([-100., 0.], index=days[1:])
        fixed = build._resolve_flows(rows, feed, True)
        self.assertEqual(fixed.flow_usd.tolist(), [0., -100., 0.])
        self.assertEqual(fixed.flow_source.tolist(), ["estimated", "provisional", "provisional"])
        self.assertEqual(fixed.btc_held.tolist(), [10., 9., 8.99])
        self.assertAlmostEqual(fixed.other_change_btc.iloc[-1], -.01)
        missing = build._resolve_flows(rows, None, True)
        self.assertTrue(missing.flow_usd.iloc[1:].isna().all())
        self.assertEqual(missing.btc_held.iloc[-1], 8.99)

    def test_new_filing_recalibrates_only_modeled_balances(self):
        dates = pd.bdate_range("2024-06-26", periods=5)
        rows = pd.DataFrame({"btc_source": ["rebuilt", "rebuilt", "exact", "rebuilt", "exact"],
                             "btc_held": [100.] * 5, "net_assets_usd": 10000., "flow_usd": 15.}, index=dates)
        reported = pd.Series([103.], index=dates[2:3])
        build._calibrate_rebuilt(rows, reported)
        self.assertEqual(rows.btc_held.iloc[2], 103.)
        self.assertEqual(rows.btc_held.iloc[-1], 100.)
        self.assertEqual(rows.net_assets_usd.iloc[2], 10300.)
        self.assertTrue(rows.flow_usd.eq(15.).all())
        previous = rows.copy()
        build._calibrate_rebuilt(rows, reported)
        pd.testing.assert_frame_equal(previous, rows)

    def test_missing_and_opposite_signs_never_create_zero_cost_lots(self):
        result = build._running_average_cost_basis(
            pd.Series([10., np.nan, 5., -1., 1.]), pd.Series([100., np.nan, -20., -4., 20.]))
        self.assertTrue(result.iloc[1:3].isna().all())
        self.assertAlmostEqual(result.iloc[3], 10.)
        self.assertAlmostEqual(result.iloc[4], 11.)


class CoverageTests(TestCase):
    def setUp(self):
        self.days = pd.bdate_range("2026-04-07", "2026-04-10")
        self.daily = pd.DataFrame([
            {"fund": fund, "date": day, "btc_source": "exact", "flow_source": "shares",
             "btc_held": 100., "flow_btc": 0., "flow_usd": 0., "price_usd": 10.,
             "net_assets_usd": 1000., "other_change_btc": 0.}
            for day in self.days for fund in funds.CURRENT if day != self.days[0] or fund != "MSBT"])
        self.daily["market_share_pct"] = 100 / self.daily.groupby("date").fund.transform("size")

    def test_one_missing_small_fund_is_not_a_flat_day(self):
        broken = self.daily.fund.eq("BTCW") & self.daily.date.eq(self.days[2])
        self.daily.loc[broken, ["flow_usd", "flow_btc"]] = np.nan
        self.daily.loc[broken, "flow_source"] = "unavailable"
        totals = session_totals(self.daily)
        self.assertEqual(totals.expected_funds.tolist(), [11, 12, 12, 12])
        self.assertEqual(totals.flow_funds.tolist(), [11, 12, 11, 12])
        self.assertEqual(totals.flow_status.tolist(), ["complete", "complete", "incomplete", "complete"])
        self.assertEqual(totals.incomplete_sessions.tolist(), [0, 0, 1, 1])
        for key in ("total_flow_usd", "total_flow_btc", "cumulative_flow_usd", "cumulative_flow_btc"):
            self.assertTrue(pd.isna(totals[key].iloc[2]))
            self.assertEqual(totals[key].iloc[3], 0.)

    def test_coverage_and_arithmetic_tampering_are_rejected(self):
        totals = session_totals(self.daily).reset_index()
        totals["flow_weighted_entry_price"] = np.nan
        self.assertEqual(verify_series(self.daily, totals), [])
        for key in ("total_flow_usd", "total_flow_btc", "total_net_assets_usd", "total_btc",
                    "cumulative_flow_usd", "flow_funds", "expected_funds", "flow_weighted_entry_price"):
            invalid = totals.copy()
            invalid.loc[0, key] = 88
            self.assertTrue(verify_series(self.daily, invalid), key)
        self.assertTrue(verify_series(self.daily.iloc[1:], totals))
        self.assertTrue(verify_series(self.daily[self.daily.date != self.days[1]], totals.drop(1)))
        self.assertTrue(verify_series(self.daily, totals.assign(flow_status="estimated")))
        self.assertTrue(verify_series(self.daily.assign(market_share_pct=8.), totals))
        self.assertTrue(verify_series(self.daily.assign(other_change_btc=1.), totals))

    def test_unverified_prior_release_cannot_seed_new_etf_history(self):
        with patch.object(etf, "previous_release_files", side_effect=RuntimeError("hash mismatch")), \
             patch.object(etf, "collect") as collect, self.assertWarns(RuntimeWarning):
            files, health = etf.get_etf_release("2027-01-01")
        collect.assert_not_called()
        self.assertEqual(files, {})
        self.assertEqual(health["status"], "unavailable")

    def test_secondary_values_do_not_count_as_independent_agreement(self):
        from etf.collect import _flow_checks
        self.daily.loc[self.daily.fund == "MSBT", "flow_source"] = "provisional"
        secondary = self.daily[["fund", "date", "flow_usd"]].copy()
        secondary.loc[(secondary.fund == "FBTC") & (secondary.date == self.days[0]), "flow_usd"] = 3e6
        checks = _flow_checks(self.daily, secondary)["funds"]
        self.assertNotIn("MSBT", checks)
        self.assertEqual(checks["FBTC"]["recent_dates_above_tolerance"], ["2026-04-07"])
        self.assertEqual(checks["BTCW"]["comparisons"], 4)
        self.assertEqual(checks["BTCW"]["above_tolerance"], 0)

    def test_quarter_cost_uses_only_covered_funds_and_their_bitcoin(self):
        from etf.quality import _verify_quarters
        rows = pd.DataFrame({
            "fund": ["FBTC", "IBIT", "ALL"], "quarter_end": "2024-03-31", "trade_date": "2024-03-28",
            "cost_usd": [100., np.nan, 100.], "btc": [10., 20., 10.], "fair_value_usd": [130., 200., 130.],
            "unrealized_gain_usd": [30., np.nan, 30.], "cost_per_btc": [10., np.nan, 10.],
            "funds_with_cost": [np.nan, np.nan, 1.]})
        self.assertEqual(_verify_quarters(rows), [])
        rows.loc[2, "btc"] = 30.
        self.assertTrue(_verify_quarters(rows))
        self.assertTrue(_verify_quarters(rows.assign(trade_date="2024-03-29")))
