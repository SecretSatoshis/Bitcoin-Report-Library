"""Quarterly controls constrain the daily reconstruction without inventing dated flows."""
from unittest import TestCase

import numpy as np
import pandas as pd

from etf.capital import brrr_capital, capital_checks, repair_rebuilt_flows
from etf.common import is_us_trading_day


class CapitalTests(TestCase):
    def test_durations_not_instants_and_full_year_less_nine_months(self):
        def observations(total, nine, quarter):
            def row(end, value, accession, start="2024-01-01"):
                return dict(form="10-K" if end.endswith("12-31") else "10-Q",
                            start=start, end=end, val=value, accn=accession)
            return {"units": {"USD": [row("2024-12-31", total, "year"), row("2024-09-30", nine, "nine"),
                                      row("2024-09-30", quarter, "nine", "2024-07-01")]}}
        issued = observations(632095951, 590573402, 47489332)
        redeemed = observations(112939140, 54482331, 8779824)
        facts = {"StockIssuedDuringPeriodValueNewIssues": issued, "StockRepurchasedDuringPeriodValue": redeemed}
        self.assertEqual(brrr_capital(facts), {"2024-12-31": (41522549, 58456809), "2024-09-30": (47489332, 8779824)})
        issued["units"]["USD"][1]["accn"] = "unrelated"
        self.assertNotIn("2024-12-31", brrr_capital(facts))
        issued["units"]["USD"].append(dict(issued["units"]["USD"][2], val=1))
        self.assertEqual(brrr_capital(facts), {})

    def setUp(self):
        index = pd.date_range("2024-12-31", "2025-03-31", freq="B")
        index = index[index.map(is_us_trading_day)]
        self.rows = pd.DataFrame({"date": index, "fund": "BRRR", "btc_source": "rebuilt",
                                  "btc_held": np.linspace(1000., 900., len(index)),
                                  "net_assets_usd": 100000000., "flow_btc": 0., "flow_usd": 0.,
                                  "flow_source": "estimated", "shares_outstanding": np.nan,
                                  "price_usd": 100000., "other_change_btc": 0.})
        self.sec = pd.DataFrame({"fund": "BRRR", "quarter_end": index[[0, -1]], "trade_date": index[[0, -1]],
                                 "reported_btc": [1000., 900.], "issued_usd": [np.nan, 0.],
                                 "redeemed_usd": [np.nan, 10000000.]})
        self.feed = pd.Series(0., index=index[1:])
        self.feed.loc["2025-03-05"] = -9500000.

    def test_dates_and_endpoints_survive_and_residual_is_outside_flows(self):
        self.rows.loc[len(self.rows) - 1, ["btc_source", "flow_source"]] = ["exact", "holdings"]
        result = repair_rebuilt_flows(self.rows, self.sec, self.feed)
        self.assertEqual(result.flow_usd.ne(0).sum(), 1)
        self.assertEqual(result.loc[result.date.eq("2025-03-05"), "flow_usd"].item(), -9500000.)
        self.assertAlmostEqual(result.other_change_btc.sum(), -5.)
        self.assertEqual(result.btc_held.iloc[-1], 900.)
        self.assertTrue(result.flow_source.iloc[1:-1].eq("provisional").all())
        self.assertEqual(result.flow_source.iloc[-1], "holdings")
        pd.testing.assert_frame_equal(repair_rebuilt_flows(result, self.sec, self.feed * 1.01), result)
        self.assertEqual(capital_checks(result, self.sec)["BRRR"]["2025-03-31"]["difference_usd"], 500000.)

    def test_incomplete_or_worse_series_and_observed_shares_are_never_overwritten(self):
        for feed in (self.feed.iloc[1:], self.feed * -1, self.feed * .1, None):
            pd.testing.assert_frame_equal(repair_rebuilt_flows(self.rows, self.sec, feed), self.rows)
        self.rows.loc[1, "price_usd"] = np.nan
        pd.testing.assert_frame_equal(repair_rebuilt_flows(self.rows, self.sec, self.feed), self.rows)
        self.rows["price_usd"] = 1000000.
        pd.testing.assert_frame_equal(repair_rebuilt_flows(self.rows, self.sec, self.feed), self.rows)
        self.rows["price_usd"] = 100000.
        self.rows.loc[1, "shares_outstanding"] = 1000.
        pd.testing.assert_frame_equal(repair_rebuilt_flows(self.rows, self.sec, self.feed), self.rows)

    def test_fidelity_conflict_requires_same_accession_independent_corroboration(self):
        from etf.capital import fbtc_capital

        def tag(q1, bad, q2):
            def record(amount, ref, start="01-01", end="03-31"):
                return dict(form="10-Q", start="2025-" + start, end="2025-" + end, accn=ref, val=amount)
            return {"units": {"USD": [record(q1, "original"), record(bad, "comparison"),
                                      record(q2, "June", "04-01", "06-30"),
                                      record(q1 + q2, "June", end="06-30")]}}
        issued, redeemed = tag(15, 30, 10), tag(-12, 9, -5)
        facts = {"StockIssuedDuringPeriodValueNewIssues": issued,
                 "StockRedeemedOrCalledDuringPeriodValue": redeemed}
        self.assertEqual(fbtc_capital(facts), {"2025-03-31": (15, 12), "2025-06-30": (10, 5)})
        issued["units"]["USD"][-1]["val"] = 27
        self.assertNotIn("2025-03-31", fbtc_capital(facts))
        issued["units"]["USD"][-1].update(val=25, accn="other")
        self.assertNotIn("2025-03-31", fbtc_capital(facts))

    def test_fidelity_fitted_rows_require_both_btc_and_dollar_checks(self):
        from etf.capital import CROSS_CHECKED
        before, sec = self.rows.assign(fund="FBTC"), self.sec.assign(fund="FBTC")
        revised = repair_rebuilt_flows(before, sec, self.feed)
        self.assertTrue(revised.flow_basis.iloc[1:].eq(CROSS_CHECKED).all())
        self.assertEqual(revised.flow_usd.sum(), -9_500_000)
        pd.testing.assert_frame_equal(repair_rebuilt_flows(before, sec, self.feed.drop(self.feed.index[0])), before)
        pd.testing.assert_frame_equal(repair_rebuilt_flows(before, sec, -self.feed), before)

    def test_private_contribution_survives_outside_daily_comparison(self):
        from etf.capital import with_capital
        from etf.quality import _verify_capital
        days = pd.date_range("2024-10-01", "2024-12-31", freq="B")
        days = days[days.map(is_us_trading_day)]
        daily = pd.DataFrame(dict(fund="FBTC", date=days, flow_usd=0., flow_btc=0., flow_source="estimated"))
        q = pd.DataFrame([dict(fund="FBTC", quarter_end=days[-1],
                               issued_usd=4_117_668_000., redeemed_usd=2_259_876_000.)])
        rows = with_capital(q, daily)
        self.assertEqual(rows.filed_net_usd.item(), 1_857_792_000.)
        self.assertEqual(rows.comparable_net_usd.item(), 1_728_414_338.)
        self.assertEqual(rows.daily_net_usd.item(), 0.)
        self.assertEqual(_verify_capital(rows, daily), [])
        self.assertTrue(_verify_capital(rows.assign(exempt_net_usd=0), daily))
        self.assertTrue(_verify_capital(rows, daily.iloc[1:]))
        self.assertTrue(with_capital(q, daily.iloc[1:]).daily_net_usd.isna().all())
