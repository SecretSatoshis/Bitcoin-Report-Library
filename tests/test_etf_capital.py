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
