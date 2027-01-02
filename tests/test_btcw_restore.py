"""Dated, issuer-published BTCW activity and AUM. No live network or browser."""
from unittest import TestCase
from unittest.mock import Mock, patch

import pandas as pd

from etf import funds


def workbook(measure="Net Inflows", us_total=5.0, us_btcw=None):
    dates = ["2026-12-31", "2026-12-25"]
    return [
        [f"WisdomTree, Inc.|{measure}|$ in millions"],
        ["Division", None, None, None, None, *dates],
        ["WT-US", None, None, None, None, us_total, None],
        ["Category", "Name", "Ticker", "TER", "Division", *dates],
        ["Crypto", "WisdomTree Bitcoin Fund", "BTCW", .0025, "WT-US", us_btcw, None],
        ["Crypto", "WisdomTree Physical Bitcoin", "BTCW SW", .0025, "WT-Europe", 70., None],
        ["Equity", "Other US fund", "ABC", .012, "WT-US", 5., None],
    ]


def sec(anchors):
    records = [dict(form="10-Q", end=end, val=value) for end, value in anchors]
    return {"cik": "0001850391", "facts": {"us-gaap": {"SharesOutstanding": {"units": {"shares": records}}}}}


class WisdomTreeTests(TestCase):
    def read(self, rows, sheet="Daily", measure="Net Inflows"):
        with patch.object(funds, "get", return_value=Mock(content=b"file")), patch.object(
                funds, "xlsx_rows", return_value=rows):
            return funds._btcw_ir_series("issuer", sheet, measure)

    def test_sparse_flow_zero_requires_dated_us_reconciliation(self):
        flow = self.read(workbook())
        self.assertEqual(flow.to_dict(), {pd.Timestamp("2026-12-31"): 0.})
        self.assertTrue(self.read(workbook(us_total=None)).empty)
        with self.assertWarnsRegex(RuntimeWarning, "failed to reconcile"):
            self.assertTrue(self.read(workbook(us_total=6.)).empty)
        measure = "Assets Under Management"
        self.assertTrue(self.read(workbook(measure), "Daily_EOP", measure).empty)
        self.assertAlmostEqual(self.read(workbook(measure, 90.42630814, 85.42630814),
                                         "Daily_EOP", measure).iloc[0], 85426308.14)

    def test_duplicate_wrong_units_wrong_us_ticker_and_bad_date_header_fail(self):
        duplicate = workbook()
        duplicate.append(duplicate[4])
        duplicate_date = workbook()
        duplicate_date[3][-1] = duplicate_date[1][-1] = "2026-12-31"
        eu = workbook()
        eu[4][4] = "WT-Europe"
        for rows in [duplicate, duplicate_date, eu, workbook("Assets Under Management")]:
            with self.assertRaises(ValueError):
                self.read(rows)

    def disclosures(self, dates, amounts, assets, facts, prior=None):
        dates = pd.to_datetime(dates)
        values = [pd.Series(items, index=dates) for items in (amounts, assets)]
        with patch.object(funds, "_btcw_ir_series", side_effect=values), patch.object(
                funds, "get", return_value=Mock(**{"json.return_value": facts})):
            return funds.btcw_disclosures(prior)

    def test_trade_date_alignment_does_not_double_the_redemption(self):
        data = self.disclosures(["2026-10-01", "2026-10-02"], [-2250000., 0.], [97250000., 96900000.],
                                sec([("2026-09-30", 1945000)]))
        self.assertEqual(data.shares_outstanding.tolist(), [1900000., 1900000.])
        self.assertEqual(data.net_assets.tolist(), [95000000., 96900000.])
        self.assertEqual(data.nav.tolist(), [50., 51.])
        self.assertNotIn("btc_held", data)

    def test_only_prior_trade_day_with_verified_basis_can_anchor_rollover(self):
        prior = pd.DataFrame([dict(fund="BTCW", flow_basis=funds.BTCW_FLOW_BASIS,
                                   date="2026-12-31", shares_outstanding=1645000)])
        args = ["2027-01-04"], [250000.], [82250000.], sec([])
        self.assertEqual(self.disclosures(*args, prior).shares_outstanding.iloc[0], 1650000.)
        for invalid in (prior.assign(flow_basis="provisional"), prior.assign(date="2026-12-30")):
            data = self.disclosures(*args, invalid)
            self.assertTrue(data.nav.isna().all() and data.shares_outstanding.isna().all())
            self.assertEqual(data.flow_usd.iloc[0], 250000.)

    def test_invalid_creation_unit_and_share_anchor_disagreement_do_not_propagate(self):
        args = ["2026-10-01", "2026-10-02"], [-2200000., 0.], [97250000., 96900000.]
        with self.assertWarnsRegex(RuntimeWarning, "incompatible basket"):
            data = self.disclosures(*args, sec([("2026-09-30", 1945000)]))
        self.assertEqual(data.date.tolist(), [pd.Timestamp("2026-10-02")])
        self.assertTrue(data.shares_outstanding.isna().all())
        with self.assertWarnsRegex(RuntimeWarning, "share anchor conflict"), self.assertRaises(ValueError):
            self.disclosures(["2026-12-31"], [0.], [82250000.], sec([("2026-12-31", 1650000)]),
                             pd.DataFrame([dict(fund="BTCW", flow_basis=funds.BTCW_FLOW_BASIS,
                                                date="2026-12-30", shares_outstanding=1645000)]))

    def test_conflicting_filed_counts_leave_shares_missing(self):
        facts = sec([("2026-09-30", 1945000), ("2026-09-30", 1950000)])
        data = self.disclosures(["2026-10-01"], [0.], [97250000.], facts)
        self.assertTrue(data.nav.isna().all() and data.shares_outstanding.isna().all())
        self.assertEqual(data.net_assets.iloc[0], 97250000.)
