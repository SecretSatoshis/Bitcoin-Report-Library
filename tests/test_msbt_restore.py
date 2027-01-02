"""Morgan Stanley's published MSBT holdings and pricing contracts."""
from unittest import TestCase
from unittest.mock import Mock, patch

from requests import HTTPError

from etf import funds


def response(doc):
    return Mock(**{"json.return_value": {"en": doc}})


class MsbtRestoreTests(TestCase):
    def setUp(self):
        self.row = {"effective_date": "12/31/2026", "securityDescription": "BITCOIN",
                    "positionSize": "11,910", "quantity": "11909.92104685"}
        self.holdings = {"fundTicker": "MSBT", "effectiveDate": "12/31/2026", "holdings": [self.row]}
        self.prices = {"navAsOfDate": "12/31/2026", "nav6f": " 14.091511 ", "nav": " 14.09 ",
                       "outstandingShares": " 41,580,000 "}
        self.pricing = {"id": "100761", "dateControl": {"navCurrentDate": "12-31-2026"},
                        "shareClasses": [{"ccy": "USD", "currencies": [{"id": "USD", "pricings": self.prices}]}]}
        self.asset = {"id": "100761", "netAsset": {"value2f": " 585.92 ", "asofDate": "12-31-2026",
                                                    "ccy": "USD", "denominator": "million"}}

    def read(self):
        with patch.object(funds, "get", side_effect=[response(x) for x in (
                self.holdings, self.pricing, self.asset)]):
            return funds.msbt_current()

    def test_direct_shares_and_six_place_nav_outweigh_rounded_assets(self):
        point = self.read()
        self.assertEqual(point.source, funds.MSBT_EATON_VANCE + "chart/etfTradeDateHoldingsCurrent.json")
        self.assertEqual(point.as_of, "2026-12-31")
        self.assertEqual(point.btc_held, 11909.92104685)
        self.assertEqual(point.shares_outstanding, 41580000)
        self.assertEqual(point.nav, 14.091511)
        self.assertAlmostEqual(point.net_assets, 585925027.38)
        self.assertNotIn("inferred", point.note)

    def test_original_issuer_feed_if_eaton_vance_unavailable(self):
        with patch.object(funds, "get", side_effect=[HTTPError("unavailable"), response(self.holdings),
                                                    response(self.pricing), response(self.asset)]):
            point = funds.msbt_current()
        self.assertEqual(point.source, funds.MSBT_DATA + "chart/etfTradeDateHoldingsCurrent.json")

    def test_optional_outage_keeps_independently_observed_position(self):
        with patch.object(funds, "get", side_effect=[response(self.holdings)] + [HTTPError("offline")] * 4):
            with self.assertWarnsRegex(RuntimeWarning, "MSBT"):
                point = funds.msbt_current()
        self.assertEqual(point.btc_held, 11909.92104685)
        self.assertIsNone(point.nav)
        self.assertIsNone(point.shares_outstanding)
        self.assertIsNone(point.net_assets)

    def test_cutoff_mismatch_cannot_supply_nav_shares_or_assets(self):
        self.prices["navAsOfDate"] = "12/30/2026"
        self.asset["netAsset"]["asofDate"] = "12-30-2026"
        point = self.read()
        self.assertIsNone(point.shares_outstanding)
        self.assertIsNone(point.nav)
        self.assertIsNone(point.net_assets)

    def test_wrong_fund_stale_rows_duplicate_coins_and_wrong_shares(self):
        with patch.object(funds, "get", return_value=response(dict(self.holdings, fundTicker="OTHER"))):
            with self.assertRaisesRegex(ValueError, "identity"):
                funds.msbt_current()
        self.holdings["holdings"] = [self.row, self.row]
        with self.assertRaisesRegex(ValueError, "exactly one"):
            self.read()
        self.holdings["holdings"] = [dict(self.row, effective_date="12/30/2026")]
        with self.assertRaisesRegex(ValueError, "dates"):
            self.read()
        self.holdings["holdings"] = [self.row]
        self.prices["outstandingShares"] = "41,000,000"
        with self.assertRaisesRegex(ValueError, "disagree"):
            self.read()

    def test_historical_nav_drops_zero_markers_without_moving_dates(self):
        series = {"category": ["05/08/2026", "05/11/2026", "05/12/2026"], "data": ["21.0", "0", "21.4"]}
        history = {"dateControl": {"navCurrentDate": "05-12-2026"},
                   "shareClasses": [{"ccy": "USD", "currencies": [{"id": "USD", "series": series}]}]}
        with patch.object(funds, "get", return_value=response(history)):
            frame = funds.msbt_nav_history()
            self.assertEqual(frame.date.tolist(), ["2026-05-08", "2026-05-12"])
            self.assertEqual(frame.nav.tolist(), [21., 21.4])
            series["category"][-1] = "05/08/2026"
            with self.assertRaisesRegex(ValueError, "duplicate"):
                funds.msbt_nav_history()
            series["data"].pop()
            with self.assertRaisesRegex(ValueError, "mismatched"):
                funds.msbt_nav_history()
