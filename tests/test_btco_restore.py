"""A published share count can be usable when Invesco omits bitcoin units."""

import unittest
from unittest.mock import Mock, patch

from etf import funds


def response(payload):
    return Mock(**{"json.return_value": payload})


class InvescoTests(unittest.TestCase):
    def setUp(self):
        funds.clear_caches()
        self.addCleanup(funds.clear_caches)
        self.details = {"cusip": "46091J101", "currencyCode": "USD", "effectiveDate": "2027-01-01",
                        "effectiveBusinessDate": "2026-12-31", "shareclassTotalNetAssets": 238634345.67,
                        "shareclassTotalNetAssetsEffectiveDate": "2026-12-31"}
        self.prices = {"effectiveDate": "2026-12-31", "currency": "USD", "cusip": "46091J101",
                       "sharesOutstanding": 4880000, "nav": 48.900481}
        self.bitcoin = {"cusip": "IVZBTCUSD", "issuerName": "PHYSICAL BITCOIN", "units": 4850.5124,
                        "currency": "USD", "securityTypeCode": "CDTY", "marketValueBase": 238685132.48}
        self.portfolio = {"cusip": "46091J101", "effectiveDate": "2027-01-01",
                          "effectiveBusinessDate": "2026-12-31",
                          "holdings": [{"issuerName": "USD Pending Dividends", "units": 0}, self.bitcoin]}

    def test_dated_physical_holding_is_independent_of_cash_market_value_and_net_assets(self):
        replies = [response(self.details), response(self.portfolio), response(self.prices)]
        with patch.object(funds, "get", side_effect=replies) as get:
            snap = funds.btco_current()
            self.assertEqual(snap.btc_held, 4850.5124)
            self.assertEqual(snap.source, funds.BTCO_HOLDINGS)
            self.assertEqual(snap.as_of, "2026-12-31")
            self.assertEqual(snap.net_assets, 238634345.67)
            self.assertEqual(snap.btc_per_share, 4850.5124 / 4880000)
            self.assertEqual(funds.btco_share_observation()["nav"], snap.nav)
            self.assertEqual(get.call_count, 3)

    def test_rejects_unrelated_wrong_day_duplicate_or_bad_portfolio(self):
        for change in [{"cusip": "46091J102"}, {"effectiveBusinessDate": "2026-12-30"},
                       {"holdings": [self.bitcoin, self.bitcoin]}] + [
            {"holdings": [{**self.bitcoin, key: val}]} for key, val in
            [("cusip", None), ("issuerName", "PHYSICAL GOLD"), ("currency", "CAD"),
             ("securityTypeCode", "CURR"), ("units", 0), ("units", "nan")]]:
            replies = [response(self.details), response({**self.portfolio, **change}), response(self.prices)]
            with self.subTest(change=change), patch.object(funds, "get", side_effect=replies), self.assertRaises(ValueError):
                funds.btco_current()

    def test_dated_shares_survive_missing_quantity_without_inventing_a_position(self):
        replies = [response(self.details), response({"holdings": []}), response(self.prices)]
        with patch.object(funds, "get", side_effect=replies) as get:
            with self.assertRaisesRegex(ValueError, "no BTC quantity"):
                funds.btco_current()
            obs = funds.btco_share_observation()
            self.assertEqual(obs, {"fund": "BTCO", "date": "2026-12-31", "shares_outstanding": 4880000,
                                   "nav": 48.900481, "net_assets": 238634345.67, "source": funds.BTCO_PRICES})
            self.assertEqual(get.call_count, 3)

    def test_restored_units_are_independent_of_share_observation(self):
        populated = {**self.details, "units": 4850.1234}
        with patch.object(funds, "get", side_effect=[response(populated), response(self.prices)]) as get:
            shares = funds.btco_share_observation()
            snap = funds.btco_current()
            self.assertEqual(snap.btc_held, 4850.1234)
            self.assertEqual(snap.as_of, shares["date"])
            self.assertEqual(snap.nav, shares["nav"])
            self.assertEqual(get.call_count, 2)

    def test_rejects_mixed_dates_or_untrusted_values(self):
        for details, prices in [
            ({"cusip": None}, {}), ({"currencyCode": "EUR"}, {}),
            ({}, {"cusip": "46091J102"}), ({}, {"currency": None}),
            ({"shareclassTotalNetAssetsEffectiveDate": "2026-12-30"}, {}),
            ({}, {"effectiveDate": "2026-12-30"}),
            ({"effectiveBusinessDate": "2027-01-01", "shareclassTotalNetAssetsEffectiveDate": "2027-01-01"},
             {"effectiveDate": "2027-01-01"}),
            ({"shareclassTotalNetAssets": 238634349.90}, {}),
            ({}, {"sharesOutstanding": 4880000.01}), ({}, {"sharesOutstanding": 0}),
            ({}, {"nav": float("inf")}), ({}, {"nav": -1}),
            ({"shareclassTotalNetAssets": "nan"}, {}),
        ]:
            with self.subTest(details=details, prices=prices):
                replies = [response({**self.details, **details}), response({**self.prices, **prices})]
                with patch.object(funds, "get", side_effect=replies), self.assertRaises(ValueError):
                    funds.btco_share_observation()

    def test_invalid_quantity_is_never_a_position(self):
        for units in [0, "nan", float("inf"), -1, True]:
            replies = [response({**self.details, "units": units}), response(self.prices)]
            with self.subTest(units=units), patch.object(funds, "get", side_effect=replies), self.assertRaises(ValueError):
                funds.btco_current()

    def test_historical_series_selects_nav_only_and_rejects_conflicts(self):
        point = {"date": "12/31/2026", "value": 48.900481}
        nav = {"type": "NAV", "data": [point, point]}
        payload = {"cusip": "46091J101", "currency": "USD",
                   "lineChartData": [{"type": "Closing Price", "data": []}, nav]}
        with patch.object(funds, "get", return_value=response(payload)):
            self.assertEqual(funds.btco_nav_history().nav.tolist(), [48.900481])
            nav["data"].append({**point, "value": 48.89})
            with self.assertRaisesRegex(ValueError, "conflicting"):
                funds.btco_nav_history()
            nav["data"] = [{**point, "value": float("nan")}]
            with self.assertRaisesRegex(ValueError, "historical NAV"):
                funds.btco_nav_history()
            nav["data"] = []
            with self.assertRaisesRegex(ValueError, "nonempty"):
                funds.btco_nav_history()
            payload["currency"] = "EUR"
            with self.assertRaisesRegex(ValueError, "currency"):
                funds.btco_nav_history()
