"""Fixtures for issuer-specific date, precision and SEC disclosure contracts."""
import json
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from etf import funds, sec


def response(payload):
    return Mock(**{"json.return_value": payload})


class IssuerTests(unittest.TestCase):
    def test_bitb_nav_series_is_utc_dated_and_wallets_are_optional(self):
        page = json.dumps({
            "holdings": {"asOfDate": "2026-12-31", "basket": [
                {"name": "BITCOIN", "marketValue": 1612271486.94, "assetInTrust": 32769.7190274,
                 "assetPerShare": 0.0005422756747873573}]},
            "marketPriceSeries": [[1798675200000, 26.69]],
            "navSeries": [[1798588800000, 26.198855], [1798675200000, 26.679546]],
        }, separators=(",", ":"))
        with patch.object(funds, "_bitb_page", return_value=page):
            point, wallets = funds.bitb_current()
            history = funds.bitb_nav_history()
        self.assertEqual(wallets, [])
        self.assertEqual(history.date.tolist(), ["2026-12-30", "2026-12-31"])
        self.assertEqual(point.shares_outstanding, 60_430_000)
        self.assertEqual(point.nav, 26.679546)
        self.assertAlmostEqual(point.net_assets, point.nav * point.shares_outstanding)
        with patch.object(funds, "_bitb_page", return_value=page.replace("2026-12-31", "2026-12-29")):
            older, _ = funds.bitb_current()
            self.assertIsNone(older.nav)
            self.assertIsNone(older.net_assets)

    def test_tbit_uses_valuation_date_and_preserves_the_arkb_series(self):
        row = {"ticker": "TBIT", "currency": {"short_name": "USD"}, "valuation_date": "2026-12-30",
               "total_nav": 1230561423.8, "total_units_outstanding": 76870000, "nav_per_unit": 16.01,
               "constituents": [{"ticker": "BTC", "quantity": 25470.2031}]}
        with patch.object(funds, "get", return_value=response({"data": row})) as read:
            point = funds.arkb_current()
            read.assert_called_once_with(funds.ARKB_DETAILS)
        self.assertEqual((point.fund, point.as_of, point.btc_held), ("ARKB", "2026-12-30", 25470.2031))
        self.assertEqual(point.shares_outstanding, 76_870_000)
        for change in ({"ticker": "OTHER"}, {"total_nav": 1}, {"constituents": row["constituents"] * 2}):
            with patch.object(funds, "get", return_value=response({"data": {**row, **change}})):
                with self.assertRaises(ValueError):
                    funds.arkb_current()

    def test_tbit_stale_nav_requires_benchmark_confirmation(self):
        row = {"total_nav": 4_395_790_254.77, "total_units_outstanding": 140_505_000,
               "index": 94_038.08, "nav_per_share": 31.286}
        days = [{**row, "valuation_date": f"2025-01-{n:02}"} for n in (7, 8, 10)]
        days[1]["nav_per_share"] = 33.983
        with patch.object(funds, "get", return_value=response({"data": days})):
            self.assertAlmostEqual(funds.arkb_history().iloc[1].nav, 31.28565001)
            days[1]["index"] = 60_000
            with self.assertWarnsRegex(RuntimeWarning, "without benchmark confirmation"):
                self.assertNotIn("2025-01-08", funds.arkb_history().date.tolist())

    def test_rounded_nav_does_not_manufacture_creations(self):
        cases = [
            (25_000, 0.000055, 49_775_000, [13.6514, 13.9035], [679495842.10, 692048242.24]),
            (50_000, 0.005, 8_850_000, [27.89, 28.40], [246814769.10, 251347471.57]),
        ]
        for basket, tolerance, shares, nav, assets in cases:
            frame = pd.DataFrame({"nav": nav, "net_assets": assets})
            self.assertNotEqual(*(frame.net_assets / frame.nav))
            self.assertEqual(funds._basket_shares(frame, basket, tolerance).tolist(), [shares, shares])

    def test_inconsistent_or_ambiguous_basket_counts_are_unavailable(self):
        data = pd.DataFrame({"nav": [10., 1.], "net_assets": [750_000, 100_000_000]})
        with self.assertWarnsRegex(RuntimeWarning, "Ambiguous"):
            self.assertTrue(funds._basket_shares(data, 50_000, 0.005).isna().all())

    def test_btco_business_date_and_quantity_required(self):
        details = {"effectiveDate": "2027-01-01", "effectiveBusinessDate": "2026-12-31",
                   "shareclassTotalNetAssets": 1000, "shareclassTotalNetAssetsEffectiveDate": "2026-12-31"}
        prices = {"effectiveDate": "2026-12-31", "sharesOutstanding": 100, "nav": 10}
        with patch.object(funds, "get", return_value=response(details)):
            with self.assertRaisesRegex(ValueError, "no BTC quantity"):
                funds.btco_current()
        with patch.object(funds, "get", side_effect=[response({**details, "units": 1}), response(prices)]):
            self.assertEqual(funds.btco_current().as_of, "2026-12-31")
        with patch.object(funds, "get", side_effect=[response({**details, "units": 1}),
                                                      response({**prices, "effectiveDate": "2026-12-30"})]):
            with self.assertRaisesRegex(ValueError, "dated differently"):
                funds.btco_current()

    def test_btcw_ignores_undated_price_summary(self):
        payload = {"nav": 42, "sharesOutstanding": 500, "holdings": [
            {"securityName": "BITCOIN", "dt": "2026-12-30", "shares": 1}],
            "navHistory": [{"dt": "2026-12-31", "sharesOutstanding": 200, "nav": 50}]}
        with patch.object(funds, "_btcw_page", return_value=payload):
            self.assertIsNone(funds.btcw_current().nav)
            payload["navHistory"].append({"dt": "2026-12-30", "sharesOutstanding": 100, "nav": 49})
            point = funds.btcw_current()
            self.assertEqual((point.nav, point.shares_outstanding, point.net_assets), (49, 100, 4900))

    def test_msbt_different_cutoffs_do_not_create_a_share_count(self):
        holdings = {"effectiveDate": "2026-09-30", "holdings": [{"securityName": "BITCOIN", "quantity": 10436.0}]}
        prices = {"effectiveDate": "2026-09-30", "shareClasses": [{"currencies": [
            {"pricings": {"nav6f": 23.977941}}]}]}
        for dt, shares in (("2026-09-30", 36_420_000), ("2026-09-29", None)):
            values = [holdings, prices, {"asOfDate": dt, "netAsset": {"value2f": 873.28}}]
            with patch.object(funds, "get", side_effect=list(map(response, values))):
                self.assertEqual(funds.msbt_current().shares_outstanding, shares)

    def test_brrr_checks_the_basket_date_across_a_market_holiday(self):
        def section(kind, **fields):
            return {"type": kind, "meta": [{"key": k, "value": v} for k, v in fields.items()]}
        for date, valid in (("2027/01/04", True), ("2027/01/05", False)):
            payload = [{"sections": [
                section("VALKYRIE", securityname="BITCOIN", date=date, shares="5800",
                        sharesoutstanding="20635000", netassets="285885544"),
                section("VALKYRIE_PERFORMANCE_DAILY", RateDate="2026-12-31", NAV="13.85")]}]
            with patch.object(funds, "get", return_value=response(payload)):
                if valid:
                    self.assertEqual(funds.brrr_current().as_of, "2026-12-31")
                else:
                    with self.assertRaisesRegex(ValueError, "same close"):
                        funds.brrr_current()


class SecTests(unittest.TestCase):
    END = "2026-09-30"

    @staticmethod
    def filing(cik=1852317, tag="us-gaap:InvestmentOwnedBalanceShares", unit="xbrli:shares",
               value="183,167", scale=0, asset="Bitcoin"):
        return f"""<html xmlns:x="http://www.xbrl.org/2003/instance" xmlns:ix="http://www.xbrl.org/2013/inlineXBRL">
            <x:context id="now"><x:entity><x:identifier>{cik:010}</x:identifier>
              <x:segment><asset>{asset}</asset></x:segment></x:entity>
              <x:period><x:instant>2026-09-30</x:instant></x:period></x:context>
            <x:context id="prior"><x:entity><x:identifier>{cik:010}</x:identifier></x:entity>
              <x:period><x:instant>2025-12-31</x:instant></x:period></x:context>
            <x:unit id="units"><x:measure>{unit}</x:measure></x:unit>
            <ix:nonFraction name="{tag}" unitRef="units" contextRef="prior">100</ix:nonFraction>
            <ix:nonFraction name="{tag}" unitRef="units" contextRef="now" scale="{scale}">{value}</ix:nonFraction>
            </html>"""

    def test_direct_btc_disclosure_scoped_to_asset_date_cik_and_units(self):
        self.assertEqual(sec._inline_balances(self.filing(), 1852317, self.END), {"btc": 183167})
        for markup in [self.filing(asset="Ether"), self.filing(cik=999), self.filing(unit="iso4217:USD"),
                       self.filing().replace("2026-09-30", "2026-06-30"),
                       self.filing().replace('contextRef="prior"', 'contextRef="now"'),
                       self.filing().replace('scale="0"', 'sign="-"'),
                       "<!DOCTYPE html>" + self.filing()]:
            self.assertEqual(sec._inline_balances(markup, 1852317, self.END), {})

    def test_inline_custom_cost_unit_and_scale(self):
        args = (1850391, "btcw:InvestmentInBitcoinAtCost", "iso4217:USD")
        markup = self.filing(*args, value="141,066.446", scale=3, asset="Bitcoin")
        self.assertEqual(sec._inline_balances(markup, 1850391, self.END), {"cost": 141066446})

    def test_ibit_and_ezbc_earlier_concepts(self):
        for cik, name, unit, count in (
            (1980994, "ibit:BitcoinBalance", "xbrli:pure", 306979),
            (1992870, "ezbc:NumberOfBitcoin", "ezbc:BTC", 5886.9982),
            (1838028, "hodl:QuantityOfBitcoininBitcoin", "hodl:bitcoin", 13716.83),
        ):
            markup = self.filing(cik, name, unit, str(count))
            self.assertEqual(sec._inline_balances(markup, cik, self.END), {"btc": count})

    def test_fidelity_schedule_requires_both_matching_usd_facts(self):
        markup = self.filing(tag="other", unit="iso4217:USD").replace("</html>", """
            <tr><td>Bitcoin</td><td>183,166.98</td><td>$</td>
            <ix:nonFraction name="us-gaap:InvestmentOwnedAtCost"
                unitRef="units" contextRef="now">1000</ix:nonFraction>
            <ix:nonFraction name="us-gaap:InvestmentOwnedAtFairValue"
                unitRef="units" contextRef="now">1500</ix:nonFraction></tr></html>""")
        self.assertEqual(sec._inline_balances(markup, 1852317, self.END), {"schedule_btc": 183166.98})
        mismatch = markup.replace('contextRef="now">1500', 'contextRef="prior">1500')
        self.assertEqual(sec._inline_balances(mismatch, 1852317, self.END), {})

    def test_wisdomtree_reconciles_a_nontrading_quarter_end_to_its_final_session(self):
        markup = self.filing(cik=1850391, tag="other", unit="iso4217:USD").replace(self.END, "2024-06-30")
        markup = markup.replace("</html>", """
            <tr><td>Bitcoin (a)</td><td>1,290</td><td>$</td>
            <ix:nonFraction name="us-gaap:InvestmentsFairValueDisclosure" unitRef="units"
                contextRef="now">81,776,494</ix:nonFraction></tr>
            <p>As of June 28, 2024 (the last business day), the Trust had a net closing balance
            of 1,290.474994 bitcoins</p></html>""")
        self.assertEqual(sec._inline_balances(markup, 1850391, "2024-06-30"), {"schedule_btc": 1290.474994})
        for mismatch in [markup.replace("June 28", "June 27"), markup.replace("1,290.47", "1,292.47")]:
            self.assertEqual(sec._inline_balances(mismatch, 1850391, "2024-06-30"), {"schedule_btc": 1290})

    def test_migrate_once_without_losing_text_fallback(self):
        recent = {"filings": {"recent": {"form": ["10-Q"], "accessionNumber": ["123"],
                                           "primaryDocument": ["fund.htm"], "reportDate": [self.END]}}}
        cache = {"123": [123456]}
        page = self.filing().replace("</html>", "<p>183,166.98 bitcoin</p></html>")
        with patch.object(sec, "get", side_effect=[response(recent), Mock(text=page), response(recent)]) as fetch, \
                patch.object(sec.time, "sleep"):
            a = sec._filing_balances(1852317, cache, {self.END})
            b = sec._filing_balances(1852317, cache, {self.END})
            self.assertEqual(fetch.call_count, 3)
        self.assertEqual(a, b)
        self.assertEqual(a, ({self.END: [183166.98]}, {self.END: {"btc": 183167}}))

    def test_sec_timestamp_fallback_and_amended_usd_units(self):
        def row(value, form="10-Q", filed="2026-10-31"):
            return {"form": form, "filed": filed, "end": self.END, "val": value}
        facts = {"facts": {"us-gaap": {"CryptoAssetFairValue": {"units": {
            "USD": [row(500), row(600, "10-Q/A", "2026-11-01")], "EUR": [row(100000)]}}}}}
        with patch.object(sec, "get", return_value=response(facts)), patch.object(sec.time, "sleep"), \
                patch.object(sec, "_filing_balances", return_value=({}, {})):
            data = sec.quarter_ends({"X": 1}, pd.Series([60.], index=pd.to_datetime([self.END])), {})
        self.assertEqual(data.btc.iloc[0], 10.)
        self.assertEqual(data.coin_source.iloc[0], "fair value / price")
