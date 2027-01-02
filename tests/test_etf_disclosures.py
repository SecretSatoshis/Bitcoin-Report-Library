"""Round-trip issuer disclosures and separate trade dates from settlement dates."""
from unittest import TestCase

import numpy as np
import pandas as pd

from etf import disclosures as d
from etf.funds import BTCW_FLOW_BASIS


class DisclosureTests(TestCase):
    def setUp(self):
        self.days = pd.to_datetime(["2026-11-25", "2026-11-27", "2026-11-30"])
        self.rows = pd.DataFrame(dict(date=self.days, btc_held=100., nav=20., flow_usd=0., flow_btc=0.,
                                      price_usd=20_000., shares_outstanding=100_000., btc_per_share=.001,
                                      net_assets_usd=2_000_000., btc_source="exact", flow_source="shares",
                                      other_change_btc=0.))
        self.empty = pd.DataFrame(columns=["fund", "date", "reported_btc", "trade_date"])
        self.wt = pd.DataFrame([dict(fund="BTCW", date=self.days[1], issuer_net_assets=2_000_000.,
                                    flow_usd=100_000., net_assets=2_100_000., nav=20.,
                                    shares_outstanding=105_000., source="issuer")])

    def test_keep_dates_and_anchors_without_bridging_a_conflicting_revision(self):
        revised = self.wt.assign(shares_outstanding=np.nan, nav=np.nan)
        ledger = d.ledger(self.wt, [revised, self.wt.assign(date="2026-11-26"),
                                   self.wt.assign(date=self.days[-1])], self.days[1])
        self.assertEqual(ledger.shares_outstanding.item(), 105_000)
        self.assertEqual(ledger.date.item(), self.days[1])
        changed = revised.assign(flow_usd=0., net_assets=2_000_000.)
        self.assertTrue(d.ledger(self.wt, [changed], self.days[1]).nav.isna().all())
        for wrong in (self.wt.assign(flow_usd=np.nan), self.wt.assign(nav=1.), self.wt.assign(net_assets=-1)):
            with self.assertRaises(ValueError):
                d.ledger(None, [wrong], self.days[1])

    def test_wisdomtree_separates_reported_dollars_from_estimated_coins(self):
        rows = self.rows.copy()
        rows.loc[1, "btc_source"] = "provisional"
        result = d.apply(rows, "BTCW", self.wt, self.empty, self.empty, None)
        self.assertEqual(result.flow_basis[1], BTCW_FLOW_BASIS)
        self.assertEqual(result.flow_usd[1], 100_000)
        self.assertEqual(result.btc_source[1], d.MODELED)
        self.assertAlmostEqual(result.btc_held[1], 105 * (1 - .0025 / 365) ** 2)
        self.assertAlmostEqual(result.flow_btc[1], 5 * (1 - .0025 / 365) ** 2)
        self.assertEqual(result.flow_source[1], "estimated")
        self.assertEqual(result.net_assets_usd[1], 2_100_000)
        sec = pd.DataFrame([dict(fund="BTCW", trade_date=self.days[1], reported_btc=104.995)])
        result = d.apply(rows, "BTCW", self.wt, self.empty, sec, None)
        self.assertEqual(result.btc_held[1], 104.995)
        self.assertEqual(result.btc_source[1], "exact")

    def test_trade_day_dollars_take_precedence_without_a_share_anchor(self):
        obs = self.wt.assign(nav=np.nan, shares_outstanding=np.nan)
        result = d.apply(self.rows.assign(btc_source="daily flows"), "BTCW", obs, self.empty, self.empty, None)
        self.assertEqual(result.flow_usd[1], 100_000)
        self.assertTrue(pd.isna(result.shares_outstanding[1]))
        self.assertEqual(result.btc_source[1], d.MODELED)

    def test_invesco_uses_next_open_session_and_never_counts_settlement_twice(self):
        snap = self.rows.iloc[:2].assign(fund="BTCO", shares_outstanding=[100_000., 105_000.],
                                         nav=[20., 21.], net_assets=[2_000_000., 2_205_000.],
                                         btc_held=[100., 105.]).drop(columns="net_assets_usd")
        feed = pd.Series([100_000., 0.], index=self.days[:2])
        result = d.apply(self.rows, "BTCO", None, snap, self.empty, feed)
        self.assertEqual(list(result.flow_usd[:2]), [100_000., 0.])
        self.assertEqual(list(result.btc_held[:2]), [105., 105.])
        self.assertEqual(result.btc_per_share[0], .001)
        self.assertEqual(result.flow_basis[0], d.BTCO_BASIS)
        self.assertEqual(result.flow_source[1], "provisional")
        pd.testing.assert_frame_equal(result, d.apply(result, "BTCO", None, snap, self.empty, feed))
        missing = d.apply(self.rows, "BTCO", None, snap.assign(date=self.days[[0, 2]]), self.empty, None)
        self.assertEqual(missing.flow_source[0], "unavailable")
        self.assertTrue(pd.isna(missing.flow_usd[0]))

    def test_invesco_settlement_shares_before_bitcoin_file(self):
        snap = self.rows.iloc[:2].assign(fund="BTCO", shares_outstanding=[100_000., 105_000.],
                                         net_assets=[2_000_000., 2_100_000.],
                                         btc_held=[100., 104.99]).drop(columns="net_assets_usd")
        obs = snap.drop(columns="btc_held")
        result = d.apply(self.rows, "BTCO", obs, snap.iloc[:1], self.empty, None)
        self.assertEqual(result.btc_source[0], d.MODELED)
        self.assertEqual(result.btc_held[0], 105.)
        self.assertEqual(result.flow_btc[0], 5.)
        self.assertEqual(result.flow_usd[0], 100_000.)
        pd.testing.assert_frame_equal(result, d.apply(result, "BTCO", obs, snap.iloc[:1], self.empty, None))
        final = d.apply(result, "BTCO", obs, snap, self.empty, None)
        self.assertEqual(final.btc_source[0], "exact")
        self.assertEqual(final.btc_held[0], 104.99)
        self.assertEqual(final.flow_usd[0], 100_000.)

    def test_direct_share_deltas_require_two_valid_consecutive_files(self):
        snap = self.rows.assign(fund="BRRR", shares_outstanding=[100_000., 105_000., 110_000.],
                                nav=20., net_assets=[2_000_000., 2_100_000., 2_200_000.],
                                btc_held=[100., 105., 110.])
        rows = self.rows.assign(flow_source="provisional")
        result = d.apply(rows, "BRRR", None, snap, self.empty, None)
        self.assertEqual(list(result.flow_usd), [0., 100_000., 100_000.])
        snap.at[1, "net_assets"] = 1.
        result = d.apply(rows, "BRRR", None, snap, self.empty, None)
        self.assertTrue(result.flow_source.eq("provisional").all())
