"""Settlement timing, dated fallback observations and recovery from partial releases."""
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from etf import build, disclosures, funds, supplement


class DatedFlowTests(TestCase):
    def setUp(self):
        self.days = pd.to_datetime(["2026-12-28", "2026-12-29", "2026-12-30", "2026-12-31"])
        self.history = pd.DataFrame(dict(
            fund="MSBT", date=self.days, btc_source=["exact", "daily flows", "daily flows", build.RECONCILED],
            btc_held=[10., 11., 12., 15.], flow_usd=[0., 100., 100., 100.], flow_btc=[0., 1., 1., 1.],
            flow_source=["holdings", "provisional", "provisional", "provisional"],
            price_usd=100., price_basis="test", nav=np.nan, shares_outstanding=np.nan, btc_per_share=np.nan,
            net_assets_usd=[1000., 1100., 1200., 1500.], other_change_btc=[0., 0., 0., 2.]))

    def test_revised_flows_roll_to_next_known_position_without_moving_it(self):
        fresh = pd.Series([250., 100., 0.], index=self.days[1:])
        result = build._resolve_flows(self.history, fresh, False)
        self.assertEqual(result.flow_usd.tolist(), [0., 250., 100., 0.])
        self.assertEqual(result.btc_held.tolist(), [10., 12.5, 13.5, 15.])
        self.assertEqual(result.net_assets_usd.tolist(), [1000., 1250., 1350., 1500.])
        self.assertEqual(result.other_change_btc.iloc[-1], 1.5)
        self.assertEqual(result.flow_source.iloc[-1], "provisional")
        pd.testing.assert_frame_equal(result, build._resolve_flows(result, fresh, False))

    def test_unknown_flow_can_become_reported_zero_and_then_be_revised(self):
        self.history.loc[3, ["flow_usd", "flow_btc"]] = np.nan
        self.history.loc[3, ["btc_source", "flow_source"]] = [build.UNKNOWN_FLOW, "unavailable"]
        result = build._resolve_flows(self.history, None, False)
        self.assertTrue(pd.isna(result.flow_usd.iloc[-1]))
        for amount in [0., -50.]:
            result = build._resolve_flows(result, pd.Series({self.days[-1]: amount}), False)
            self.assertEqual(result.btc_source.iloc[-1], build.RECONCILED)
            self.assertEqual(result.btc_held.iloc[-1], 15.)
            self.assertEqual(result.flow_source.iloc[-1], "provisional")
            self.assertEqual(result.flow_usd.iloc[-1], amount)

    def test_outage_uses_only_same_fund_date_previously_provisional(self):
        prior = self.history
        through = self.days[-2]
        cache = supplement.observations(None, prior, through)
        self.assertEqual(list(cache.index), [("MSBT", day) for day in self.days[1:3]])
        fresh = pd.DataFrame(dict(fund=["MSBT", "IBIT"], date=self.days[1], flow_usd=[0., 123.]))
        merged = supplement.observations(fresh, prior, through)
        self.assertEqual(merged["MSBT", self.days[1]], 0.)
        self.assertEqual(merged["MSBT", self.days[2]], 100.)
        self.assertNotIn(("IBIT", self.days[2]), merged.index)
        self.assertIsNone(supplement.observations(None, prior.assign(btc_source="rebuilt"), through))
        self.assertEqual(supplement.coverage(prior, fresh)["retained_funds"], ["MSBT"])
        self.assertEqual(supplement.coverage(prior, fresh.assign(date=self.days[-1]))["used_funds"], ["MSBT"])

    def test_aggregate_cannot_supply_a_missing_fund_and_nonfinite_values_do_not_count(self):
        source = [{"date": "2026-12-30", "netFlowUsd": 1000},
                  {"date": "2026-12-31", "netFlowUsd": 1000, "btcCloseUsd": 49246,
                   "perEtfUsd": {"MSBT": None, "TBIT": 0, "BRRR": float("inf"), "BITB": False, "FBTC": -3200}}]
        with patch.object(funds, "get", return_value=Mock(**{"json.return_value": {"days": source}})):
            fresh = funds.provisional_flows()
        self.assertEqual(dict(zip(fresh.fund, fresh.flow_usd)), {"ARKB": 0., "FBTC": -3200.})
        self.assertTrue(fresh.btc_close_usd.eq(49246.).all())
        self.assertTrue(fresh.date.eq(self.days[-1]).all())

    def test_nonbenchmark_histories_can_arrive_without_any_index_column(self):
        positions = pd.DataFrame(dict(fund="IBIT", date=self.days, nav=40., shares_outstanding=20000.))
        self.assertEqual(build._reference_prices(positions), {})

    def test_price_fallback_never_borrows_another_day_or_overrides_an_index(self):
        observations = pd.DataFrame(dict(date=self.days[:2], btc_close_usd=[105., 106.]))
        market = pd.Series([200., 201., 202.], index=self.days[:3])
        none = pd.Series(dtype=float)
        price, label = supplement.price_fallback(
            self.days, pd.Series({self.days[0]: 102.}), none, observations, None, lambda: market)
        self.assertEqual(price.iloc[:3].tolist(), [102., 106., 202.])
        self.assertTrue(pd.isna(price.iloc[3]))
        self.assertEqual(list(label[1:]), [supplement.EST_PRICE, supplement.MARKET_CLOSE, "unavailable"])
        held = self.history.assign(price_basis=funds.MARKETVECTOR)
        price, _ = supplement.price_fallback(self.days, none, none, observations, held, None)
        self.assertTrue(price.eq(100.).all())

    def test_a_gap_in_download_cannot_displace_verified_shares(self):
        previous = self.history.copy()
        previous.loc[1, ["btc_source", "flow_source"]] = ["issuer history", "shares"]
        rows = self.history.copy()
        rows.loc[1, ["btc_held", "flow_usd", "flow_btc"]] = [10., 0., 0.]
        rows.at[2, "btc_held"] = 11.
        result = supplement.keep_observed(rows, previous)
        self.assertEqual(result.btc_held.tolist(), [10., 11., 12., 15.])
        self.assertEqual(result.flow_source.iloc[1], "shares")

    def test_rolling_history_keeps_verified_prefix_and_boundary_residual(self):
        previous = self.history.assign(fund="ARKB")
        window = previous.iloc[-1:].reset_index(drop=True).copy()
        window.loc[0, ["btc_held", "other_change_btc"]] = [16., np.nan]
        result = supplement.keep_observed(window, previous)
        self.assertEqual(result.date.tolist(), list(self.days))
        self.assertEqual(result.btc_held.tolist(), [10., 11., 12., 16.])
        self.assertEqual(result.other_change_btc.iloc[-1], 3.)

    def test_reissued_exact_position_does_not_create_a_second_flow(self):
        exact = pd.DataFrame(dict(btc_held=[16.], shares_outstanding=[100.]), index=self.days[-1:])
        fixed = build._reconcile_snapshots(self.history, exact, None, self.days[-1])
        self.assertEqual(fixed.btc_held.iloc[-1], 16.)
        self.assertEqual(fixed.flow_usd.iloc[-1], 100.)
        self.assertEqual(fixed.other_change_btc.iloc[-1], 3.)

    def test_coinshares_issuer_valuation_and_single_redemption_across_settlement(self):
        dates = pd.to_datetime(["2026-11-13", "2026-11-16", "2026-11-17"])
        snap = pd.DataFrame(dict(date=dates, fund="BRRR", btc_held=[5719.499914, 5663.125247, 5663.086459],
                                 shares_outstanding=[20305000., 20105000., 20105000.],
                                 nav=[19.41, 18.30, 17.98], net_assets=[394199239.5, 368005941., 361550225.5]))
        rows = self.history.iloc[:3].assign(fund="BRRR", date=dates)
        sec = pd.DataFrame(columns=["fund", "trade_date", "reported_btc"])
        feed = pd.Series([0., 0., -3596620.], index=dates)
        out = disclosures.apply(rows, "BRRR", None, snap, sec, feed)
        self.assertAlmostEqual(out.flow_usd.iloc[1], -3660840.)
        self.assertEqual(out.nav.iloc[1], 18.3042)
        self.assertEqual(out.flow_usd.iloc[2], 0.)
        self.assertTrue(out.flow_source.iloc[1:].eq("shares").all())
        snap.at[1, "nav"] = 16.45
        stale = disclosures.apply(rows, "BRRR", None, snap, sec, feed)
        self.assertTrue(stale.flow_source.iloc[1:].eq("provisional").all())
