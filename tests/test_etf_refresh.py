"""A second collection must preserve the market release and already known observations."""
import json
import os
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch

import pandas as pd

import etf_refresh
from etf import history
from etf import funds
from etf.quality import session_totals
from publication import format_float
from release_manifest import write_release_manifest
from validate_outputs import MODEL_PARAMETERS, OUTPUT_RULES


class RefreshTests(TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name).resolve() / "csv"
        self.path.mkdir()
        self.day = "2026-12-31"
        self.health = {"status": "ok", "report_date": self.day, "data_through": self.day, "funds": {}}
        self.rows = pd.DataFrame([
            dict(fund=f, date=self.day, btc_held=1., price_usd=100., net_assets_usd=100.,
                 btc_source="provisional" if f == "MSBT" else "exact",
                 flow_source="provisional" if f == "MSBT" else "shares",
                 market_share_pct=100 / len(funds.CURRENT), flow_btc=1., flow_usd=100., other_change_btc=0.)
            for f in funds.CURRENT])
        q = dict(quarter_end="2026-09-30", trade_date="2026-09-30", btc=1., cost_usd=90.,
                 fair_value_usd=100., cost_per_btc=90., unrealized_gain_usd=10.)
        self.frames = {
            "etf_daily.csv": self.rows,
            "etf_quarterly.csv": pd.DataFrame([dict(q, fund="IBIT", reported_btc=1.),
                                               dict(q, fund="ALL", funds_with_cost=1)]),
            "etf_nav_history.csv": pd.DataFrame([dict(fund="MSBT", date=self.day, nav=1.)]),
            "etf_snapshots.csv": pd.DataFrame([dict(fund="IBIT", as_of=self.day, btc_held=1.,
                                                    collected_at_utc="2027-01-01T00:30:00Z")]),
            "etf_filing_counts.csv": pd.DataFrame([dict(accession="1", counts="[]")]),
        }
        self.retotal()
        for name in OUTPUT_RULES:
            (self.path / name).write_bytes(b"unchanged market series")
        for name, frame in self.frames.items():
            frame.to_csv(self.path / name, index=False, float_format=format_float)
        self.manifest = self.path / "release_manifest.json"
        self.before = write_release_manifest(self.path, self.day, model_parameters=dict.fromkeys(MODEL_PARAMETERS, 1.0))
        self.before["generated_at"] = "2025-01-01T00:30:00+00:00"
        self.manifest.write_text(json.dumps(self.before))

    def retotal(self):
        totals = session_totals(self.rows).reset_index()
        totals["flow_weighted_entry_price"] = 100.
        self.frames["etf_totals_daily.csv"] = totals

    def run_refresh(self):
        def collect(day, market_close=None):
            self.assertEqual(Path(os.environ["PREVIOUS_RELEASE_DIR"]), self.path)
            return self.frames, self.health
        with patch.object(etf_refresh.etf, "get_etf_release", side_effect=collect), patch.dict(
                os.environ, {"GITHUB_STEP_SUMMARY": "", "PREVIOUS_RELEASE_DIR": "original"}):
            result = etf_refresh.refresh(self.path, self.day)
            self.assertEqual(os.environ["PREVIOUS_RELEASE_DIR"], "original")
            return result

    def test_recovery_keeps_non_etf_bytes_date_and_model(self):
        self.rows.loc[self.rows.fund.eq("MSBT"), "btc_source"] = "exact + daily flows"
        self.assertTrue(self.run_refresh())
        after = json.loads(self.manifest.read_text())
        for field in ("schema_version", "release_id", "report_date", "model_parameters"):
            self.assertEqual(after[field], self.before[field])
        self.assertGreater(after["generated_at"], self.before["generated_at"])
        for name in OUTPUT_RULES:
            self.assertEqual(after["files"][name], self.before["files"][name])
        self.assertNotEqual(after["files"]["etf_daily.csv"], self.before["files"]["etf_daily.csv"])
        self.assertFalse(self.run_refresh())

    def test_poll_timestamp_and_cache_changes_alone_are_not_a_release(self):
        self.frames["etf_snapshots.csv"]["collected_at_utc"] = "2027-01-01T04:15:00Z"
        self.frames["etf_filing_counts.csv"]["counts"] = "[1]"
        self.assertFalse(self.run_refresh())
        self.assertEqual(json.loads(self.manifest.read_text()), self.before)

    def test_new_disclosures_are_included_and_cannot_disappear(self):
        self.frames[etf_refresh.DISCLOSURES] = pd.DataFrame([dict(fund="BTCO", date=self.day, net_assets=1.)])
        self.assertTrue(self.run_refresh())
        self.assertIn(etf_refresh.DISCLOSURES, json.loads(self.manifest.read_text())["files"])
        self.frames.pop(etf_refresh.DISCLOSURES)
        with self.assertRaisesRegex(ValueError, "omitted"):
            self.run_refresh()

    def test_wrong_date_tampered_market_file_or_missing_artifact_prevents_collection(self):
        with patch.object(etf_refresh.etf, "get_etf_release") as collect:
            with self.assertRaisesRegex(ValueError, "report date"):
                etf_refresh.refresh(self.path, "2027-01-01")
            (self.path / "master_metrics_data.csv.gz").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                etf_refresh.refresh(self.path, self.day)
            (self.path / "etf_daily.csv").unlink()
            with self.assertRaisesRegex(ValueError, "invalid file record"):
                etf_refresh.refresh(self.path, self.day)
            collect.assert_not_called()

    def test_failed_stale_or_regressed_observations_are_never_published(self):
        for status in ("unavailable", "reused"):
            self.health["status"] = status
            with self.assertRaisesRegex(ValueError, "unavailable"):
                self.run_refresh()
        self.health.update(status="degraded", data_through="2026-12-30")
        with self.assertRaisesRegex(ValueError, "incorrectly"):
            self.run_refresh()
        self.health["data_through"] = self.day
        self.rows.loc[self.rows.fund.eq("IBIT"), "flow_source"] = "provisional"
        self.retotal()
        with self.assertRaisesRegex(ValueError, "coverage regressed"):
            self.run_refresh()
        self.frames.pop("etf_nav_history.csv")
        with self.assertRaisesRegex(ValueError, "inventory"):
            self.run_refresh()
        self.assertEqual(json.loads(self.manifest.read_text()), self.before)

    def test_rejects_lost_filing_cache_entry(self):
        self.frames["etf_filing_counts.csv"] = self.frames["etf_filing_counts.csv"].iloc[:0]
        with self.assertRaisesRegex(ValueError, "filing records"):
            self.run_refresh()
        self.assertEqual(json.loads(self.manifest.read_text()), self.before)

    def test_invesco_pending_position_may_settle_before_quantity_file(self):
        old = self.rows.loc[self.rows.fund.eq("BTCO")].set_index(["fund", "date"])
        old = old.assign(btc_source="exact + daily flows", flow_source="provisional")
        new = old.assign(btc_source=history.MODELED, flow_source="shares",
                         flow_basis=history.BTCO_BASIS, flow_usd=100000.)
        history.check_history(old, new)
        for rejected in (new.assign(flow_basis=""), new.assign(flow_usd=0.)):
            with self.assertRaisesRegex(ValueError, "lost an observed position"):
                history.check_history(old, rejected)

    def test_revised_values_pass_even_with_same_provenance(self):
        self.rows.loc[self.rows.fund.eq("MSBT"), ["flow_btc", "flow_usd"]] = [0., 0.]
        self.retotal()
        self.assertTrue(self.run_refresh())

    def test_bad_sums_rejected_before_replacing_any_files(self):
        self.rows.loc[0, "flow_usd"] += 10.
        with self.assertRaisesRegex(ValueError, "Invalid refreshed ETF"):
            self.run_refresh()
        self.assertEqual(json.loads(self.manifest.read_text()), self.before)

    def test_unchanged_poll_still_measures_late_updates_in_job_summary(self):
        summary = self.path.parent / "summary.md"
        with patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": str(summary)}), patch.object(
                etf_refresh.etf, "get_etf_release", return_value=(self.frames, self.health)):
            self.assertFalse(etf_refresh.refresh(self.path, self.day))
            self.assertIn("No material revisions", summary.read_text())
            self.assertIn("MSBT | provisional | provisional | +0.00", summary.read_text())
            self.rows.loc[self.rows.fund.eq("MSBT"), "flow_source"] = "shares"
            self.retotal()
            self.assertTrue(etf_refresh.refresh(self.path, self.day))
            self.assertIn("MSBT | provisional | shares | +0.00", summary.read_text())
