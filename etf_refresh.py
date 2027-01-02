"""Recheck the previous UTC day's ETF files without regenerating market data."""
import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import pandas as pd

import etf
from etf.capital import CONTROLLED, CROSS_CHECKED
from etf.disclosures import BTCO_BASIS, MODELED, PENDING
from etf.common import is_us_trading_day, previous_us_trading_day
from etf.quality import verify_series
from etf.supplement import SOURCE_RANK
from publication import format_float
from release_manifest import RELEASE_MANIFEST_NAME, write_release_manifest
from validate_outputs import _validate_release_manifest


DISCLOSURES = etf.DISCLOSURES_FILE
REQUIRED = set(etf.ETF_FILES) - {DISCLOSURES}


def _verified(directory, day):
    errors = []
    _validate_release_manifest(directory, day, errors, required=True)
    if errors:
        raise ValueError("; ".join(errors))
    report = json.loads((directory / RELEASE_MANIFEST_NAME).read_text())
    if not REQUIRED.issubset(report["files"]):
        raise ValueError("The main market release must provide the full ETF history")
    return report


def _check_history(old, new):
    """Do not erase old fund-days, reported balances or previously usable flows."""
    if old.index.has_duplicates or new.index.has_duplicates or not old.index.isin(new.index).all():
        raise ValueError("ETF refresh lost or duplicated observations")
    aligned = new.loc[old.index]
    if "flow_source" in old:
        lower = aligned.flow_source.map(SOURCE_RANK) < old.flow_source.map(SOURCE_RANK)
        if "flow_basis" not in old and "flow_basis" in aligned:
            # Migrate only legacy fitted quarters that passed both controls,
            # and unchanged BTCO flows formerly labelled as trade-day shares
            # or balances without the required next settlement observation.
            fund = old.index.get_level_values("fund")
            fitted = (fund.isin(CONTROLLED) & old.btc_source.eq("rebuilt")
                      & old.flow_source.eq("estimated") & aligned.flow_basis.eq(CROSS_CHECKED))
            pending = ((fund == "BTCO") & aligned.flow_basis.eq(PENDING)
                       & aligned.flow_usd.eq(old.flow_usd) & aligned.flow_btc.eq(old.flow_btc))
            lower &= ~(aligned.flow_source.eq("provisional") & (fitted | pending))
        if lower.any():
            raise ValueError("ETF flow coverage regressed")
        exact = {"exact", "exact + daily flows", "exact + unknown flow"}
        lost = old.btc_source.isin(exact) & ~aligned.btc_source.isin(exact)
        if lost.any() and "flow_basis" in aligned:
            # A pending Invesco snapshot covers the pre-settlement shares.
            # The raw observation remains protected by the snapshot check.
            settling = ((old.index.get_level_values("fund") == "BTCO")
                        & old.btc_source.isin(["exact + daily flows", "exact + unknown flow"])
                        & aligned.btc_source.eq(MODELED) & aligned.flow_source.eq("shares")
                        & aligned.flow_basis.eq(BTCO_BASIS) & aligned.flow_usd.abs().gt(0))
            lost &= ~settling
        if lost.any():
            raise ValueError("ETF refresh lost an observed position")
    for key in ("reported_btc", "cost_usd", "issued_usd", "redeemed_usd"):
        if key in old and (key not in aligned or (old[key].notna() & aligned[key].isna()).any()):
            raise ValueError(f"ETF refresh lost {key}")


def _changed(directory, stage, names):
    # Exclude collection timestamps, filing caches and derived rounding residuals.
    # A new dated snapshot or disclosure can inform the following day's flows.
    keys = {
        "etf_daily.csv": ["fund", "date"], "etf_quarterly.csv": ["fund", "quarter_end"],
        "etf_snapshots.csv": ["fund", "as_of"], "etf_nav_history.csv": ["fund", "date"],
        DISCLOSURES: ["fund", "date"],
    }
    changed = False
    for name, index in keys.items():
        if name not in names:
            continue
        def series(path):
            return (pd.read_csv(path / name).set_index(index).sort_index()
                    .drop(columns=["collected_at_utc", "other_change_btc", "market_share_pct",
                                   "daily_vs_sec_pct", "note"], errors="ignore"))
        new = series(stage)
        if not (directory / name).exists():
            changed |= not new.empty
            continue
        old = series(directory)
        if name == "etf_nav_history.csv":
            # Old downloads may contain a zero placeholder in place of a price.
            old = old.loc[old.nav.gt(0)]
        _check_history(old, new)
        try:
            pd.testing.assert_frame_equal(old, new, check_dtype=False, check_like=True,
                                          check_exact=False, rtol=1e-10, atol=1e-9)
        except AssertionError:
            changed = True
    return changed


def _record_check(directory, daily, health, changed):
    """Measure what the second poll adds, including on days with no publication."""
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary:
        return
    old = pd.read_csv(directory / "etf_daily.csv")
    day = health["data_through"]
    before = old.loc[old.date.eq(day)].set_index("fund")
    after = daily.loc[daily.date.eq(day)].set_index("fund")
    with open(summary, "a", encoding="utf-8") as stream:
        result = "Revisions ready for validation" if changed else "No material revisions"
        print("### ETF recheck", file=stream)
        print(f"{result} for {day}. Checked at {health.get('generated_at_utc', 'unknown')}.", file=stream)
        print("\n| Fund | Previous flow source | Current flow source | USD change | BTC balance change |",
              "\n|---|---|---|---:|---:|", file=stream)
        for symbol, row in after.sort_index().iterrows():
            prior = before.loc[symbol] if symbol in before.index else None
            if prior is None:
                print(f"| {symbol} | missing | {row.flow_source} | — | — |", file=stream)
                continue
            usd = row.flow_usd - prior.flow_usd
            amount = f"{usd:+,.2f}" if pd.notna(usd) else "—"
            print(f"| {symbol} | {prior.flow_source} | {row.flow_source} | {amount} | "
                  f"{row.btc_held - prior.btc_held:+,.6f} |", file=stream)
        print(file=stream)


def refresh(directory, report_date):
    """Return False for an unchanged collection. Invalid candidates never replace the release."""
    directory = Path(directory).resolve()
    day = pd.Timestamp(report_date)
    before = _verified(directory, day)
    last = day if is_us_trading_day(day) else previous_us_trading_day(day)
    # Pin state to the verified checkout, including for local invocations.
    previous = os.environ.get("PREVIOUS_RELEASE_DIR")
    os.environ["PREVIOUS_RELEASE_DIR"] = str(directory)
    try:
        # The manifest verifies the market prices before they may be used.
        if "summary_history.csv" in before["files"]:
            def close_prices():
                prices = pd.read_csv(directory / "summary_history.csv", parse_dates=["date"])
                return prices.loc[prices.Metric.eq("Bitcoin Price USD")].set_index("date").Value
            frames, health = etf.get_etf_release(day, market_close=close_prices)
        else:
            frames, health = etf.get_etf_release(day)
    finally:
        if previous is None:
            os.environ.pop("PREVIOUS_RELEASE_DIR", None)
        else:
            os.environ["PREVIOUS_RELEASE_DIR"] = previous
    if (not health or health.get("status") not in {"ok", "degraded"}
            or health.get("report_date") != str(day.date()) or health.get("data_through") != str(last.date())):
        raise ValueError("ETF collection was unavailable, reused or dated incorrectly")
    if not REQUIRED.issubset(frames) or set(frames) - REQUIRED - {DISCLOSURES}:
        raise ValueError("ETF refresh returned an invalid file inventory")
    if DISCLOSURES in before["files"] and DISCLOSURES not in frames:
        raise ValueError("ETF refresh omitted existing issuer disclosures")
    # Stage the candidate and check it at public CSV precision before touching any output.
    with TemporaryDirectory(dir=directory.parent) as temp:
        stage = Path(temp)
        shutil.copytree(directory, stage, dirs_exist_ok=True)
        for name, frame in frames.items():
            frame.to_csv(stage / name, index=False, float_format=format_float)
        daily, totals, quarterly = (pd.read_csv(stage / f"etf_{k}.csv")
                                    for k in ("daily", "totals_daily", "quarterly"))
        errors = verify_series(daily, totals, quarterly)
        if errors or totals.date.iloc[-1] != str(last.date()):
            raise ValueError(f"Invalid refreshed ETF series or last trading date: {errors}")
        changed = _changed(directory, stage, frames)
        _record_check(directory, daily, health, changed)
        etf.write_etf_health(health, stage)
        if not changed:
            return False
        names = set(before["files"]) | set(frames)
        after = write_release_manifest(stage, day, names, before["model_parameters"])
        _verified(stage, day)
        if datetime.fromisoformat(after["generated_at"]) <= datetime.fromisoformat(before["generated_at"]):
            raise ValueError("Refreshed manifest timestamp must advance")
        if any(after["files"][name] != before["files"][name] for name in names - set(frames)):
            raise ValueError("Non-ETF file changed during ETF refresh")
        for name in [*frames, etf.ETF_HEALTH_FILE, RELEASE_MANIFEST_NAME]:
            (stage / name).replace(directory / name)
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-date", required=True)
    target = parser.parse_args().report_date
    if target != str(datetime.now(timezone.utc).date() - timedelta(days=1)):
        parser.error("Only the previous UTC day's release may be refreshed")
    updated = refresh("csv", target)
    print("ETF revision ready for validation" if updated else "No material ETF revisions. Keeping the release unchanged.")
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as stream:
            print(f"publish={str(updated).lower()}", file=stream)
