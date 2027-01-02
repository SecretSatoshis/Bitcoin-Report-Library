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
from etf.history import changed as history_changed
from etf.common import is_us_trading_day, previous_us_trading_day
from etf.quality import verify_series
from publication import format_float
from release_manifest import RELEASE_MANIFEST_NAME, install_release, write_release_manifest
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
        changed = history_changed(directory, stage, frames)
        _record_check(directory, daily, health, changed)
        etf.write_etf_health(health, stage)
        if not changed:
            return False
        names = set(before["files"]) | set(frames)
        after = write_release_manifest(stage, day, names, before["model_parameters"],
                                       paired_returns=before.get("paired_returns"))
        _verified(stage, day)
        if datetime.fromisoformat(after["generated_at"]) <= datetime.fromisoformat(before["generated_at"]):
            raise ValueError("Refreshed manifest timestamp must advance")
        if any(after["files"][name] != before["files"][name] for name in names - set(frames)):
            raise ValueError("Non-ETF file changed during ETF refresh")
        if _verified(directory, day) != before:
            raise RuntimeError("Base release changed during ETF refresh")
        install_release(stage, directory)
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
