"""US spot bitcoin ETF holdings, flows and quarter-end cost, published with each release."""
import io
import json
import os
from pathlib import Path
import warnings

import pandas as pd

from previous_release import previous_release_files

from .disclosures import FILE as DISCLOSURES_FILE
from .collect import CARRIED_FILES, ETF_HEALTH_FILE, TABLE_FILES, collect

ETF_FILES = TABLE_FILES + CARRIED_FILES


def get_etf_release(report_date, market_close=None) -> tuple[dict[str, pd.DataFrame], dict | None]:
    """Return `(files, health)` for this release. Never stops the release."""
    try:
        previous = {name: pd.read_csv(io.BytesIO(content))
                    for name, content in previous_release_files((*ETF_FILES, DISCLOSURES_FILE)).items()}
    except Exception as error:
        # Current-only issuers need the authenticated prior release to preserve
        # history. Never replace it with a fresh interpolation after a bad hash.
        warnings.warn(f"Could not verify previous ETF files: {error}", RuntimeWarning, stacklevel=2)
        return {}, _failure(report_date, "unavailable")
    try:
        files, log = collect(report_date, previous, market_close=market_close)
        return files, log.get("health")
    except Exception as error:
        if all(name in previous for name in ETF_FILES):
            warnings.warn(f"ETF collection failed ({error}); republishing the last release's ETF files",
                          RuntimeWarning, stacklevel=2)
            old = previous["etf_totals_daily.csv"]
            last = old["date"].max() if "date" in old and not old.empty else None
            return previous, _failure(report_date, "reused", last)
        warnings.warn(f"ETF collection failed ({error}); this release has no ETF files",
                      RuntimeWarning, stacklevel=2)
        return {}, _failure(report_date, "unavailable")


def _failure(report_date, status, last=None):
    return {"schema_version": 2, "status": status, "report_date": str(pd.Timestamp(report_date).date()),
            "data_through": last, "funds": {}, "generated_at_utc": pd.Timestamp.now(tz="UTC").isoformat()}


def write_etf_health(health: dict | None, output_dir: str | Path = "csv") -> Path | None:
    """Write structured per-fund ETF scraper health beside the release CSVs."""
    if not health:
        return None
    target = Path(output_dir) / ETF_HEALTH_FILE
    target.write_text(json.dumps(health, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as stream:
            coverage = health.get("coverage", {})
            print("### US spot Bitcoin ETF coverage", file=stream)
            print(f"Collection **{health.get('status')}**, through {health.get('data_through')}. "
                  f"Flow status **{coverage.get('flow_status', 'unavailable')}**.", file=stream)
            print("\n| Fund | Last issuer position | Last disclosure | Sessions behind | Holdings | Flow | Status |",
                  "\n|---|---|---|---|---|---|---|", file=stream)
            for symbol, item in sorted(health.get("funds", {}).items()):
                print(f"| {symbol} | {item['last_issuer_date']} | {item.get('last_disclosure_date', '')} | {item['consecutive_stale_days']} "
                      f"| {item['holdings_source']} | {item['flow_source']} | {item['status']} |", file=stream)
            if info := health.get("supplemental"):
                print(f"\nTFTC / SoSoValue through {info['latest_received']}. "
                      f"Used for {', '.join(info['used_funds']) or 'none'}. "
                      f"Retained for {', '.join(info['retained_funds']) or 'none'}. "
                      f"Missing flows for {', '.join(info['missing_funds']) or 'none'}. "
                      f"Estimated prices for {', '.join(info['estimated_price_funds']) or 'none'}.", file=stream)
            for symbol, check in health.get("flow_checks", {}).get("funds", {}).items():
                for day in check["recent_dates_above_tolerance"]:
                    print(f"- {symbol} on {day} needs review against the secondary flow feed.", file=stream)
            print(file=stream)
            for symbol, quarters in health.get("capital_checks", {}).items():
                for day, check in quarters.items():
                    if check["review"]:
                        print(f"- {symbol} through {day}: daily flows differ from comparable net capital by "
                              f"${check['difference_usd']:+,.0f}. Use the filing for the quarter.", file=stream)
    return target


def get_etf_files(report_date) -> dict[str, pd.DataFrame]:
    """This release's ETF files. If collection fails outright, the last release's files are
    republished; with none to fall back on, the ETF files are left out. Never stops the release."""
    files, _ = get_etf_release(report_date)
    return files
