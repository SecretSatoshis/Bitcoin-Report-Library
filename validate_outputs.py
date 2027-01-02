"""Validate generated report artifacts without fetching or mutating data."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from annual_data import ANNUAL_REFERENCE_FILE, ANNUAL_SERIES
from candle_data import CANDLE_FILES, validate_candle_exports
from release_manifest import release_revision
from etf.common import is_us_trading_day, previous_us_trading_day
from etf import ETF_FILES, DISCLOSURES_FILE
from etf.quality import verify_series
from freshness import assert_price_outlook_current
from etf.build import MIN_AUM_COVERAGE_FOR_FLOWS
from data_definitions import FUNDAMENTALS_TEMPLATE, STOCK_TICKERS
from data_definitions import REPORT_DATE as CLOCK_REPORT_DATE
from data_validation import validate_calendar, validate_candles
from report_tables import (
    CORRELATION_ASSETS,
    CORRELATION_MATRIX_PERIODS,
    PERFORMANCE_GROUPS,
    PERFORMANCE_RETURN_FIELDS,
    RELATIVE_RANK_FILE,
    RELATIVE_RANK_COLUMNS,
    RELATIVE_RANK_ROLLING_DAYS,
    asset_valuation_definitions,
    create_relative_value_rank_changes,
    _nupl_sentiment,
    _power_law_valuation,
    create_fundamentals_table,
)


@dataclass(frozen=True)
class RowBounds:
    """Inclusive row-count limits for one output; maximum None means unbounded."""
    minimum: int
    maximum: int | None = None


# Row-count bounds: loose for growing histories, tight for fixed-shape tables. They catch
# truncated, header-only, duplicated and runaway files.
OUTPUT_RULES = {
    "correlation_matrix.csv": RowBounds(len(CORRELATION_ASSETS) * len(CORRELATION_MATRIX_PERIODS),
                                        len(CORRELATION_ASSETS) * len(CORRELATION_MATRIX_PERIODS)),
    ANNUAL_REFERENCE_FILE: RowBounds(50, 10_000),
    "cycle_low_data.csv": RowBounds(1, 100_000),
    "drawdown_data.csv": RowBounds(1, 100_000),
    "fundamentals_table.csv": RowBounds(1, 1_000),
    "halving_data.csv": RowBounds(1, 100_000),
    "master_metrics_data.csv.gz": RowBounds(365, 100_000),
    "monthly_heatmap_data.csv": RowBounds(4, 1_000),
    "mtd_return_comparison.csv": RowBounds(2, 10),
    "mtd_price_paths.csv": RowBounds(29, 32),
    "onchain_price_models.csv": RowBounds(365, 100_000),
    "performance_table.csv": RowBounds(1, 1_000),
    "price_outlook.csv": RowBounds(1, 1_000),
    "relative_value_comparison.csv": RowBounds(2, 1_000),
    RELATIVE_RANK_FILE: RowBounds((4 + len(RELATIVE_RANK_ROLLING_DAYS)) * len(asset_valuation_definitions()),
                                 (4 + len(RELATIVE_RANK_ROLLING_DAYS)) * len(asset_valuation_definitions())),
    "report_ohlc_summary.csv": RowBounds(1, 1),
    "roi_table.csv": RowBounds(1, 100),
    "summary_history.csv": RowBounds(31, 1_000),
    "summary_table.csv": RowBounds(1, 100),
    "ytd_return_comparison.csv": RowBounds(2, 10),
    "ytd_price_paths.csv": RowBounds(365, 366),
}


# The ETF files are optional (a release without them still publishes) but checked when present.
ETF_RULES = {
    "etf_daily.csv": RowBounds(1_000, 1_000_000),
    "etf_totals_daily.csv": RowBounds(100, 100_000),
    "etf_quarterly.csv": RowBounds(10, 100_000),
    DISCLOSURES_FILE: RowBounds(1, 1_000_000),
    "etf_snapshots.csv": RowBounds(1, 1_000_000),
    "etf_nav_history.csv": RowBounds(1, 1_000_000),
    "etf_filing_counts.csv": RowBounds(1, 100_000),
}


REQUIRED_COLUMNS = {
    "correlation_matrix.csv": {"Report Date", "Window Days", "Category", "Asset", "Ticker"}
        | {ticker for _, _, ticker, _ in CORRELATION_ASSETS},
    "etf_daily.csv": {"fund", "date", "btc_held", "btc_source", "flow_btc", "flow_usd", "market_share_pct"},
    "etf_totals_daily.csv": {"date", "total_btc", "total_flow_btc", "cumulative_flow_usd", "flow_weighted_entry_price"},
    "etf_quarterly.csv": {"fund", "quarter_end", "btc", "cost_usd", "cost_per_btc"},
    DISCLOSURES_FILE: {"fund", "date", "net_assets", "source", "flow_usd", "nav", "shares_outstanding"},
    "etf_snapshots.csv": {"fund", "as_of", "btc_held"},
    ANNUAL_REFERENCE_FILE: {"series", "year", "value", "unit", "source", "source_url", "retrieved_date"},
    "cycle_low_data.csv": {"days_since_cycle_low", "index_value", "Cycle"},
    "drawdown_data.csv": {"days_since_ath", "drawdown_pct", "Cycle"},
    "fundamentals_table.csv": {"Section", "Metric", "Current Value"},
    "halving_data.csv": {"days_since_halving", "index_value", "Era"},
    "master_metrics_data.csv.gz": {
        "date", "price_close", "market_cap", "metcalfe_value",
        "power_law_price", "60_day_ma_hash_rate", "hash_ribbon_capitulation",
        "price_close_4y_cagr",
    },
    "monthly_heatmap_data.csv": {
        "Year", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul",
        "Aug", "Sep", "Oct", "Nov", "Dec", "Yearly",
    },
    "mtd_return_comparison.csv": {
        "Year", "End Price ($)", "Return (%)", "Report Date Return (%)",
    },
    "mtd_price_paths.csv": {"day"},
    "onchain_price_models.csv": {
        "date", "BTC Price", "Electricity Cost", "Metcalfe Value", "Power Law Price",
        "50-day MA", "3-month MA", "200-day MA", "1-year MA", "200-week MA",
    },
    "performance_table.csv": {"Category", "Asset", "Price", *PERFORMANCE_RETURN_FIELDS},
    "price_outlook.csv": {"label", "price", "type", "color", "outlook_year", "start_date"},
    "relative_value_comparison.csv": {"Asset", "Market Cap (USD)", "BTC Price at Market Cap"},
    RELATIVE_RANK_FILE: set(RELATIVE_RANK_COLUMNS),
    "report_ohlc_summary.csv": {"date", "daily_close"},
    "roi_table.csv": {"Time Frame", "ROI (%)", "Start Date", "Start Price"},
    "summary_history.csv": {"Metric", "date", "Value"},
    "summary_table.csv": {"Metric", "Value", "Label", "Category"},
    "ytd_return_comparison.csv": {
        "Year", "End Price ($)", "Return (%)", "Report Date Return (%)",
    },
    "ytd_price_paths.csv": {"day_of_year"},
}


SUMMARY_HISTORY_METRICS = {
    "Bitcoin Price USD",
    "Bitcoin Market Cap",
    "Sats Per Dollar",
    "Bitcoin Supply",
    "Bitcoin Miner Revenue",
    "Bitcoin Transaction Volume",
}


RETAINED_OUTPUTS = {
    RELATIVE_RANK_FILE,
    "correlation_matrix.csv",
    "etf_daily.csv",
    "etf_totals_daily.csv",
    "etf_quarterly.csv",
    ANNUAL_REFERENCE_FILE,
    "fundamentals_table.csv",
    "cycle_low_data.csv",
    "halving_data.csv",
    "master_metrics_data.csv.gz",
    "monthly_heatmap_data.csv",
    "mtd_return_comparison.csv",
    "mtd_price_paths.csv",
    "onchain_price_models.csv",
    "performance_table.csv",
    "price_outlook.csv",
    "relative_value_comparison.csv",
    "report_ohlc_summary.csv",
    "summary_history.csv",
    "summary_table.csv",
    "ytd_return_comparison.csv",
    "ytd_price_paths.csv",
}


_INFINITY_TOKENS = {
    "inf",
    "+inf",
    "-inf",
    "infinity",
    "+infinity",
    "-infinity",
}


def _chunk_has_infinity(chunk: pd.DataFrame) -> bool:
    """True if a CSV chunk holds an infinite value, numeric or written as text ("inf")."""
    numeric = chunk.select_dtypes(include=[np.number])
    if not numeric.empty and np.isinf(numeric.to_numpy(dtype=float)).any():
        return True

    for column in chunk.columns.difference(numeric.columns):
        values = chunk[column].dropna().astype(str).str.strip().str.lower()
        if values.isin(_INFINITY_TOKENS).any():
            return True
    return False


def _scan_csv(
    path: Path, retain: bool
) -> tuple[int, set[str], set[str], bool, pd.DataFrame | None]:
    """Stream a CSV once: (row count, columns, columns with no value, contains infinity,
    frame if retained)."""
    row_count = 0
    columns: set[str] = set()
    populated: set[str] = set()
    contains_infinity = False
    retained_chunks = []

    reader = pd.read_csv(path, chunksize=10_000, low_memory=False)
    for chunk in reader:
        columns = set(chunk.columns)
        populated.update(chunk.columns[chunk.notna().any()])
        row_count += len(chunk)
        contains_infinity = contains_infinity or _chunk_has_infinity(chunk)
        if retain:
            retained_chunks.append(chunk)

    frame = None
    if retain:
        frame = (
            pd.concat(retained_chunks, ignore_index=True)
            if retained_chunks
            else pd.DataFrame(columns=sorted(columns))
        )
    return row_count, columns, columns - populated, contains_infinity, frame


def _normalized_dates(
    frame: pd.DataFrame,
    column: str,
    filename: str,
    errors: list[str],
) -> pd.Series | None:
    """Parse a date column to midnight timestamps; report and return None if any are invalid."""
    if column not in frame.columns:
        return None
    dates = pd.to_datetime(frame[column], errors="coerce").dt.normalize()
    if dates.isna().any():
        errors.append(f"{filename}: {column!r} contains invalid or missing dates")
        return None
    return dates


def _validate_dated_output(
    frames: dict[str, pd.DataFrame],
    filename: str,
    column: str,
    expected_report_date: pd.Timestamp,
    errors: list[str],
    require_every_row: bool = False,
) -> None:
    """Require a dated output to end on the report date (every row, when require_every_row)."""
    frame = frames.get(filename)
    if frame is None or frame.empty:
        return
    dates = _normalized_dates(frame, column, filename, errors)
    if dates is None:
        return

    if require_every_row:
        mismatches = dates.ne(expected_report_date)
        if mismatches.any():
            found = sorted(dates[mismatches].dt.strftime("%Y-%m-%d").unique())
            errors.append(
                f"{filename}: expected every {column!r} to be "
                f"{expected_report_date.date()}, found {found}"
            )
    elif dates.max() != expected_report_date:
        errors.append(
            f"{filename}: latest {column!r} is {dates.max().date()}, "
            f"expected {expected_report_date.date()}"
        )


# Large exports whose date column alone is read to check the cutoff.
INDEX_CUTOFF_OUTPUTS = {
    "master_metrics_data.csv.gz": "date",
}

# Histories in which every column must hold at least one value. A wholly empty column
# means an upstream series failed outright (e.g. a dropped Yahoo ticker), and the charts
# built from this release would fail on it.
NO_EMPTY_COLUMN_OUTPUTS = {"master_metrics_data.csv.gz"}


def _validate_index_cutoff(
    output_dir: Path,
    filename: str,
    column: str,
    expected_report_date: pd.Timestamp,
    errors: list[str],
    frame: pd.DataFrame | None = None,
) -> None:
    """Assert a large dated export ends exactly on the report date."""
    if frame is not None and column in frame.columns:
        index = frame[column]
    else:
        path = output_dir / filename
        if not path.is_file():
            return
        try:
            index = pd.read_csv(path, usecols=[column])[column]
        except (OSError, UnicodeError, ValueError, pd.errors.ParserError) as exc:
            errors.append(f"{filename}: cannot read {column!r} ({exc})")
            return

    parsed = pd.to_datetime(index, errors="coerce")
    if parsed.isna().any():
        errors.append(f"{filename}: {column!r} contains invalid or missing dates")
        return
    dates = parsed.dt.normalize()
    try:
        validate_calendar(pd.DatetimeIndex(parsed), filename)
    except (RuntimeError, ValueError) as exc:
        errors.append(str(exc))
    if dates.max() != expected_report_date:
        errors.append(
            f"{filename}: latest {column!r} is {dates.max().date()}, "
            f"expected {expected_report_date.date()}"
        )


def _current_history_position(report_date: pd.Timestamp, period: str) -> int:
    """Row position of the report date in the MTD (day) or YTD (common-year ordinal) history."""
    if period == "mtd":
        return report_date.day
    if report_date.month == 2 and report_date.day == 29:
        return 59
    position = report_date.dayofyear
    if report_date.is_leap_year and report_date.month > 2:
        position -= 1
    return position


def _validate_history_position(
    frames: dict[str, pd.DataFrame],
    filename: str,
    index_column: str,
    period: str,
    expected_report_date: pd.Timestamp,
    errors: list[str],
) -> None:
    """Require the current year's MTD/YTD return path to end exactly at the report date."""
    frame = frames.get(filename)
    if frame is None or frame.empty:
        return
    year_column = str(expected_report_date.year)
    if year_column not in frame.columns:
        errors.append(f"{filename}: missing current-year column {year_column!r}")
        return

    current = frame.loc[frame[year_column].notna(), index_column]
    positions = pd.to_numeric(current, errors="coerce")
    if not np.isfinite(positions).all() or (positions % 1 != 0).any():
        errors.append(f"{filename}: current-year positions must be finite integer days")
        return
    if positions.empty:
        errors.append(f"{filename}: current-year column {year_column!r} is empty")
        return

    actual = int(positions.max())
    expected = _current_history_position(expected_report_date, period)
    if actual != expected:
        errors.append(
            f"{filename}: current-year series ends at {index_column}={actual}, "
            f"expected {expected} for {expected_report_date.date()}"
        )


def _unique_numeric_values(
    frame: pd.DataFrame,
    value_column: str,
    mask: pd.Series | None = None,
) -> list[float]:
    """Sorted distinct numeric values of a column, optionally for the masked rows only."""
    values = frame.loc[mask, value_column] if mask is not None else frame[value_column]
    return sorted(pd.to_numeric(values, errors="coerce").dropna().unique().tolist())


def _validate_price_agreement(
    frames: dict[str, pd.DataFrame],
    expected_report_date: pd.Timestamp,
    errors: list[str],
) -> None:
    """Require every output that states the report-date Bitcoin price to state the same one."""
    prices: dict[str, float] = {}

    summary = frames.get("summary_table.csv")
    if summary is not None and {"Metric", "Value"}.issubset(summary.columns):
        values = _unique_numeric_values(
            summary, "Value", summary["Metric"].eq("Bitcoin Price USD")
        )
        if len(values) == 1:
            prices["summary_table.csv"] = values[0]
        else:
            errors.append("summary_table.csv: expected one Bitcoin Price USD value")

    performance = frames.get("performance_table.csv")
    if performance is not None and {"Asset", "Price"}.issubset(performance.columns):
        values = _unique_numeric_values(
            performance, "Price", performance["Asset"].eq("Bitcoin - [BTC]")
        )
        if len(values) == 1:
            prices["performance_table.csv"] = values[0]
        else:
            errors.append("performance_table.csv: Bitcoin rows do not share one price")

    dated_price_sources = {
        "onchain_price_models.csv": ("date", "BTC Price"),
        "report_ohlc_summary.csv": ("date", "daily_close"),
    }
    for filename, (date_column, value_column) in dated_price_sources.items():
        frame = frames.get(filename)
        if frame is None or not {date_column, value_column}.issubset(frame.columns):
            continue
        dates = pd.to_datetime(frame[date_column], errors="coerce").dt.normalize()
        values = _unique_numeric_values(
            frame, value_column, dates.eq(expected_report_date)
        )
        if len(values) == 1:
            prices[filename] = values[0]
        else:
            errors.append(
                f"{filename}: expected one price for {expected_report_date.date()}"
            )

    for filename in ("mtd_return_comparison.csv", "ytd_return_comparison.csv"):
        frame = frames.get(filename)
        if frame is None or not {"Year", "End Price ($)"}.issubset(frame.columns):
            continue
        values = _unique_numeric_values(
            frame,
            "End Price ($)",
            frame["Year"].astype(str).eq(str(expected_report_date.year)),
        )
        if len(values) == 1:
            prices[filename] = values[0]
        else:
            errors.append(f"{filename}: expected one current-year end price")

    if len(prices) < 2:
        return
    reference_name, reference_price = next(iter(prices.items()))
    for filename, price in prices.items():
        if not np.isclose(price, reference_price, rtol=1e-9, atol=1e-6):
            errors.append(
                f"{filename}: report-date BTC price {price} disagrees with "
                f"{reference_name} ({reference_price})"
            )


def _validate_return_agreement(
    frames: dict[str, pd.DataFrame],
    expected_report_date: pd.Timestamp,
    errors: list[str],
) -> None:
    """Require the MTD and YTD returns to agree across performance, comparison and heatmap outputs."""
    returns: dict[str, dict[str, float]] = {"MTD": {}, "YTD": {}}

    performance = frames.get("performance_table.csv")
    performance_columns = {"Asset", "MTD Return (%)", "YTD Return (%)"}
    if performance is not None and performance_columns.issubset(performance.columns):
        bitcoin_rows = performance.loc[
            performance["Asset"].eq("Bitcoin - [BTC]")
        ]
        for period, column in (
            ("MTD", "MTD Return (%)"),
            ("YTD", "YTD Return (%)"),
        ):
            values = _unique_numeric_values(bitcoin_rows, column)
            if len(values) == 1:
                returns[period]["performance_table.csv"] = values[0]
            else:
                errors.append(
                    f"performance_table.csv: Bitcoin rows do not share one {period} return"
                )

    for period, filename in (
        ("MTD", "mtd_return_comparison.csv"),
        ("YTD", "ytd_return_comparison.csv"),
    ):
        frame = frames.get(filename)
        comparison_columns = {"Year", "Return (%)", "Report Date Return (%)"}
        if frame is None or not comparison_columns.issubset(frame.columns):
            continue
        current_rows = frame.loc[
            frame["Year"].astype(str).eq(str(expected_report_date.year))
        ]
        if len(current_rows) != 1:
            errors.append(
                f"{filename}: expected exactly one row for {expected_report_date.year}"
            )
            continue
        for column in ("Return (%)", "Report Date Return (%)"):
            values = _unique_numeric_values(current_rows, column)
            if len(values) == 1:
                returns[period][f"{filename} {column}"] = values[0]
            else:
                errors.append(
                    f"{filename}: current-year {column!r} is missing or non-numeric"
                )

    heatmap = frames.get("monthly_heatmap_data.csv")
    month_column = expected_report_date.strftime("%b")
    heatmap_columns = {"Year", month_column, "Yearly"}
    if heatmap is not None and heatmap_columns.issubset(heatmap.columns):
        current_rows = heatmap.loc[
            heatmap["Year"].astype(str).eq(str(expected_report_date.year))
        ]
        if len(current_rows) != 1:
            errors.append(
                "monthly_heatmap_data.csv: expected exactly one current-year row"
            )
        else:
            for period, column in (("MTD", month_column), ("YTD", "Yearly")):
                values = _unique_numeric_values(current_rows, column)
                if len(values) == 1:
                    returns[period][f"monthly_heatmap_data.csv {column}"] = values[0]
                else:
                    errors.append(
                        f"monthly_heatmap_data.csv: current-year {column!r} "
                        "is missing or non-numeric"
                    )

    for period, sources in returns.items():
        if len(sources) < 2:
            continue
        reference_name, reference_value = next(iter(sources.items()))
        for source_name, value in sources.items():
            if not np.isclose(value, reference_value, rtol=1e-9, atol=1e-9):
                errors.append(
                    f"{source_name}: BTC {period} return {value} disagrees with "
                    f"{reference_name} ({reference_value})"
                )


def _validate_cycle_contracts(
    frames: dict[str, pd.DataFrame],
    errors: list[str],
) -> None:
    """Require cycle-low and halving series to start at day 0 with index 1.0, in order, without gaps."""
    cycle = frames.get("cycle_low_data.csv")
    cycle_columns = {"days_since_cycle_low", "index_value", "Cycle"}
    if cycle is not None and cycle_columns.issubset(cycle.columns):
        if "observation_date" in cycle:
            dates = pd.to_datetime(cycle.observation_date, errors="coerce")
            if dates.isna().any() or not dates.diff().iloc[1:].eq(pd.Timedelta(days=1)).all():
                errors.append("cycle_low_data.csv: observation dates overlap or have gaps")
        for label, group in cycle.groupby("Cycle", sort=False):
            ordered = group
            days = pd.to_numeric(ordered["days_since_cycle_low"], errors="coerce")
            values = pd.to_numeric(ordered["index_value"], errors="coerce")
            if days.isna().any() or values.isna().any():
                errors.append(f"cycle_low_data.csv: {label!r} has non-numeric rows")
                continue
            if not np.array_equal(days, np.arange(len(group))):
                errors.append(f"cycle_low_data.csv: {label!r} day numbers must be consecutive")
            if days.iloc[0] != 0 or not np.isclose(values.iloc[0], 1.0):
                errors.append(
                    f"cycle_low_data.csv: {label!r} must start at day 0/index 1.0"
                )
            if values.min() < 1.0 - 1e-12:
                errors.append(
                    f"cycle_low_data.csv: {label!r} falls below its cycle-low "
                    f"baseline ({values.min()})"
                )

    halving = frames.get("halving_data.csv")
    halving_columns = {"days_since_halving", "index_value", "Era"}
    if halving is not None and halving_columns.issubset(halving.columns):
        if halving["Era"].eq("Genesis Era").any():
            errors.append(
                "halving_data.csv: Genesis Era has no positive day-0 source price "
                "and must be omitted"
            )
        for label, group in halving.groupby("Era", sort=False):
            ordered = group
            days = pd.to_numeric(ordered["days_since_halving"], errors="coerce")
            values = pd.to_numeric(ordered["index_value"], errors="coerce")
            if days.isna().any() or values.isna().any():
                errors.append(f"halving_data.csv: {label!r} has non-numeric rows")
                continue
            if not np.array_equal(days, np.arange(len(group))):
                errors.append(f"halving_data.csv: {label!r} day numbers must be consecutive")
            if days.iloc[0] != 0 or not np.isclose(values.iloc[0], 1.0):
                errors.append(
                    f"halving_data.csv: {label!r} must start at day 0/index 1.0"
                )


# The published price moving averages (metrics.py), recomputed independently here.
PRICE_MOVING_AVERAGE_DAYS = {
    "50-day MA": 50,
    "3-month MA": 90,
    "200-day MA": 200,
    "1-year MA": 365,
    "200-week MA": 1400,
}


def _validate_price_moving_averages(
    frames: dict[str, pd.DataFrame],
    errors: list[str],
) -> None:
    """Recompute the published price moving averages from the published daily prices."""
    filename = "onchain_price_models.csv"
    frame = frames.get(filename)
    columns = {"date", "BTC Price", *PRICE_MOVING_AVERAGE_DAYS}
    if frame is None or frame.empty or not columns.issubset(frame.columns):
        return
    prices = pd.Series(
        pd.to_numeric(frame["BTC Price"], errors="coerce").to_numpy(),
        index=pd.to_datetime(frame["date"]),
    ).sort_index()
    for column, days in PRICE_MOVING_AVERAGE_DAYS.items():
        window = prices.rolling(f"{days}D")
        expected = window.mean().where(window.count() == days).to_numpy()
        actual = pd.Series(
            pd.to_numeric(frame[column], errors="coerce").to_numpy(),
            index=pd.to_datetime(frame["date"]),
        ).sort_index().to_numpy()
        if not np.allclose(actual, expected, rtol=1e-9, atol=1e-6, equal_nan=True):
            errors.append(
                f"{filename}: {column!r} is not the {days}-day average of BTC Price"
            )


def _validate_report_agreement(
    frames: dict[str, pd.DataFrame],
    expected_report_date: pd.Timestamp,
    errors: list[str],
) -> None:
    """Cross-file checks: report dates, prices, returns, cycles and moving averages agree."""
    _validate_dated_output(
        frames, "onchain_price_models.csv", "date", expected_report_date, errors
    )
    _validate_dated_output(
        frames,
        "report_ohlc_summary.csv",
        "date",
        expected_report_date,
        errors,
        require_every_row=True,
    )

    history = frames.get("summary_history.csv")
    if history is not None and not history.empty:
        found_metrics = set(history["Metric"].dropna()) if "Metric" in history else set()
        missing_metrics = sorted(SUMMARY_HISTORY_METRICS - found_metrics)
        extra_metrics = sorted(found_metrics - SUMMARY_HISTORY_METRICS)
        if missing_metrics:
            errors.append(f"summary_history.csv: missing metrics {missing_metrics}")
        if extra_metrics:
            errors.append(f"summary_history.csv: unexpected metrics {extra_metrics}")

        if {"Metric", "date"}.issubset(history.columns):
            expected_start = expected_report_date - pd.Timedelta(days=30)
            for metric, group in history.groupby("Metric"):
                dates = _normalized_dates(group, "date", "summary_history.csv", errors)
                if dates is None:
                    continue
                if len(group) != 31 or dates.nunique() != 31:
                    errors.append(
                        f"summary_history.csv: {metric!r} has {len(group)} rows/"
                        f"{dates.nunique()} dates; expected 31 daily endpoints"
                    )
                if dates.min() != expected_start or dates.max() != expected_report_date:
                    errors.append(
                        f"summary_history.csv: {metric!r} spans "
                        f"{dates.min().date()} to {dates.max().date()}, expected "
                        f"{expected_start.date()} to {expected_report_date.date()}"
                    )

    _validate_history_position(
        frames,
        "mtd_price_paths.csv",
        "day",
        "mtd",
        expected_report_date,
        errors,
    )
    _validate_history_position(
        frames,
        "ytd_price_paths.csv",
        "day_of_year",
        "ytd",
        expected_report_date,
        errors,
    )
    _validate_price_agreement(frames, expected_report_date, errors)
    _validate_return_agreement(frames, expected_report_date, errors)
    _validate_cycle_contracts(frames, errors)
    _validate_dated_output(frames, "cycle_low_data.csv", "observation_date", expected_report_date, errors)
    _validate_price_moving_averages(frames, errors)


def _prepare_master_frame(raw_master: pd.DataFrame | None) -> pd.DataFrame | None:
    """Index a retained master_metrics_data frame by parsed calendar dates once."""
    if raw_master is None or "date" not in raw_master.columns:
        return None
    dates = pd.to_datetime(raw_master["date"], errors="coerce")
    if dates.isna().any():
        return None
    indexed = raw_master.drop(columns=["date"]).copy()
    indexed.index = pd.DatetimeIndex(dates, name="date")
    return indexed


def _validate_investor_sentiment(
    summary, master_path, report_date, errors, master: pd.DataFrame | None = None
):
    """Recompute the three on-chain Investor Sentiment values from the master file."""
    try:
        if master is not None:
            needed = ["nupl", "supply_in_profit", "supply", "power_law_price_multiple"]
            source = master[needed].loc[:report_date]
        else:
            source = pd.read_csv(
                master_path,
                usecols=["date", "nupl", "supply_in_profit", "supply", "power_law_price_multiple"],
                parse_dates=["date"],
            ).set_index("date").loc[:report_date]
        latest = source.iloc[-1]
        expected = {
            "Bitcoin Supply in Profit (%)": latest["supply_in_profit"] / latest["supply"] * 100,
            "Bitcoin Market Sentiment": _nupl_sentiment(source, report_date),
            "Bitcoin Valuation": _power_law_valuation(latest["power_law_price_multiple"]),
        }
        rows = summary.set_index("Metric")
        for metric, value in expected.items():
            if metric not in rows.index:
                raise ValueError(f"missing {metric!r}")
            is_label = isinstance(value, str)
            observed = rows.loc[metric, "Label" if is_label else "Value"]
            matches = (
                str(observed) == value if is_label
                else np.isclose(float(observed), value, rtol=1e-9)
            )
            if not matches:
                raise ValueError(f"{metric!r} is {observed!r}, expected {value!r}")
    except (ValueError, KeyError, RuntimeError, IndexError) as exc:
        errors.append(f"summary_table.csv: investor sentiment does not match its source ({exc})")


PERFORMANCE_VALUE_COLUMNS = [
    "Price", "7 Day Return (%)", "30 Day Return (%)", "90 Day Return (%)",
    "WTD Return (%)", "MTD Return (%)", "YTD Return (%)",
]


def _validate_performance_rows(frames, errors):
    """Require every configured asset once, in its category, with a price and returns.

    A market-data outage leaves blank rows rather than stale ones; this stops them publishing.
    """
    table = frames.get("performance_table.csv")
    if table is None or not {"Category", "Asset"}.issubset(table.columns):
        return
    expected = [
        (category, label)
        for category, assets in PERFORMANCE_GROUPS.items()
        for label, _ in assets
    ]
    if list(zip(table["Category"], table["Asset"])) != expected:
        errors.append("performance_table.csv: rows do not match the configured assets and categories")
        return
    absent = [column for column in ["Price", *PERFORMANCE_RETURN_FIELDS] if column not in table.columns]
    if absent:
        errors.append(f"performance_table.csv: missing columns {absent}")
        return
    values = table[PERFORMANCE_VALUE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    blank = table.loc[values.isna().any(axis=1), "Asset"].tolist()
    if blank:
        errors.append(
            "performance_table.csv: missing price or returns for " + ", ".join(blank)
        )
    # A newer asset can legitimately lack a 1/2/4-year baseline; nonnumeric values cannot.
    historical = table[["365 Day Return (%)", "2 Year Return (%)", "4 Year Return (%)"]]
    invalid = historical.notna() & historical.apply(pd.to_numeric, errors="coerce").isna()
    if invalid.any().any():
        errors.append("performance_table.csv: invalid long-horizon returns")


def _validate_review_contracts(
    frames, output_dir, report_date, errors, master: pd.DataFrame | None = None
):
    """Recheck OHLC candles, the investor-sentiment rows and the fundamentals table against source data."""
    summary = frames.get("report_ohlc_summary.csv")
    if summary is not None:
        try:
            for prefix in ("daily", "week_to_date"):
                candles = summary[[f"{prefix}_{c}" for c in ("open", "high", "low", "close")]].copy()
                candles.columns = ["Open", "High", "Low", "Close"]
                validate_candles(candles, f"report_ohlc_summary.csv {prefix}")
            row = summary.iloc[0]
            if (pd.Timestamp(row["week_start"]) != report_date - pd.Timedelta(days=report_date.weekday())
                    or float(row["week_to_date_days"]) != report_date.weekday() + 1
                    or float(row["week_to_date_close"]) != float(row["daily_close"])
                    or float(row["week_to_date_high"]) < float(row["daily_high"])
                    or float(row["week_to_date_low"]) > float(row["daily_low"])):
                raise ValueError("report_ohlc_summary.csv: inconsistent week-to-date candle")
        except (ValueError, KeyError, IndexError) as exc:
            errors.append(f"report_ohlc_summary.csv: {exc}")
    master_path = output_dir / "master_metrics_data.csv.gz"
    has_master = master is not None or master_path.is_file()
    summary = frames.get("summary_table.csv")
    if summary is not None and has_master:
        _validate_investor_sentiment(summary, master_path, report_date, errors, master=master)
    fundamentals = frames.get("fundamentals_table.csv")
    if fundamentals is not None and has_master:
        try:
            columns = list(dict.fromkeys(["date"] + [item[0] for group in FUNDAMENTALS_TEMPLATE.values() for item in group.values()]))
            if master is not None:
                source = master[[c for c in columns if c != "date"]]
            else:
                source = pd.read_csv(master_path, usecols=columns, parse_dates=["date"]).set_index("date")
            expected = create_fundamentals_table(source, FUNDAMENTALS_TEMPLATE, report_date)
            change = "7 Day Change (%)"
            # Published values carry 10 significant digits (publication.py).
            if not np.allclose(pd.to_numeric(fundamentals[change], errors="coerce"),
                               expected[change], rtol=1e-9, atol=1e-9, equal_nan=True):
                raise ValueError("7 Day Change (%) differs from source")
            fundamentals = fundamentals.drop(columns=[change])
            expected = expected.drop(columns=[change])
            pd.testing.assert_frame_equal(
                fundamentals.fillna("").astype(str).reset_index(drop=True),
                expected.fillna("").astype(str).reset_index(drop=True), check_dtype=False)
        except (ValueError, KeyError, AssertionError) as exc:
            errors.append(f"fundamentals_table.csv: does not match report-date source values ({str(exc)[:180]})")


MAX_STOCK_MARKET_CAP_USD = 15e12
MAX_STOCK_DAILY_JUMP_RATIO = 2.0


def _validate_relative_value_comparison(frames: dict[str, pd.DataFrame], errors: list[str]) -> None:
    """Require positive sizes, except explicitly unavailable stocks missing both measurements."""
    table = frames.get("relative_value_comparison.csv")
    required = {"Asset", "Market Cap (USD)", "BTC Price at Market Cap"}
    if table is None or not required.issubset(table.columns):
        return
    caps = pd.to_numeric(table["Market Cap (USD)"], errors="coerce")
    prices = pd.to_numeric(table["BTC Price at Market Cap"], errors="coerce")
    bad_cap = ~(np.isfinite(caps) & caps.gt(0))
    bad_price = ~(np.isfinite(prices) & prices.gt(0))
    bad_mask = bad_cap | bad_price
    if "Coverage" in table:
        stocks = {a["name"] for a in asset_valuation_definitions() if a.get("market_cap", "").endswith("_market_cap")}
        absent = table["Coverage"].eq("unavailable")
        valid_absence = (absent & table.Asset.isin(stocks)
                         & table["Market Cap (USD)"].isna() & table["BTC Price at Market Cap"].isna())
        bad_mask = (bad_mask | absent) & ~valid_absence
    if bad_mask.any():
        assets = table.loc[bad_mask, "Asset"].astype(str).tolist()
        errors.append(
            "relative_value_comparison.csv: missing or non-positive market cap / BTC price for "
            + ", ".join(assets)
        )


def _validate_stock_market_caps(master: pd.DataFrame | None, errors: list[str]) -> None:
    """Guard against split-adjustment bugs (>200% single-day jump or >$15T cap)."""
    if master is None or master.empty:
        return
    for ticker in STOCK_TICKERS:
        col = f"{ticker}_market_cap"
        if col not in master.columns:
            continue
        series = pd.to_numeric(master[col], errors="coerce")
        finite = series[np.isfinite(series)]
        if finite.empty:
            continue
        max_cap = float(finite.max())
        if max_cap > MAX_STOCK_MARKET_CAP_USD:
            max_date = finite.idxmax()
            date_str = max_date.date() if hasattr(max_date, "date") else max_date
            errors.append(
                f"master_metrics_data.csv.gz: {col} exceeds $15T cap guard "
                f"(${max_cap / 1e12:.2f}T on {date_str})"
            )
        positive = series.where(series > 0)
        jumps = positive.pct_change(fill_method=None)
        if jumps.notna().any() and float(jumps.max()) > MAX_STOCK_DAILY_JUMP_RATIO:
            jump_date = jumps.idxmax()
            date_str = jump_date.date() if hasattr(jump_date, "date") else jump_date
            errors.append(
                f"master_metrics_data.csv.gz: {col} has >200% single-day jump "
                f"({float(jumps.max()) * 100:.1f}% on {date_str})"
            )


def validate_outputs(
    output_dir: str | Path,
    expected_report_date,
    rules: dict[str, RowBounds] | None = None,
    require_release_manifest: bool = False,
) -> list[str]:
    """Return validation errors for generated outputs; an empty list means success."""
    output_dir = Path(output_dir)
    expected_report_date = pd.to_datetime(expected_report_date).normalize()
    if rules is None:
        if require_release_manifest:
            missing = [name for name in (*CANDLE_FILES, *ETF_FILES) if not (output_dir / name).is_file()]
            if missing:
                errors = ["Required release inputs missing: " + ", ".join(missing)]
                return errors
        rules = dict(OUTPUT_RULES)
        rules.update({name: bounds for name, bounds in ETF_RULES.items() if (output_dir / name).is_file()})
    errors: list[str] = []
    retained_frames: dict[str, pd.DataFrame] = {}

    for filename, bounds in rules.items():
        path = output_dir / filename
        if not path.is_file():
            errors.append(f"{filename}: required output is missing")
            continue
        try:
            row_count, columns, empty_columns, contains_infinity, frame = _scan_csv(
                path, filename in RETAINED_OUTPUTS
            )
        except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            errors.append(f"{filename}: cannot parse CSV ({exc})")
            continue

        if row_count < bounds.minimum:
            errors.append(
                f"{filename}: {row_count} rows is below minimum {bounds.minimum}"
            )
        if bounds.maximum is not None and row_count > bounds.maximum:
            errors.append(
                f"{filename}: {row_count} rows exceeds maximum {bounds.maximum}"
            )

        missing_columns = REQUIRED_COLUMNS.get(filename, set()) - columns
        if missing_columns:
            errors.append(f"{filename}: missing columns {sorted(missing_columns)}")
        if contains_infinity:
            errors.append(f"{filename}: contains positive or negative infinity")
        if filename in NO_EMPTY_COLUMN_OUTPUTS and empty_columns:
            errors.append(f"{filename}: columns with no values {sorted(empty_columns)}")
        if frame is not None:
            retained_frames[filename] = frame

    raw_master = retained_frames.get("master_metrics_data.csv.gz")
    master = _prepare_master_frame(raw_master)
    if master is None and (output_dir / "master_metrics_data.csv.gz").is_file() and (
        "master_metrics_data.csv.gz" not in rules
    ):
        try:
            raw_master = pd.read_csv(output_dir / "master_metrics_data.csv.gz", low_memory=False)
            master = _prepare_master_frame(raw_master)
        except (OSError, UnicodeError, ValueError, pd.errors.ParserError):
            master = None

    for filename, column in INDEX_CUTOFF_OUTPUTS.items():
        _validate_index_cutoff(
            output_dir,
            filename,
            column,
            expected_report_date,
            errors,
            frame=raw_master if filename == "master_metrics_data.csv.gz" else None,
        )

    _validate_outlook_levels(retained_frames, expected_report_date, errors)
    _validate_report_agreement(retained_frames, expected_report_date, errors)
    _validate_review_contracts(retained_frames, output_dir, expected_report_date, errors, master=master)
    _validate_performance_rows(retained_frames, errors)
    _validate_relative_value_comparison(retained_frames, errors)
    _validate_stock_market_caps(master, errors)
    _validate_correlation_matrix(retained_frames, expected_report_date, errors)
    _validate_relative_rank_changes(retained_frames, output_dir, expected_report_date, errors, master=master)
    _validate_annual_reference(retained_frames, errors, expected_report_date)
    _validate_etf(retained_frames, errors)
    if require_release_manifest and 'etf_totals_daily.csv' in retained_frames:
        totals = retained_frames['etf_totals_daily.csv']
        expected = expected_report_date if is_us_trading_day(expected_report_date) else previous_us_trading_day(expected_report_date)
        if totals.empty or 'date' not in totals or pd.to_datetime(totals.date.iloc[-1], errors='coerce') != expected:
            # The collector can reuse hash-verified prior observations during an outage.
            # Require the exact old cutoff and explicit health flag, never an unmarked truncation.
            health_path = output_dir / "etf_health.json"
            try:
                health = json.loads(health_path.read_text())
            except (OSError, ValueError):
                health = {}
            end = (pd.to_datetime(totals.date.iloc[-1], errors="coerce")
                   if not totals.empty and "date" in totals else pd.NaT)
            if (not isinstance(health, dict) or health.get("status") != "reused" or pd.isna(end)
                    or end > expected or health.get("data_through") != str(end.date())
                    or health.get("report_date") != str(expected_report_date.date())):
                errors.append(f"ETF history must end at the expected session {expected.date()}")

    if any((output_dir / name).exists() for name in CANDLE_FILES):
        try:
            candle_master = (
                master
                if master is not None
                else pd.read_csv(output_dir / "master_metrics_data.csv.gz", index_col=0, parse_dates=True, low_memory=False)
            )
            validate_candle_exports(output_dir, candle_master, expected_report_date)
        except (ValueError, RuntimeError, KeyError, OSError, AssertionError) as exc:
            errors.append(f"Chart candle exports: {exc}")
    _validate_release_manifest(output_dir, expected_report_date, errors, require_release_manifest)
    return errors


def _validate_outlook_levels(frames, report_date, errors):
    table = frames.get("price_outlook.csv")
    if table is None or not REQUIRED_COLUMNS["price_outlook.csv"].issubset(table.columns):
        return
    try:
        assert_price_outlook_current(report_date, table)
    except RuntimeError as exc:
        errors.append(f"price_outlook.csv: {exc}")
    if not table["type"].isin(["case", "support", "resistance"]).all():
        errors.append("price_outlook.csv: unknown level type")
    technical = table.loc[table["type"].isin(["support", "resistance"]), "start_date"]
    dates = pd.to_datetime(technical, format="%Y-%m-%d", errors="coerce")
    if (dates.isna() | dates.gt(report_date) |
            technical.fillna("").ne(dates.dt.strftime("%Y-%m-%d"))).any():
        errors.append("price_outlook.csv: technical levels need valid ISO start dates on or before the report date")


def _validate_relative_rank_changes(
    frames, output_dir, report_date, errors, master: pd.DataFrame | None = None
):
    """Recompute all ranks and availability from the published master series."""
    table = frames.get(RELATIVE_RANK_FILE)
    if table is None or not set(RELATIVE_RANK_COLUMNS).issubset(table.columns):
        return
    try:
        columns = {"date"} | {
            asset["market_cap"] for asset in asset_valuation_definitions()
            if "market_cap" in asset
        }
        if master is not None:
            present = [c for c in columns if c != "date" and c in master.columns]
            source = master[present]
        else:
            source = pd.read_csv(
                output_dir / "master_metrics_data.csv.gz", usecols=lambda c: c in columns,
                parse_dates=["date"], low_memory=False,
            ).set_index("date")
        expected = create_relative_value_rank_changes(source, report_date)
        actual = table.copy()
        for column in ("Current Rank", "Previous Rank", "Change"):
            actual[column] = pd.to_numeric(actual[column], errors="raise").astype("Int64")
        keys = ["Timeframe", "Asset"]
        pd.testing.assert_frame_equal(
            actual.set_index(keys).sort_index(), expected.set_index(keys).sort_index(),
            check_dtype=False, check_exact=True,
        )
    except (OSError, ValueError, KeyError, TypeError, AssertionError) as exc:
        errors.append(f"{RELATIVE_RANK_FILE}: rank comparisons do not match their source ({exc})")


def _validate_correlation_matrix(frames, report_date, errors):
    name = "correlation_matrix.csv"
    table = frames.get(name)
    if table is None or not REQUIRED_COLUMNS[name].issubset(table.columns):
        return
    periods = pd.to_numeric(table["Window Days"], errors="coerce")
    if (len(table) != len(CORRELATION_ASSETS) * len(CORRELATION_MATRIX_PERIODS)
            or not periods.isin(CORRELATION_MATRIX_PERIODS).all() or set(periods) != set(CORRELATION_MATRIX_PERIODS)):
        errors.append(f"{name}: expected {len(CORRELATION_ASSETS)} assets for each 30/90/365-day window")
        return
    for period in CORRELATION_MATRIX_PERIODS:
        _validate_correlation_window(table.loc[periods.eq(period)], frames, report_date, period, errors)


def _validate_correlation_window(table, frames, report_date, period, errors):
    name = f"correlation_matrix.csv ({period} days)"
    tickers = [ticker for _, _, ticker, _ in CORRELATION_ASSETS]
    if list(table["Ticker"]) != tickers or set(table.columns) != REQUIRED_COLUMNS["correlation_matrix.csv"]:
        errors.append(f"{name}: expected one row per asset in group order")
        return
    if not table["Report Date"].eq(str(pd.Timestamp(report_date).date())).all() or not pd.to_numeric(
        table["Window Days"], errors="coerce"
    ).eq(period).all():
        errors.append(f"{name}: expected report-date {period}-day window")
    if list(table["Category"]) != [category for category, _, _, _ in CORRELATION_ASSETS]:
        errors.append(f"{name}: invalid asset groups")
    if list(table["Asset"]) != [asset for _, asset, _, _ in CORRELATION_ASSETS]:
        errors.append(f"{name}: invalid asset labels")
    original = table[tickers]
    numeric = original.apply(pd.to_numeric, errors="coerce")
    values = numeric.to_numpy(dtype=float)
    if (original.notna() & numeric.isna()).any().any() or np.isinf(values).any():
        errors.append(f"{name}: invalid correlation number")
    if np.any(np.abs(values) > 1):
        errors.append(f"{name}: correlation outside [-1, 1]")
    if not np.allclose(values, values.T, rtol=0, atol=1e-8, equal_nan=True):
        errors.append(f"{name}: matrix must be symmetric")
    diagonal = np.diag(values)
    if np.any(~np.isnan(diagonal) & (np.abs(diagonal - 1) > 1e-8)):
        errors.append(f"{name}: invalid diagonal")
    performance = frames.get("performance_table.csv")
    if period == 90 and performance is not None and "90 Day BTC Correlation" in performance:
        for i, (_, asset, _, _) in enumerate(CORRELATION_ASSETS):
            row = performance.loc[performance["Asset"].eq(asset), "90 Day BTC Correlation"]
            if len(row) == 1 and not np.isclose(values[i, 0], row.iloc[0], rtol=0, atol=1e-6, equal_nan=True):
                errors.append(f"{name}: {asset} Bitcoin correlation differs from performance table")


def _validate_annual_reference(frames, errors, report_date=None):
    """Every annual series is present, once per year."""
    table = frames.get(ANNUAL_REFERENCE_FILE)
    if table is None or "series" not in table or "year" not in table:
        return
    year = pd.to_numeric(table.year, errors="coerce")
    if (year.isna().any() or (year % 1 != 0).any() or year.lt(1).any()
            or (report_date is not None and year.gt(report_date.year).any())):
        errors.append(f"{ANNUAL_REFERENCE_FILE}: invalid or future observation year")
    if "value" in table:
        value = pd.to_numeric(table.value, errors="coerce")
        if not (np.isfinite(value) & value.gt(0)).all():
            errors.append(f"{ANNUAL_REFERENCE_FILE}: invalid annual value")
    missing = sorted(set(ANNUAL_SERIES) - set(table["series"]))
    if missing:
        errors.append(f"{ANNUAL_REFERENCE_FILE}: missing series {missing}")
    if table.duplicated(["series", "year"]).any():
        errors.append(f"{ANNUAL_REFERENCE_FILE}: a series repeats a year")


def _validate_etf(frames, errors):
    """Holdings are non-negative, each fund appears once a day, totals equal the funds' sum,
    residual other_change_btc stays bounded, and aggregate flows require >=80% AUM coverage."""
    daily, totals = frames.get("etf_daily.csv"), frames.get("etf_totals_daily.csv")
    if daily is None or totals is None:
        return
    if daily.duplicated(["fund", "date"]).any():
        errors.append("etf_daily.csv: a fund repeats a date")
        return
    if totals.date.duplicated().any():
        errors.append("etf_totals_daily.csv: duplicate trading date")
        return
    # Validate the legacy release too during rollout. New releases also carry
    # independent per-fund flow provenance and daily basket counts.
    if "flow_source" in daily or "flow_status" in totals:
        errors.extend(verify_series(daily, totals, frames.get("etf_quarterly.csv")))
    held = pd.to_numeric(daily["btc_held"], errors="coerce")
    if held.lt(0).any():
        errors.append("etf_daily.csv: negative holdings")
    summed = daily.groupby("date")["btc_held"].sum()
    published = totals.set_index("date")["total_btc"]
    if not np.allclose(summed.reindex(published.index), published, rtol=1e-6):
        errors.append("etf_totals_daily.csv: totals disagree with the funds in etf_daily.csv")

    if "other_change_btc" in daily.columns:
        other = pd.to_numeric(daily["other_change_btc"], errors="coerce").abs()
        # Exclude historical rebuilt launch rows and the 2024-07-30 GBTC Mini Trust spin-off.
        is_spinoff = daily["fund"].eq("GBTC") & daily["date"].astype(str).eq("2024-07-30")
        is_rebuilt = daily["btc_source"].astype(str).eq("rebuilt")
        tolerance = np.maximum(250.0, held.fillna(0.0) * 0.0025)
        bad_other = (~is_spinoff) & (~is_rebuilt) & other.gt(tolerance)
        if bad_other.any():
            worst = daily.loc[bad_other].assign(_abs=other[bad_other]).nlargest(3, "_abs")
            samples = ", ".join(
                f"{row.fund} {row.date} ({row.other_change_btc:+.1f} BTC)"
                for row in worst.itertuples()
            )
            errors.append(f"etf_daily.csv: excessive |other_change_btc| residual ({samples})")

    if "btc_source" in daily.columns and not totals.empty:
        pub_btc = held.where(~daily["btc_source"].isin(["carried forward", "exact + unknown flow"]), 0.0)
        coverage = (
            pub_btc.groupby(daily["date"]).sum().reindex(published.index)
            / published.where(published > 0)
        )
        if "total_flow_btc" in totals.columns:
            has_flow = pd.to_numeric(totals.set_index("date")["total_flow_btc"], errors="coerce").notna()
            under_covered_flows = has_flow & coverage.lt(MIN_AUM_COVERAGE_FOR_FLOWS - 1e-9)
            if under_covered_flows.any():
                bad_dates = [str(d) for d in coverage.index[under_covered_flows][-5:]]
                errors.append(
                    f"etf_totals_daily.csv: daily aggregate flows published below "
                    f"{MIN_AUM_COVERAGE_FOR_FLOWS:.0%} AUM coverage on {bad_dates}"
                )
        trailing = coverage.tail(5)
        if not trailing.empty and not trailing.ge(MIN_AUM_COVERAGE_FOR_FLOWS - 1e-9).any():
            errors.append(
                f"etf_daily.csv: trailing {len(trailing)} trading days all below "
                f"{MIN_AUM_COVERAGE_FOR_FLOWS:.0%} AUM coverage"
            )


# Fitted coefficients published in the manifest instead of as constant columns.
MODEL_PARAMETERS = ("power_law_exponent", "power_law_scale", "metcalfe_scale")


def _validate_release_manifest(output_dir, expected_report_date, errors, required=False):
    """Require the manifest to match the report date and to list and hash exactly the generated files."""
    path = Path(output_dir) / "release_manifest.json"
    if not path.is_file():
        if required:
            errors.append("release_manifest.json: required release contract is missing")
        return
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        errors.append(f"release_manifest.json: cannot parse manifest ({exc})")
        return
    if manifest.get("schema_version") != 1:
        errors.append("release_manifest.json: unsupported schema_version")
    if manifest.get("release_id") != str(expected_report_date.date()):
        errors.append("release_manifest.json: release_id does not match report date")
    if manifest.get("report_date") != str(expected_report_date.date()):
        errors.append("release_manifest.json: report_date does not match report date")
    parameters = manifest.get("model_parameters")
    if required and (
        not isinstance(parameters, dict)
        or set(parameters) != set(MODEL_PARAMETERS)
        or not all(isinstance(v, (int, float)) and np.isfinite(v) for v in parameters.values())
    ):
        errors.append("release_manifest.json: model_parameters are missing or invalid")
    files = manifest.get("files")
    expected_files = {name for name in OUTPUT_RULES}
    # Candle files are required whenever the release contains any of them.
    if any((Path(output_dir) / name).exists() for name in CANDLE_FILES) or (
        isinstance(files, dict) and any(name in files for name in CANDLE_FILES)
    ):
        expected_files.update(CANDLE_FILES)
    # The ETF files are listed whenever the release has them.
    if any((Path(output_dir) / name).exists() for name in ETF_FILES) or (
        isinstance(files, dict) and any(name in files for name in ETF_FILES)
    ):
        expected_files.update(ETF_FILES)
        if (Path(output_dir) / DISCLOSURES_FILE).is_file():
            expected_files.add(DISCLOSURES_FILE)
    if not isinstance(files, dict) or set(files) != expected_files:
        errors.append("release_manifest.json: file inventory does not match generated outputs")
        return
    if "revision" in manifest:
        try:
            if release_revision(manifest) != manifest["revision"]:
                errors.append("release_manifest.json: revision does not match content")
        except (TypeError, KeyError, ValueError):
            errors.append("release_manifest.json: invalid revision inputs")
    for name in expected_files:
        record = files[name]
        target = Path(output_dir) / name
        expected_hash = record.get("sha256") if isinstance(record, dict) else None
        expected_size = record.get("size_bytes") if isinstance(record, dict) else None
        if not isinstance(expected_hash, str) or not target.is_file():
            errors.append(f"release_manifest.json: invalid file record for {name}")
            continue
        if hashlib.sha256(target.read_bytes()).hexdigest() != expected_hash:
            errors.append(f"release_manifest.json: hash mismatch for {name}")
        if expected_size != target.stat().st_size:
            errors.append(f"release_manifest.json: size mismatch for {name}")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command-line options: output directory and an optional explicit report date."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="csv", help="Generated CSV directory")
    parser.add_argument(
        "--report-date",
        help="Expected YYYY-MM-DD cutoff (defaults to the release manifest's report_date)",
    )
    return parser.parse_args(argv)


# Lets a run that crosses UTC midnight validate, while an old leftover manifest does not.
MANIFEST_MAX_LAG_DAYS = 1


def _manifest_report_date(output_dir: str | Path, clock_report_date) -> tuple[str | None, str | None]:
    """Return (report_date, error) from the manifest main.py wrote.

    main.py fixes the report date when it starts, so the clock may already be a day ahead.
    """
    path = Path(output_dir) / "release_manifest.json"
    try:
        report_date = json.loads(path.read_text(encoding="utf-8"))["report_date"]
        manifest_date = pd.to_datetime(report_date).normalize()
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        return None, f"release_manifest.json: cannot read report_date ({exc})"
    lag_days = (pd.to_datetime(clock_report_date).normalize() - manifest_date).days
    if not 0 <= lag_days <= MANIFEST_MAX_LAG_DAYS:
        return None, (
            f"release_manifest.json: report_date {manifest_date.date()} is not a current "
            f"release (clock report date {pd.to_datetime(clock_report_date).date()})"
        )
    return str(manifest_date.date()), None


def main(argv: list[str] | None = None) -> int:
    """Validate a release from the command line; exit 1 with the list of errors on failure."""
    args = _parse_args(argv)
    if args.report_date:
        expected_report_date = args.report_date
    else:
        expected_report_date, error = _manifest_report_date(
            args.output_dir, CLOCK_REPORT_DATE
        )
        if error:
            print("Output validation failed:", file=sys.stderr)
            print(f"- {error}", file=sys.stderr)
            return 1

    errors = validate_outputs(args.output_dir, expected_report_date, require_release_manifest=True)
    if errors:
        print("Output validation failed:", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        return 1

    print(
        f"Validated {len(OUTPUT_RULES)} outputs for "
        f"{pd.to_datetime(expected_report_date).date()}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
