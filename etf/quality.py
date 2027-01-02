"""Trading universe and provenance of the US spot Bitcoin fund series."""
import numpy as np
import pandas as pd

from . import funds

# The MSBT seed NAV on April 7 is not an exchange session for that fund.
FIRST_TRADE = {"BTC": pd.Timestamp("2024-07-31"), "MSBT": pd.Timestamp("2026-04-08")}
LAUNCH = pd.Timestamp("2024-01-11")
FLOW_SOURCES = frozenset({"shares", "holdings", "estimated", "provisional", "unavailable"})


def eligible(fund: str, day) -> bool:
    return fund in funds.CURRENT and pd.Timestamp(day) >= FIRST_TRADE.get(fund, LAUNCH)


def expected_counts(index):
    dates = pd.DatetimeIndex(index)
    return sum((dates >= FIRST_TRADE.get(fund, LAUNCH)).astype(int) for fund in funds.CURRENT)


def session_totals(daily: pd.DataFrame) -> pd.DataFrame:
    """An incomplete basket does not have a net flow. An observed zero is valid."""
    if daily.duplicated(["date", "fund"]).any():
        raise ValueError("duplicate ETF date and fund")
    if not all(eligible(f, d) for f, d in zip(daily.fund, daily.date)):
        raise ValueError("unexpected ETF or date before trading launch")
    valid = (daily.flow_source.isin(FLOW_SOURCES - {"unavailable"})
             & np.isfinite(daily.flow_btc) & np.isfinite(daily.flow_usd))
    totals = daily.assign(
        known=valid, provisional=daily.flow_source.eq("provisional"),
        estimated=daily.flow_source.isin(["estimated", "holdings"]),
    ).groupby("date").agg(
        total_btc=("btc_held", "sum"), total_flow_btc=("flow_btc", "sum"),
        total_flow_usd=("flow_usd", "sum"), total_net_assets_usd=("net_assets_usd", "sum"),
        funds=("fund", "size"), flow_funds=("known", "sum"),
        estimated=("estimated", "any"), provisional=("provisional", "any"))
    totals["expected_funds"] = expected_counts(totals.index)
    incomplete = totals.flow_funds.ne(totals.expected_funds)
    totals["flow_status"] = np.select(
        [incomplete, totals.pop("provisional"), totals.pop("estimated")],
        ["incomplete", "provisional", "estimated"], default="complete")
    totals["incomplete_sessions"] = incomplete.cumsum()
    totals.loc[incomplete, ["total_flow_btc", "total_flow_usd"]] = np.nan
    for unit in ("btc", "usd"):
        # cumsum skips gaps internally, leaving the missing session itself blank.
        totals["cumulative_flow_" + unit] = totals["total_flow_" + unit].cumsum()
    return totals


def verify_series(daily: pd.DataFrame, totals: pd.DataFrame, quarterly=None) -> list[str]:
    """Independent checks after CSV serialization, with tolerances for ten significant digits."""
    from .common import is_us_trading_day
    from .build import _running_average_cost_basis

    errors = []
    columns = {"date", "fund", "btc_held", "btc_source", "net_assets_usd", "market_share_pct",
               "flow_usd", "flow_btc", "price_usd", "other_change_btc", "flow_source"}
    required = {"date", "funds", "expected_funds", "flow_funds", "flow_status", "incomplete_sessions",
                "total_btc", "total_net_assets_usd", "flow_weighted_entry_price",
                "total_flow_btc", "total_flow_usd", "cumulative_flow_btc", "cumulative_flow_usd"}
    if not columns.issubset(daily) or not required.issubset(totals) or daily.empty or totals.empty:
        return ["ETF quality columns missing or tables empty"]
    actual = totals.set_index("date")
    dates = pd.DatetimeIndex(actual.index)
    days = pd.date_range(dates.min(), dates.max(), freq="B")
    if not dates.equals(days[days.map(is_us_trading_day)]):
        errors.append("ETF duplicate, skipped or closed market date")
    if not actual.index.equals(pd.Index(sorted(daily.date.unique()))):
        return errors + ["ETF session dates differ across tables"]
    if daily.duplicated(["date", "fund"]).any() or not all(
        eligible(f, d) for f, d in zip(daily.fund, daily.date)
    ):
        return errors + ["ETF basket has a duplicate, unexpected or pre-launch member"]
    if not daily.flow_source.isin(FLOW_SOURCES).all():
        errors.append("ETF flow provenance missing or unknown")
    for key in ("btc_held", "price_usd", "net_assets_usd", "market_share_pct"):
        x = daily[key]
        if not np.isfinite(x).all() or (x < 0).any() or (key == "price_usd" and (x == 0).any()):
            errors.append(f"ETF invalid {key}")
    missing = daily.flow_source.eq("unavailable")
    carried = daily.btc_source.isin(["carried forward", "exact + unknown flow"])
    if (carried & ~missing).any() or any(
        not daily[col].isna().equals(missing) for col in ("flow_usd", "flow_btc")
    ):
        errors.append("ETF unknown flows must be blank in both units")
    if (np.sign(daily.flow_usd[~missing]) != np.sign(daily.flow_btc[~missing])).any():
        errors.append("ETF fund BTC and USD flow direction mismatch")
    order = daily.sort_values(["fund", "date"])
    delta = order.groupby("fund").btc_held.diff()
    valid = delta.notna() & order.flow_btc.notna()
    if not np.allclose(delta[valid], (order.flow_btc + order.other_change_btc)[valid], atol=0.00025, rtol=1e-8):
        errors.append("ETF holdings do not reconcile to flow and other change")
    shares = 100 * daily.btc_held / daily.groupby("date").btc_held.transform("sum")
    if not np.allclose(daily.market_share_pct, shares, atol=1e-6):
        errors.append("ETF market shares do not reconcile to holdings")
    grouped = daily.groupby("date")
    counts = grouped.fund.size()
    expected = expected_counts(counts.index)
    known = (~missing).groupby(daily.date).sum()
    partial = known.ne(expected)
    if not counts.eq(expected).all():
        errors.append("ETF missing or unexpected active fund")
    status = np.select([partial, daily.flow_source.eq("provisional").groupby(daily.date).any(),
                        daily.flow_source.isin(["estimated", "holdings"]).groupby(daily.date).any()],
                       ["incomplete", "provisional", "estimated"], default="complete")
    for key, values in (("funds", counts), ("expected_funds", expected), ("flow_funds", known),
                        ("flow_status", status), ("incomplete_sessions", partial.cumsum())):
        if not np.array_equal(actual[key], values):
            errors.append(f"ETF {key} disagrees with fund coverage")
    def check(key, values, tolerance):
        if not np.allclose(actual[key], values, atol=tolerance, rtol=2e-9, equal_nan=True):
            errors.append(f"ETF {key} does not reconcile")
    check("total_btc", grouped.btc_held.sum(), 0.0002)
    check("total_net_assets_usd", grouped.net_assets_usd.sum(), 3)
    for unit, tolerance in (("usd", 1.0), ("btc", 0.0001)):
        flows = grouped["flow_" + unit].sum().mask(partial)
        check("total_flow_" + unit, flows, tolerance)
        check("cumulative_flow_" + unit, flows.cumsum(), tolerance * 10)
    check("flow_weighted_entry_price", _running_average_cost_basis(actual.total_flow_btc, actual.total_flow_usd), .01)
    if quarterly is not None:
        errors.extend(_verify_quarters(quarterly))
        if "filed_net_usd" in quarterly:
            errors.extend(_verify_capital(quarterly, daily))
    return errors


def _verify_quarters(frame):
    from .common import is_us_trading_day, previous_us_trading_day
    if not {"fund", "quarter_end", "trade_date", "cost_usd", "fair_value_usd", "btc",
            "cost_per_btc", "unrealized_gain_usd", "funds_with_cost"}.issubset(frame):
        return ["ETF quarterly columns missing"]
    errors = []
    if frame.duplicated(["fund", "quarter_end"]).any() or not pd.to_datetime(frame.quarter_end).dt.is_quarter_end.all():
        errors.append("ETF duplicate or invalid quarter")
    expected = pd.to_datetime(frame.quarter_end).map(
        lambda d: d if is_us_trading_day(d) else previous_us_trading_day(d))
    if not expected.eq(pd.to_datetime(frame.trade_date)).all():
        errors.append("ETF quarter mapped to the wrong trading day")
    costed = frame.dropna(subset=["cost_usd"])
    if not np.allclose(costed.cost_per_btc, costed.cost_usd / costed.btc, atol=0.01, rtol=1e-8):
        errors.append("ETF quarterly cost per coin mismatch")
    if not np.allclose(costed.unrealized_gain_usd, costed.fair_value_usd - costed.cost_usd, atol=15, rtol=1e-8):
        errors.append("ETF unrealized value mismatch")
    by_q = costed[costed.fund != "ALL"].groupby("quarter_end")
    all_rows = frame[frame.fund == "ALL"].set_index("quarter_end").sort_index()
    if not by_q.size().index.equals(all_rows.index) or not np.array_equal(by_q.size(), all_rows.funds_with_cost):
        errors.append("ETF quarterly cost coverage mismatch")
    else:
        for name in ("btc", "fair_value_usd", "cost_usd"):
            if not np.allclose(by_q[name].sum(), all_rows[name], rtol=1e-8):
                errors.append(f"ETF quarterly covered {name} does not reconcile")
    return errors

def _verify_capital(frame, daily):
    """Independently total dated flows and check accounting columns at public precision."""
    from .capital import CAPITAL_COLUMNS, CONTROLLED, EXEMPT
    from .common import is_us_trading_day
    if not set(CAPITAL_COLUMNS).issubset(frame):
        return ["ETF capital reconciliation columns missing"]
    active = frame.loc[frame[CAPITAL_COLUMNS].notna().any(axis=1)]
    dates = pd.to_datetime(daily.date)
    for row in active.itertuples():
        end = pd.Timestamp(row.quarter_end)
        key = (row.fund, str(end.date()))
        if (row.fund not in CONTROLLED or not np.isfinite([row.issued_usd, row.redeemed_usd]).all()
                or min(row.issued_usd, row.redeemed_usd) < 0
                or row.exempt_net_usd != EXEMPT.get(key, 0)
                or not np.isclose(row.filed_net_usd, row.issued_usd - row.redeemed_usd, atol=2, rtol=1e-9)
                or not np.isclose(row.comparable_net_usd, row.filed_net_usd - row.exempt_net_usd,
                                  atol=2, rtol=1e-9)):
            return [f"ETF invalid filed capital for {key}"]
        start = max(end.to_period("Q").start_time, LAUNCH)
        days = pd.date_range(start, end, freq="B")
        flows = daily.loc[daily.fund.eq(row.fund) & dates.between(start, end), "flow_usd"]
        value = flows.sum(min_count=sum(days.map(is_us_trading_day)))
        if not np.allclose([row.daily_net_usd, row.daily_minus_comparable_usd],
                           [value, value - row.comparable_net_usd], equal_nan=True, atol=3, rtol=1e-9):
            return [f"ETF quarterly daily flows do not reconcile for {key}"]
    return []
