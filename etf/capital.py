"""Independent creation/redemption checks for the historical CoinShares reconstruction."""
from datetime import date
from math import isfinite

import numpy as np
import pandas as pd

from publication import format_float

from .common import is_us_trading_day, previous_us_trading_day


def brrr_capital(facts):
    """BRRR Note 5, USD value of shares issued less repurchased, by accounting quarter.

    One accession must supply both legs. Reject conflicts between original and
    comparative filings. For Q4 subtract nine months from the same year's total.
    These tags and sign convention have only been verified for CoinShares.
    """
    def amounts(tag):
        seen = {}
        for row in facts.get(tag, {}).get("units", {}).get("USD", []):
            if row.get("form") not in {"10-Q", "10-K", "10-Q/A", "10-K/A"} or not row.get("accn"):
                continue
            try:
                start, end = date.fromisoformat(row["start"]), date.fromisoformat(row["end"])
                value = float(row["val"])
            except (KeyError, ValueError, TypeError, OverflowError):
                continue
            if start.year == end.year and start <= end and isfinite(value) and value >= 0:
                seen.setdefault((start, end), set()).add((row["accn"], value))
        return seen

    issued = amounts("StockIssuedDuringPeriodValueNewIssues")
    redeemed = amounts("StockRepurchasedDuringPeriodValue")
    pairs = {}
    for key in issued.keys() & redeemed.keys():
        if (len({v for _, v in issued[key]}) != 1 or len({v for _, v in redeemed[key]}) != 1
                or not {a for a, _ in issued[key]}.intersection(a for a, _ in redeemed[key])):
            continue
        pairs[key] = (next(iter(issued[key]))[1], next(iter(redeemed[key]))[1])
    result = {}
    for end in {d for _, d in pairs if pd.Timestamp(d).is_quarter_end}:
        period = pairs.get((date(end.year, end.month - 2, 1), end))
        if end.month == 12:
            jan = date(end.year, 1, 1)
            full, nine = pairs.get((jan, end)), pairs.get((jan, date(end.year, 9, 30)))
            if full and nine:
                derived = tuple(a - b for a, b in zip(full, nine))
                if period is not None and period != derived:
                    continue
                period = derived
        if period and min(period) >= 0 and sum(period) > 0:
            result[end.isoformat()] = period
    return result


def _quarters(daily, sec):
    if not {"issued_usd", "redeemed_usd"}.issubset(sec):
        return
    filed = sec.loc[sec.fund.eq("BRRR")].dropna(subset=["issued_usd", "redeemed_usd"])
    for q in filed.itertuples():
        start = q.quarter_end.to_period("Q").start_time
        days = pd.date_range(start, q.quarter_end, freq="B")
        days = days[days.map(is_us_trading_day)]
        if not len(days) or not days.isin(daily.index).all():
            continue
        rows = daily.loc[days]
        if np.isfinite(rows[["flow_usd", "flow_btc"]]).all().all():
            yield q, rows


def repair_rebuilt_flows(daily, sec, supplemental):
    """Use dated secondary observations only where two independent controls improve.

    Run after daily provenance is resolved. Never change a snapshot, an
    observation based on shares or an already replaced provisional period.
    """
    if supplemental is None or supplemental.empty or daily.empty:
        return daily
    series = daily.set_index("date")
    for q, rows in _quarters(series, sec):
        start = previous_us_trading_day(rows.index[0])
        if start not in series.index or pd.isna(q.reported_btc) or not np.isfinite(q.reported_btc):
            continue
        # The first collected position can also be the last day of a reconstructed quarter.
        modeled = rows.btc_source.eq("rebuilt") & rows.flow_source.eq("estimated")
        if not modeled.iloc[:-1].all() or not (modeled.iloc[-1] or (
                rows.btc_source.iloc[-1] == "exact" and rows.flow_source.iloc[-1] == "holdings")):
            continue
        if rows.shares_outstanding.notna().any():
            continue
        opening = series.at[start, "btc_held"]
        prior = sec.loc[sec.fund.eq("BRRR") & sec.trade_date.eq(start), "reported_btc"].dropna()
        if len(prior) != 1 or abs(prior.iloc[0] - opening) > .01:
            continue
        net, gross = q.issued_usd - q.redeemed_usd, q.issued_usd + q.redeemed_usd
        gap = abs(rows.flow_usd.sum() - net)
        if gap <= max(2_000_000, .10 * gross):
            continue
        usd = supplemental.reindex(rows.index)
        if not np.isfinite(usd).all() or not (rows.price_usd.gt(0) & np.isfinite(rows.price_usd)).all():
            continue
        coins = usd / rows.price_usd
        usd = usd.where(modeled, rows.flow_usd)
        coins = coins.where(modeled, rows.flow_btc)
        change = q.reported_btc - prior.iloc[0]
        if (abs(usd.sum() - net) >= .5 * gap or
                abs(coins.sum() - change) >= .5 * abs(rows.flow_btc.sum() - change)):
            continue
        # Refit the balances to the unchanged endpoints. Only the residual
        # goes into other_change_btc. None of it is a dated subscription.
        residual = rows.btc_held.iloc[-1] - opening - coins.sum()
        fraction = (rows.index - start) / (rows.index[-1] - start)
        held = opening + coins.cumsum() + residual * fraction
        if (held <= 0).any() or not np.isfinite(held).all():
            continue
        update = rows.index[modeled]
        # Match the precision of the carried release before computing residuals.
        # Re-reading these observations tomorrow must not move historical totals.
        held = held.map(lambda x: float(format_float(x)))
        coins = coins.map(lambda x: float(format_float(x)))
        series.loc[update, "flow_usd"] = usd.loc[update].map(lambda x: float(format_float(x)))
        series.loc[update, "flow_btc"] = coins.loc[update]
        series.loc[update, "flow_source"] = "provisional"
        series.loc[update, "btc_held"] = held.loc[update]
        assets = held.loc[update] * rows.loc[update, "price_usd"]
        series.loc[update, "net_assets_usd"] = assets.map(lambda x: float(format_float(x)))
        series.loc[rows.index, "other_change_btc"] = series.btc_held.diff().loc[rows.index] - coins
    return series.reset_index()[daily.columns]


def capital_checks(daily, sec):
    """Show unresolved differences even if both daily vendors agree."""
    checks = {}
    fund = daily.loc[daily.fund.eq("BRRR")].set_index("date")
    for q, rows in _quarters(fund, sec):
        net = q.issued_usd - q.redeemed_usd
        value = rows.flow_usd.sum()
        checks[str(q.quarter_end.date())] = {
            "filed_net_usd": float(net), "daily_net_usd": round(float(value), 2),
            "difference_usd": round(float(value - net), 2),
            "provisional_sessions": int(rows.flow_source.eq("provisional").sum()),
            "direction_disagrees": bool(value * net < 0),
            "review": bool(abs(value - net) > 2_000_000 or value * net < 0),
        }
    return {"BRRR": checks}
