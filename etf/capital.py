"""Independent creation/redemption checks for the CoinShares and Fidelity reconstructions."""
from datetime import date
from math import isfinite

import numpy as np
import pandas as pd

from publication import format_float

from .common import is_us_trading_day, previous_us_trading_day


# Exempt transactions outside ordinary daily creations and redemptions.
# FBTC 10-K, Item 5 and Note 1. The January 9 sale also redeemed one $40 seed
# share (FBTC reports USD thousands). The December 6 exchange was in kind.
# https://www.sec.gov/Archives/edgar/data/1852317/000095017025039452/ck0001852317-20241231.htm
# BRRR 10-K, Item 5, January 10 seed shares.
# https://www.sec.gov/Archives/edgar/data/1841175/000199937125003309/brrr_10k-123124.htm
EXEMPT = {("FBTC", "2024-03-31"): 20_000_000 - 40,
          ("FBTC", "2024-12-31"): 129_377_662,
          ("BRRR", "2024-03-31"): 520_000}
CROSS_CHECKED = "TFTC dated flows, SEC cross-check"
CONTROLLED = ("BRRR", "FBTC")
CAPITAL_COLUMNS = ["issued_usd", "redeemed_usd", "filed_net_usd", "exempt_net_usd",
                   "comparable_net_usd", "daily_net_usd", "daily_minus_comparable_usd"]


def brrr_capital(facts):
    return _capital(facts, "StockRepurchasedDuringPeriodValue", fidelity=False)


def fbtc_capital(facts):
    return _capital(facts, "StockRedeemedOrCalledDuringPeriodValue", fidelity=True)


def _capital(facts, redemption_tag, *, fidelity):
    """USD value of shares issued less repurchased, by accounting quarter.

    One accession must supply both legs. Reject conflicts between original and
    comparative filings. For Q4 subtract nine months from the same year's total.
    Fidelity files redemptions with both sign conventions. Its comparative Q1
    contexts can conflict, so require an independent H1 minus Q2 match then.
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
            if fidelity and tag == redemption_tag:
                value = abs(value)
            if start.year == end.year and start <= end and isfinite(value) and value >= 0:
                seen.setdefault((start, end), set()).add((row["accn"], value))
        return seen

    issued = amounts("StockIssuedDuringPeriodValueNewIssues")
    redeemed = amounts(redemption_tag)
    paired = {}
    pairs = {}
    for key in issued.keys() & redeemed.keys():
        left, right = issued[key], redeemed[key]
        # A duplicate conflict within one filing invalidates the period.
        if len(dict(left)) != len(left) or len(dict(right)) != len(right):
            continue
        issue, redeem = dict(left), dict(right)
        by_accession = {a: (issue[a], redeem[a]) for a in issue.keys() & redeem.keys()}
        paired[key] = by_accession
        if by_accession and len(set(issue.values())) == len(set(redeem.values())) == 1:
            pairs[key] = next(iter(by_accession.values()))
    if fidelity:
        for (start, end), direct in paired.items():
            if (start, end) in pairs or end.month != 3 or start != date(end.year, 1, 1):
                continue
            june = date(end.year, 6, 30)
            half = paired.get((start, june), {})
            second = paired.get((date(end.year, 4, 1), june), {})
            implied = {tuple(x - y for x, y in zip(half[a], second[a]))
                       for a in half.keys() & second.keys()}
            if len(implied) == 1 and implied.issubset(direct.values()):
                pairs[start, end] = implied.pop()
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
    if daily.empty or daily.fund.nunique() != 1 or daily.fund.iloc[0] not in CONTROLLED:
        return
    filed = sec.loc[sec.fund.eq(daily.fund.iloc[0])].dropna(subset=["issued_usd", "redeemed_usd"])
    for q in filed.itertuples():
        from .quality import LAUNCH
        start = max(q.quarter_end.to_period("Q").start_time, LAUNCH)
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
        prior = sec.loc[sec.fund.eq(q.fund) & sec.trade_date.eq(start), "reported_btc"].dropna()
        if len(prior) != 1 or abs(prior.iloc[0] - opening) > .01:
            continue
        net, gross = q.issued_usd - q.redeemed_usd, q.issued_usd + q.redeemed_usd
        gap = abs(rows.flow_usd.sum() - net)
        # Do not fit through a seed or a non-market contribution.
        if (q.fund, str(q.quarter_end.date())) in EXEMPT:
            continue
        if gap <= 2_000_000 or (q.fund == "BRRR" and gap <= .10 * gross):
            continue
        usd = supplemental.reindex(rows.index)
        if not np.isfinite(usd).all() or not (rows.price_usd.gt(0) & np.isfinite(rows.price_usd)).all():
            continue
        coins = usd / rows.price_usd
        usd = usd.where(modeled, rows.flow_usd)
        coins = coins.where(modeled, rows.flow_btc)
        change = q.reported_btc - prior.iloc[0]
        if q.fund == "FBTC":
            # A fee is not an investor redemption. Require a better match
            # after allowing for the disclosed fee AND on the raw BTC change.
            # Fee waiver ended 2024-07-31. FBTC Sep 2024 10-Q, Note 4.
            if start < pd.Timestamp("2024-07-31"):
                continue
            fee = .0025 * rows.btc_held.mean() * (q.quarter_end - start).days / 365
            if abs(coins.sum() - change - fee) >= .5 * abs(rows.flow_btc.sum() - change - fee):
                continue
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
        series.loc[update, "flow_basis"] = CROSS_CHECKED
        series.loc[update, "btc_held"] = held.loc[update]
        assets = held.loc[update] * rows.loc[update, "price_usd"]
        series.loc[update, "net_assets_usd"] = assets.map(lambda x: float(format_float(x)))
        series.loc[rows.index, "other_change_btc"] = series.btc_held.diff().loc[rows.index] - coins
    return series.reset_index()


def capital_checks(daily, sec):
    """Keep the filed totals intact and compare only public-market flows."""
    checks = {symbol: {} for symbol in CONTROLLED}
    for symbol in CONTROLLED:
        fund = daily.loc[daily.fund.eq(symbol)].set_index("date")
        for q, rows in _quarters(fund, sec):
            end = str(q.quarter_end.date())
            net = q.issued_usd - q.redeemed_usd
            exempt = EXEMPT.get((symbol, end), 0)
            comparable = net - exempt
            value = rows.flow_usd.sum()
            checks[symbol][end] = {
                "filed_net_usd": float(net), "exempt_net_usd": exempt,
                "comparable_net_usd": float(comparable), "daily_net_usd": round(float(value), 2),
                "difference_usd": round(float(value - comparable), 2),
                "provisional_sessions": int(rows.flow_source.eq("provisional").sum()),
                "direction_disagrees": bool(value * comparable < 0),
                "review": bool(abs(value - comparable) > 2_000_000 or value * comparable < 0),
            }
    return checks


def with_capital(quarters, daily):
    """Publish accounting totals even where no complete daily series exists."""
    out = quarters.copy()
    for col in ("issued_usd", "redeemed_usd"):
        if col not in out:
            out[col] = np.nan
    valid = out.fund.isin(CONTROLLED) & out.issued_usd.notna() & out.redeemed_usd.notna()
    out.loc[~valid, ["issued_usd", "redeemed_usd"]] = np.nan
    out["filed_net_usd"] = out.issued_usd - out.redeemed_usd
    out["exempt_net_usd"] = np.nan
    out["daily_net_usd"] = np.nan
    checks = capital_checks(daily, out)
    for i, q in out.loc[valid].iterrows():
        end = str(q.quarter_end.date())
        out.at[i, "exempt_net_usd"] = EXEMPT.get((q.fund, end), 0)
        out.at[i, "daily_net_usd"] = checks[q.fund].get(end, {}).get("daily_net_usd", np.nan)
    out["comparable_net_usd"] = out.filed_net_usd - out.exempt_net_usd
    out["daily_minus_comparable_usd"] = out.daily_net_usd - out.comparable_net_usd
    return out
