"""Dated secondary observations. No look-ahead, forward fill or aggregate allocation."""
import numpy as np
import pandas as pd

from . import funds

INDEX = ["fund", "date"]
EST_PRICE = "TFTC BTC reference (~21:00 UTC, estimated)"
MARKET_CLOSE = "BRK UTC close (estimated)"
SOURCE_RANK = {"shares": 3, "holdings": 2, "estimated": 2, "provisional": 1, "unavailable": 0}


def observations(fresh, previous, through):
    """A verified prior trade can survive an outage for its original ticker and date only."""
    parts = []
    if previous is not None and {"flow_source", "flow_usd", "btc_source"} <= set(previous):
        prior = previous.loc[previous.flow_source.eq("provisional") & previous.btc_source.ne("rebuilt")]
        parts.append(prior)
    if fresh is not None and not fresh.empty:
        parts.append(fresh)
    if not parts:
        return None
    data = pd.concat([f[INDEX + ["flow_usd"]] for f in parts], ignore_index=True)
    data["date"] = pd.to_datetime(data.date)
    data = data.loc[data.date.le(through) & np.isfinite(data.flow_usd)]
    if data.empty:
        return None
    return data.drop_duplicates(INDEX, keep="last").set_index(INDEX).flow_usd.sort_index()


def price_fallback(calendar, vaneck, secondary, fresh, previous, market_close):
    """Prefer published 4pm prices, including those already verified for this very session."""
    price = pd.Series(np.nan, index=calendar)
    basis = pd.Series("unavailable", index=calendar, dtype=object)

    def add(series, label):
        nonlocal price
        if series is None or series.empty:
            return
        values = series.reindex(calendar)
        valid = price.isna() & values.gt(0) & np.isfinite(values)
        price = price.mask(valid, values)
        basis.loc[valid] = label

    add(vaneck, "VanEck 4pm index (fallback)")
    add(secondary, "21Shares 4pm index (fallback)")
    if previous is not None and {"price_usd", "price_basis"} <= set(previous):
        for label, names in (
            ("VanEck 4pm index (fallback)", (funds.MARKETVECTOR, "VanEck 4pm index (fallback)")),
            ("21Shares 4pm index (fallback)", ("21Shares 4pm index (fallback)",)),
        ):
            prior = previous.loc[previous.price_basis.isin(names)]
            add(prior.groupby("date").price_usd.first(), label)
    if fresh is not None and "btc_close_usd" in fresh:
        points = fresh.assign(date=pd.to_datetime(fresh.date)).groupby("date").btc_close_usd
        add(points.first().where(points.nunique().eq(1)), EST_PRICE)
    if previous is not None and {"price_usd", "price_basis"} <= set(previous):
        for label in (EST_PRICE, MARKET_CLOSE):
            add(previous.loc[previous.price_basis.eq(label)].groupby("date").price_usd.first(), label)
    if price.isna().any() and market_close is not None:
        add(market_close() if callable(market_close) else market_close, MARKET_CLOSE)
    return price, basis.to_numpy()


def keep_observed(rows, previous):
    """A transient hole in a redownloaded history cannot displace better dated evidence."""
    if previous is None or previous.empty or "flow_source" not in previous:
        return rows
    # Some downloads become rolling windows or reset to YTD. Keep the
    # verified prefix after computing flows on the new window, so no
    # change is inferred between disjoint issuer observations.
    if rows.empty:
        return previous.sort_values("date").reset_index(drop=True)
    prefix = previous.loc[previous.date.lt(rows.date.min())].sort_values("date")
    if not prefix.empty:
        rows = pd.concat([prefix, rows], ignore_index=True)
        i = len(prefix)
        rows.at[i, "other_change_btc"] = rows.at[i, "btc_held"] - rows.at[i-1, "btc_held"] - rows.at[i, "flow_btc"]
    prior = previous.set_index("date").reindex(rows.date)
    prior.index = rows.index
    trusted = prior.flow_source.isin(["shares", "holdings"]) | (
        prior.flow_source.eq("estimated") & prior.btc_source.eq("issuer history"))
    restore = trusted & (prior.flow_source.map(SOURCE_RANK) > rows.flow_source.map(SOURCE_RANK))
    if not restore.any():
        return rows
    cols = [c for c in rows if c in prior and c not in ("date", "fund", "market_share_pct")]
    rows.loc[restore, cols] = prior.loc[restore, cols]
    # Realign subsequent rolling estimates until their next observation.
    rolling = False
    for i in range(int(restore.idxmax()), len(rows)):
        if restore.at[i]:
            rolling = True
        elif rows.at[i, "btc_source"] in ("daily flows", "provisional", "carried forward"):
            if rolling:
                amount = rows.at[i, "flow_btc"]
                held = rows.at[i - 1, "btc_held"] + (amount if pd.notna(amount) else 0.)
                rows.at[i, "btc_held"] = held
                rows.at[i, "net_assets_usd"] = held * rows.at[i, "price_usd"]
        else:
            rolling = False
    rows.loc[1:, "other_change_btc"] = (rows.btc_held.diff() - rows.flow_btc).iloc[1:]
    return rows


def coverage(daily, fresh):
    """Report the actual fallback cohort and distinguish a cache hit from a fresh report."""
    latest = daily.date.max()
    data = daily.loc[daily.date.eq(latest)]
    have = set()
    if fresh is not None and not fresh.empty:
        have = set(fresh.loc[pd.to_datetime(fresh.date).eq(latest) & np.isfinite(fresh.flow_usd), "fund"])
    used = set(data.loc[data.flow_source.eq("provisional"), "fund"])
    return {
        "source": "The Commoner Bitcoin ETF Tracker by TFTC, data provided by SoSoValue",
        "url": funds.PROVISIONAL_FLOWS,
        "session": str(latest.date()),
        "latest_received": (str(pd.to_datetime(fresh.date).max().date()) if fresh is not None and not fresh.empty else None),
        "received_funds": sorted(have),
        "used_funds": sorted(used & have),
        "retained_funds": sorted(used - have),
        "missing_funds": sorted(data.loc[data.flow_source.eq("unavailable"), "fund"]),
        "estimated_price_funds": sorted(data.loc[data.price_basis.isin([EST_PRICE, MARKET_CLOSE]), "fund"]),
    }
