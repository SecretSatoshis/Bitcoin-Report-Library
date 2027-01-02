"""Trade-date observations published separately from the fund's bitcoin holdings."""
import numpy as np
import pandas as pd

from publication import format_float
from . import funds
from .common import is_us_trading_day, next_us_trading_day, previous_us_trading_day

FILE = "etf_disclosures.csv"
COLUMNS = ["fund", "date", "flow_usd", "issuer_net_assets", "net_assets", "shares_outstanding", "nav", "source"]
MODELED = "estimated from issuer flows"
BTCO_BASIS = "Invesco settlement shares"
PENDING = "Invesco pending settlement, TFTC flow"
PAIR_BASIS = "issuer shares and NAV"


def ledger(previous, current, through):
    """Retain dated partial observations, never invent bitcoin amounts or advance the cutoff."""
    parts = [p.reindex(columns=COLUMNS) for p in [previous, *current] if p is not None and not p.empty]
    if not parts:
        return pd.DataFrame(columns=COLUMNS)
    rows = pd.concat(parts, ignore_index=True)
    rows["date"] = pd.to_datetime(rows.date)
    rows = rows.loc[rows.date.le(through) & rows.date.map(is_us_trading_day)].copy()
    # A later download without a share anchor must not erase verified
    # share counts when the underlying reported figures are unchanged.
    keys = ["fund", "date"]
    if rows.duplicated(keys).any():
        old = rows.dropna(subset=["shares_outstanding"]).drop_duplicates(keys, keep="last").set_index(keys)
        rows = rows.drop_duplicates(keys, keep="last").set_index(keys)
        keep = old.reindex(rows.index)
        mask = rows.shares_outstanding.isna() & rows.flow_usd.eq(keep.flow_usd) & rows.net_assets.eq(keep.net_assets)
        rows.loc[mask, ["shares_outstanding", "nav"]] = keep.loc[mask, ["shares_outstanding", "nav"]]
        rows = rows.reset_index()
    rows = rows.sort_values(keys)
    for col in COLUMNS[2:-1]:
        rows[col] = pd.to_numeric(rows[col]).map(lambda v: float(format_float(v)) if pd.notna(v) and np.isfinite(v) else np.nan)
    if not (rows.fund.isin(["BTCW", "BTCO"]) & rows.net_assets.gt(0) & rows.source.notna()).all():
        raise ValueError("invalid supplemental issuer observation")
    wt = rows.fund.eq("BTCW")
    if not np.allclose(rows.loc[wt, "issuer_net_assets"] + rows.loc[wt, "flow_usd"],
                       rows.loc[wt, "net_assets"], rtol=2e-9, atol=.02):
        raise ValueError("BTCW assets and reported flow disagree")
    priced = rows.shares_outstanding.notna() | rows.nav.notna() | ~wt
    if not (rows.loc[priced, "nav"].gt(0) & rows.loc[priced, "shares_outstanding"].gt(0)).all():
        raise ValueError("invalid issuer share count or NAV")
    if not np.allclose(rows.loc[priced, "nav"] * rows.loc[priced, "shares_outstanding"],
                       rows.loc[priced, "net_assets"], rtol=3e-9, atol=5):
        raise ValueError("issuer assets disagree with shares times NAV")
    return rows.reset_index(drop=True)


def _wisdomtree(rows, obs, reported):
    # Match directly observed and filed BTC anchors to the corresponding closing shares.
    # Carry BTC per share between disclosures using the trust's 0.25% annual fee.
    # This is an estimate even when the dollar flow is reported by the issuer.
    anchor = None
    for d, x in obs.iterrows():
        if d not in rows.index:
            continue
        prior = previous_us_trading_day(d)
        flow, shares = x.flow_usd, x.shares_outstanding
        exact = rows.at[d, "btc_source"] in ("exact", "exact + daily flows", "exact + unknown flow")
        if d in reported.index and not exact:
            rows.at[d, "btc_held"] = reported.at[d]
            exact = True
        if not exact and anchor is None and prior in rows.index and shares > 0 and x.nav > 0:
            if prior in reported.index or rows.at[prior, "btc_source"] == "exact":
                opening = shares - round(flow / x.nav / 5000) * 5000
                if opening > 0:
                    anchor = (prior, rows.at[prior, "btc_held"] / opening)
        if exact:
            rows.at[d, "btc_source"] = "exact"
            anchor = (d, rows.at[d, "btc_held"] / shares) if shares > 0 else None
        price = rows.at[d, "price_usd"]
        if anchor is not None and shares > 0:
            # The filed sponsor rate is annual. Compound it over calendar days.
            unit = anchor[1] * (1 - .0025 / (366 if d.is_leap_year else 365)) ** (d - anchor[0]).days
            coins = round(flow / x.nav / 5000) * 5000 * unit
            if not exact:
                rows.at[d, "btc_held"] = shares * unit
            rows.at[d, "btc_per_share"] = unit
        elif price > 0 and prior in rows.index:
            coins = flow / price
            if not exact:
                rows.at[d, "btc_held"] = rows.at[prior, "btc_held"] + coins
            rows.at[d, "btc_per_share"] = np.nan
        else:
            continue
        if not exact:
            rows.at[d, "btc_source"] = MODELED
        rows.loc[d, ["shares_outstanding", "nav", "net_assets_usd"]] = [shares, x.nav, x.net_assets]
        rows.loc[d, ["flow_btc", "flow_usd"]] = [coins, flow]
        rows.at[d, "flow_source"] = "estimated"
        rows.at[d, "flow_basis"] = funds.BTCW_FLOW_BASIS


def _invesco(rows, obs, snapshots, supplemental, reported):
    # Shares are settlement-dated. For a trade on T we require observations at
    # T and the next expected session, and T's NAV. Never bridge a gap.
    sources = [snapshots.rename(columns={"net_assets_usd": "net_assets"}), obs]
    sources = [p for p in sources if not p.empty and {"shares_outstanding", "nav", "net_assets"} <= set(p)]
    if not sources:
        return
    aligned = pd.concat([p[["shares_outstanding", "nav", "net_assets"]] for p in sources])
    aligned = aligned.loc[~aligned.index.duplicated(keep="last")].sort_index()
    for d, x in aligned.iterrows():
        if d not in rows.index or not (x.shares_outstanding > 0 and x.nav > 0):
            continue
        if not np.isclose(x.nav * x.shares_outstanding, x.net_assets, rtol=1e-7, atol=5):
            continue
        rows.at[d, "nav"] = x.nav
        rows.at[d, "net_assets_usd"] = x.net_assets
        nxt = next_us_trading_day(d)
        shares = aligned.at[nxt, "shares_outstanding"] if nxt in aligned.index else np.nan
        delta = shares - x.shares_outstanding
        if not (shares > 0 and delta % 5000 == 0 and abs(delta) <= x.shares_outstanding * .5):
            # Today's published count represents the previous close. Keep
            # the raw snapshot and do not count that settlement a second time.
            usd = supplemental.get(d, np.nan) if supplemental is not None else np.nan
            if pd.isna(usd) and rows.at[d, "flow_source"] == "provisional":
                usd = rows.at[d, "flow_usd"]
            known = pd.notna(usd) and np.isfinite(usd) and rows.at[d, "price_usd"] > 0
            rows.at[d, "flow_usd"] = usd if known else np.nan
            rows.at[d, "flow_btc"] = usd / rows.at[d, "price_usd"] if known else np.nan
            rows.at[d, "flow_source"] = "provisional" if known else "unavailable"
            rows.at[d, "flow_basis"] = PENDING if known else ""
            if d in snapshots.index:
                if d not in reported.index:
                    rows.at[d, "btc_held"] = snapshots.at[d, "btc_held"]
                rows.at[d, "btc_source"] = "exact + daily flows" if known else "exact + unknown flow"
                rows.at[d, "shares_outstanding"] = x.shares_outstanding
                rows.at[d, "btc_per_share"] = rows.at[d, "btc_held"] / x.shares_outstanding
            continue
        usd = delta * x.nav
        if nxt in snapshots.index and snapshots.at[nxt, "shares_outstanding"] == shares:
            # Align the quantity with the same shares as the trade-date row.
            # Keep the issuer's original as-of date in etf_snapshots.csv.
            if d not in reported.index:
                rows.at[d, "btc_held"] = snapshots.at[nxt, "btc_held"]
            rows.at[d, "btc_source"] = "exact"
            coins = delta * snapshots.at[nxt, "btc_held"] / shares
        else:
            coins = usd / rows.at[d, "price_usd"]
            if d in reported.index:
                rows.at[d, "btc_held"] = reported.at[d]
                rows.at[d, "btc_source"] = "exact"
            elif delta:
                # A settlement share disclosure can precede the BTC file.
                # T's unadjusted snapshot covers the old shares, so keep
                # that observation in the ledger and estimate the new lot.
                unit = x.nav / rows.at[d, "price_usd"]
                if d in snapshots.index and snapshots.at[d, "shares_outstanding"] == x.shares_outstanding:
                    unit = snapshots.at[d, "btc_held"] / x.shares_outstanding
                rows.at[d, "btc_held"] = shares * unit
                rows.at[d, "btc_source"] = MODELED
                coins = delta * unit
        rows.loc[d, ["shares_outstanding", "nav", "net_assets_usd"]] = [shares, x.nav, shares * x.nav]
        rows.at[d, "btc_per_share"] = rows.at[d, "btc_held"] / shares
        rows.loc[d, ["flow_usd", "flow_btc"]] = [usd, coins]
        rows.at[d, "flow_source"] = "shares"
        rows.at[d, "flow_basis"] = BTCO_BASIS
        if rows.at[d, "btc_source"] in ("exact + daily flows", "exact + unknown flow"):
            rows.at[d, "btc_source"] = "exact"
        elif rows.at[d, "btc_source"] in ("daily flows", "provisional", "carried forward"):
            rows.at[d, "btc_source"] = MODELED


def apply(frame, fund, disclosures, snapshots, sec, supplemental):
    """Overlay evidence on retained history without treating a balance correction as a flow."""
    if frame.empty or fund not in ("BTCW", "BTCO", "BRRR", "FBTC", "MSBT"):
        return frame
    rows = frame.set_index("date").copy()
    if "flow_basis" not in rows:
        rows["flow_basis"] = ""
    rows["flow_basis"] = rows.flow_basis.fillna("").astype("object")
    obs = (disclosures.loc[disclosures.fund.eq(fund)].set_index("date") if disclosures is not None
           else pd.DataFrame())
    snap = snapshots.loc[snapshots.fund.eq(fund)].set_index("date")
    reported = sec.loc[sec.fund.eq(fund) & sec.reported_btc.gt(0)].set_index("trade_date").reported_btc
    if fund == "BTCW" and not obs.empty:
        _wisdomtree(rows, obs, reported)
    if fund == "BTCO":
        _invesco(rows, obs, snap, supplemental, reported)
    # Restore NAV, shares and positions for current-only funds that previously
    # carried stale or undated data. Never infer a daily change from nonadjacent files.
    if fund in ("BRRR", "FBTC", "MSBT") and {"nav", "shares_outstanding", "net_assets"} <= set(snap):
        valid = set()
        for d, x in snap.sort_index().iterrows():
            if d not in rows.index or not (x.shares_outstanding > 0 and x.nav > 0 and x.btc_held > 0):
                continue
            if not np.isclose(x.nav * x.shares_outstanding, x.net_assets, atol=1 + .005 * x.shares_outstanding, rtol=1e-8):
                continue
            if not float(x.shares_outstanding).is_integer():
                continue
            nav = x.nav
            if fund == "BRRR":
                # CoinShares displays cents but reports net assets using its
                # four-decimal NAV. Require both observations to corroborate it.
                precise = round(x.net_assets / x.shares_outstanding, 4)
                if abs(precise * x.shares_outstanding - x.net_assets) <= .10 and abs(precise - nav) <= .0050001:
                    nav = precise
            rows.loc[d, ["nav", "shares_outstanding", "btc_held", "net_assets_usd"]] = [
                nav, x.shares_outstanding, x.btc_held, x.net_assets]
            rows.at[d, "btc_per_share"] = x.btc_held / x.shares_outstanding
            prior = previous_us_trading_day(d)
            valid.add(d)
            if prior not in valid:
                continue
            delta = x.shares_outstanding - snap.at[prior, "shares_outstanding"]
            if delta % {"BRRR": 5000, "FBTC": 25000, "MSBT": 10000}[fund]:
                continue
            rows.loc[d, ["flow_usd", "flow_btc"]] = [delta * nav, delta * x.btc_held / x.shares_outstanding]
            rows.at[d, "flow_basis"] = PAIR_BASIS
            rows.at[d, "flow_source"] = "shares"
            rows.at[d, "btc_source"] = "exact"
    rows.loc[rows.index[1:], "other_change_btc"] = (rows.btc_held.diff() - rows.flow_btc).iloc[1:]
    return rows.reset_index()
