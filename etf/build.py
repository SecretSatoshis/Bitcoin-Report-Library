"""Build the published ETF tables from what etf.collect gathers.

etf_daily.csv, one row per fund and trading day, all on trade-date basis:
  btc_held          bitcoin the fund holds
  btc_source        how that figure was obtained (below)
  shares_outstanding, btc_per_share, nav
  net_assets_usd    shares x NAV where both are known, else btc_held x price_usd
  price_usd, price_basis   the 4pm bitcoin price used for the fund and where it comes from
  flow_btc          coins created minus coins redeemed that day
  flow_usd          the same flow in dollars (shares change x NAV, else flow_btc x price_usd)
  other_change_btc  any other change in holdings: sponsor fees paid in bitcoin and, in rows
                    fitted to SEC quarter ends, the fitting correction
  market_share_pct  share of all US spot ETF bitcoin that day
  flow_basis        supplementary provenance where an issuer or validated fallback applies
  flow_source       shares, holdings, estimated, provisional or unavailable

etf_totals_daily.csv, one row per trading day across all funds: total_btc, total_flow_btc,
total_flow_usd, cumulative_flow_btc, cumulative_flow_usd, total_net_assets_usd,
flow_weighted_entry_price (running average of daily net creations, reduced pro rata on
redemptions), funds and session coverage. Missing sessions remain blank.

etf_quarterly.csv, one row per fund and SEC quarter end, plus an "ALL" row: btc, fair value,
reported cost, cost per coin, unrealized gain, and our daily figure for the same trade date.

btc_source:
  exact             the fund's published holdings on a collected day, or its filed quarter-end count
  exact + daily flows  issuer holdings reconciled to a separately sourced daily flow
  exact + unknown flow  issuer holdings after a gap without a usable daily flow
  issuer history    the fund's daily shares x bitcoin per share (a centred 9-day median of NAV /
                    its 4pm index, or for Grayscale the fee schedule), scaled to pass through its exact anchors
                    (snapshots, and SEC quarter ends where the fund reports its coins)
  rebuilt           fitted to each SEC quarter end before daily collection began
  interpolated      straight line between anchors (launch, SEC quarter ends, collected days)
  provisional       one of the last days the fund has not yet published: the flow is the
                    provisional dataset's (funds.PROVISIONAL_FLOWS) and holdings roll forward by
                    it, until the issuer's own data replaces it on a later run
  daily flows       the same, for a fund whose own data has been out for more than a couple of
                    trading days (its reader is failing): kept as the fund's data for those days
  estimated from issuer flows  calculated balance from disclosures between exact observations
  carried forward   a day without the fund's data that the provisional dataset lacks too

Funds without a published daily history keep the rows the previous release published, which
carry their history from before daily collection began; each run adds only the new days.
"""
import warnings

import numpy as np
import pandas as pd

from . import disclosures, funds, supplement
from .capital import CONTROLLED, CAPITAL_COLUMNS, repair_rebuilt_flows, with_capital
from .common import is_us_trading_day, next_us_trading_day, previous_us_trading_day
from .quality import FIRST_TRADE, LAUNCH, session_totals

START = pd.Timestamp("2024-01-10")  # the funds' seed NAV day; trading began 2024-01-11
PER_SHARE_WINDOW = 9
# Grayscale's published NAV is unreliable day to day (some days look misdated, off by up to 8%
# against the 4pm index), so its bitcoin per share is the published current value stepped back
# by the sponsor fee, accrued daily (annual rates from each trust's 10-Q).
SPONSOR_FEE = {"GBTC": 0.015, "BTC": 0.0015}
# GBTC moved 10% of its bitcoin to the Mini Trust; its first NAV without those coins.
GBTC_SPINOFF = pd.Timestamp("2024-07-30")
# Rows without the issuer's own data for that day, recomputed every run.
UNPUBLISHED = ("carried forward", "provisional")
# Days of a fund whose reader is failing, filled from the provisional dataset and then kept.
FILLED = "daily flows"
RECONCILED = "exact + daily flows"
UNKNOWN_FLOW = "exact + unknown flow"
# Issuer-based flows are checked against the provisional ones over this many recent trading
# days; a difference above the tolerance (about one IBIT basket) is reported.
PROVISIONAL_CHECK_DAYS = 10
PROVISIONAL_TOLERANCE_USD = 2_000_000
# A fund without its own data for more trading days than this has a failing reader: its filled
# days are FILLED rather than provisional, and it is reported as stale.
STALE_AFTER_DAYS = 2


# Additional release guard for extended collection outages, also used by legacy validators.
MIN_AUM_COVERAGE_FOR_FLOWS = 0.80


def _running_average_cost_basis(flow_btc: pd.Series, flow_usd: pd.Series) -> pd.Series:
    """Running average cost basis of ETF net holdings across creations and redemptions.

    Creations (`flow_btc > 0`) add coins and USD cost at the creation price. Redemptions
    (`flow_btc < 0`) reduce position and cost basis proportionally at the current average
    cost, so outflows below cost never push the entry price upward or divide near zero.
    """
    position_btc = 0.0
    cost_basis_usd = 0.0
    out = []
    for fb, fu in zip(flow_btc, flow_usd):
        if not (np.isfinite(fb) and np.isfinite(fu)) or (fb > 0 and fu <= 0):
            out.append(np.nan)
            continue
        if fb != 0:
            fb_f = float(fb)
            fu_f = float(fu)
            if fb_f > 0:
                position_btc += fb_f
                cost_basis_usd += fu_f
            elif fb_f < 0 and position_btc > 0:
                redeemed = min(-fb_f, position_btc)
                avg_cost = cost_basis_usd / position_btc
                position_btc -= redeemed
                cost_basis_usd -= redeemed * avg_cost
                if position_btc <= 1e-9:
                    position_btc = 0.0
                    cost_basis_usd = 0.0
        out.append(cost_basis_usd / position_btc if position_btc > 1e-9 and cost_basis_usd > 0 else np.nan)
    return pd.Series(out, index=flow_btc.index, dtype=float)


def _trading_days_behind(sources: pd.Series, days: pd.DatetimeIndex) -> tuple[int, pd.Timestamp | None]:
    """Trading days in `days` after the fund's last day of its own data, and that day."""
    own = sources.index[sources.isin(["exact", "issuer history", RECONCILED, UNKNOWN_FLOW]) | sources.eq("rebuilt")]
    last = own.max() if len(own) else None
    return (len(days[days > last]) if last is not None else len(days)), last


def _interpolate(dates: pd.DatetimeIndex, anchor_dates, anchor_values) -> np.ndarray:
    """Straight-line interpolation in time, constant beyond the first and last anchor."""
    return np.interp(dates.as_unit("ns").asi8, pd.DatetimeIndex(anchor_dates).as_unit("ns").asi8,
                     np.asarray(anchor_values, dtype=float))


def _trade_date_snapshots(snapshots: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """Snapshots on trade-date basis: only funds whose holdings snapshots are settlement-dated
    (T+1) shift back one trading day; trade-date holdings (IBIT, EZBC) keep their as_of date."""
    frame = snapshots.copy()
    frame["date"] = pd.to_datetime(frame["as_of"])
    frame = frame.loc[frame.date.isin(calendar)].copy()
    shift = frame["fund"].isin(funds.SETTLEMENT_DATED_HOLDINGS)
    if shift.any():
        frame.loc[shift, "date"] = frame.loc[shift, "date"].map(previous_us_trading_day)
    return frame.loc[frame.date.isin(calendar)]


def _split_factors(shares: pd.Series, nav: pd.Series) -> pd.Series:
    """Share splits: shares jump by a whole multiple while net assets barely move (HODL split
    4-for-1 on 2024-01-31). 1.0 on every other day."""
    jump = shares / shares.shift()
    split = (jump > 1.5) & ((jump * nav / nav.shift() - 1).abs() < 0.1)
    return jump.round().where(split, 1.0).fillna(1.0)


def _fee_schedule_per_share(fund, h, snapshots):
    """Bitcoin per share from the exact current value and the daily fee accrual.

    Before GBTC's spin-off the level is set by the median of NAV / 4pm index against the curve,
    measured relative to the same median after the spin-off, so bad NAV days do not move it.
    """
    exact = snapshots[snapshots.fund == fund].set_index("date")["btc_per_share"].dropna()
    if exact.empty:
        return None
    anchor = exact.index[-1]
    curve = pd.Series(exact.iloc[-1] * (1 - SPONSOR_FEE[fund] / 365) ** (h.index - anchor).days.to_numpy(), index=h.index)
    if fund == "GBTC":
        implied = h["nav"] / h["reference_price"] / curve
        before = h.index < GBTC_SPINOFF
        curve[before] *= implied[before].median() / implied[~before].median()
    return curve


def _issuer_fund(fund, history, snapshots, sec, calendar):
    # Trading days only, so "the next day" below is the next trading day, not a weekend row.
    # Shift by the next *expected* session, never the next available observation.
    # A T+1 publication may contain the last trade even when the report ends at T.
    timeline = calendar
    if fund in funds.SETTLEMENT_DATED:
        timeline = calendar.append(pd.DatetimeIndex([next_us_trading_day(calendar[-1])]))
    h = history[history.fund == fund].set_index("date").reindex(timeline)
    shares, nav = h["shares_outstanding"], h["nav"]
    split = _split_factors(shares, nav)
    if fund in funds.SETTLEMENT_DATED:
        # The next day's share count is this trade date's; the last day has no next day yet.
        # Shift in pre-split units so a split stays on the day NAV splits.
        units = shares / split.cumprod()
        shifted_units = units.shift(-1)
        shares_observed_series = shifted_units * split.cumprod()
        shares_for_base = shifted_units.fillna(units) * split.cumprod()
    else:
        shares_observed_series = shares
        shares_for_base = shares
    schedule = _fee_schedule_per_share(fund, h, snapshots) if fund in SPONSOR_FEE else None
    if schedule is not None:
        base = shares_for_base * schedule
    else:
        # NAV is net of liabilities that move day to day, and a few published days are wrong,
        # while bitcoin per share falls smoothly by the fee: take a centred 9-day median.
        per_share = (nav / h["reference_price"]).groupby((split > 1).cumsum()).transform(
            lambda part: part.rolling(PER_SHARE_WINDOW, center=True, min_periods=1).median())
        base = shares_for_base * per_share
    base = base.reindex(calendar).ffill()
    shares_aligned = shares_observed_series.reindex(calendar)
    nav_aligned = nav.reindex(calendar)
    shares_observed = shares_aligned.notna()
    nav_observed = nav_aligned.notna()

    anchors = snapshots[snapshots.fund == fund].set_index("date")["btc_held"]
    reported = sec[(sec.fund == fund) & sec.reported_btc.gt(0)].set_index("trade_date")["reported_btc"]
    # Reported SEC holdings take precedence over scraped snapshots on quarter ends.
    anchors = pd.concat([anchors, reported]).groupby(level=0).last().reindex(calendar).dropna()
    anchors = anchors[base.reindex(anchors.index) > 0]
    # A missing observation cannot calibrate the preceding and following months.
    # Respect its exact balance on that date without fitting to stale shares.
    fitted = anchors[shares_observed.reindex(anchors.index)]
    ratio = _interpolate(calendar, fitted.index, fitted / base[fitted.index]) if len(fitted) else 1.0
    btc = base * ratio
    if len(anchors):
        btc.loc[anchors.index] = anchors.astype(float)
    source = pd.Series("issuer history", index=calendar).where(~calendar.isin(anchors.index), "exact")
    source.loc[~shares_observed & ~calendar.isin(anchors.index)] = "carried forward"
    split = split.reindex(calendar).fillna(1.0)
    return pd.DataFrame({
        "btc_held": btc,
        "btc_source": source,
        "shares_outstanding": shares_aligned,
        "nav": nav_aligned,
        "split_factor": split,
        "shares_observed": shares_observed,
        "nav_observed": nav_observed,
    })


def _interpolated_fund(fund, nav_only, snapshots, sec, calendar, start=None):
    """Straight lines between the fund's exact anchors: launch (no coins), or `start` (date,
    coins), then each SEC quarter end and each collected snapshot."""
    nav = nav_only.get(fund, pd.Series(dtype=float))
    launch = nav.index.min() if len(nav) else START
    begin = pd.Series({start[0]: start[1]}) if start else pd.Series({launch: 0.0})
    sec_fund = sec[(sec.fund == fund) & (sec.btc > 0)]
    estimated_quarter = sec_fund[sec_fund.reported_btc.isna()].set_index("trade_date")["btc"]
    reported_quarter = sec_fund[sec_fund.reported_btc.notna()].set_index("trade_date")["reported_btc"]
    exact = snapshots[snapshots.fund == fund].set_index("date")["btc_held"]
    # Audited SEC reported_btc wins over scraped snapshots, which win over estimated SEC rows.
    later = pd.concat([estimated_quarter, exact, reported_quarter]).groupby(level=0).last()
    anchors = pd.concat([begin, later[later.index > begin.index[0]]])
    btc = pd.Series(_interpolate(calendar, anchors.index, anchors.to_numpy()), index=calendar)
    btc[calendar < launch] = np.nan
    filed = sec[(sec.fund == fund) & (sec.coin_source != "fair value / price")]["trade_date"]
    source = pd.Series("interpolated", index=calendar).where(~calendar.isin(exact.index.union(filed)), "exact")
    return pd.DataFrame({"btc_held": btc, "btc_source": source, "nav": nav.reindex(calendar)})


def _recover_estimated_coins(sec: pd.DataFrame, issuer: dict) -> pd.DataFrame:
    """Coins for quarter ends whose filing gives no count, from a better accounting price.

    The fallback is fair value / a price; here the price is the median of fair value / our
    daily coins across the funds with issuer history, which pins the price the filings used
    (including weekend quarter ends, where the 4pm index of that calendar day does not).
    """
    sec = sec.copy()
    implied = []
    for _, row in sec[sec.fund.isin(issuer) & (sec.fair_value_usd > 0)].iterrows():
        coins = issuer[row.fund]["btc_held"].get(row.trade_date)
        if coins and coins > 0:
            implied.append((row.quarter_end, row.fair_value_usd / coins))
    price = pd.DataFrame(implied, columns=["quarter_end", "price"]).groupby("quarter_end")["price"].median()
    estimated = (sec.coin_source == "fair value / price") & sec.quarter_end.isin(price.index)
    sec.loc[estimated, "price_usd"] = sec.loc[estimated, "quarter_end"].map(price)
    sec.loc[estimated, "price_source"] = "fair value / issuer-history coins"
    sec.loc[estimated, "btc"] = sec.loc[estimated, "fair_value_usd"] / sec.loc[estimated, "price_usd"]
    # Issuers can mark a weekend quarter at different prices. A common
    # proxy is only appropriate for a missing quantity.
    measured = sec.reported_btc.gt(0) & sec.fair_value_usd.gt(0)
    sec.loc[measured, "price_usd"] = sec.loc[measured, "fair_value_usd"] / sec.loc[measured, "reported_btc"]
    sec.loc[measured, "price_source"] = "fund fair value / reported coins"
    sec["cost_per_btc"] = sec["cost_usd"] / sec["btc"]
    return sec


def _calendar(histories: pd.DataFrame, snapshots: pd.DataFrame, through: pd.Timestamp) -> pd.DatetimeIndex:
    """A missing file cannot create or cancel an exchange session."""
    dates = pd.concat([pd.to_datetime(histories["date"]), pd.to_datetime(snapshots["as_of"])])
    if dates.empty:
        return pd.DatetimeIndex([])
    calendar = pd.date_range(max(START, dates.min()), through, freq="B")
    return calendar[calendar.map(is_us_trading_day)] if len(calendar) else calendar


def _reference_prices(histories: pd.DataFrame) -> dict[str, pd.Series]:
    """Keep 21Shares' continuous series, but share its BRRNY observations only until the switch."""
    prices = {}
    if "index_price" not in histories:
        # Only the two benchmark publishers provide this optional field.
        return prices
    for fund, index in (("HODL", funds.MARKETVECTOR), ("ARKB", "ARKB")):
        rows = histories[(histories.fund == fund) & histories["index_price"].notna()]
        if len(rows):
            prices[index] = rows.set_index("date")["index_price"].sort_index()
    if "ARKB" in prices:
        ark = prices["ARKB"]
        prices[funds.BRRNY] = ark[ark.index < funds.FTSE_START]
    return prices


def _fill_provisional(frame: pd.DataFrame, flows: pd.Series | None, days: pd.DatetimeIndex) -> pd.DataFrame:
    """One fund's rows with its trailing unpublished days filled from the provisional flows.

    Each such day takes its provisional flow at the fund's 4pm price, and holdings roll forward
    from the fund's last published day. The days are "provisional" while the fund is at most
    STALE_AFTER_DAYS behind, else FILLED. Days the provisional data lacks stay carried forward.
    """
    frame = frame.sort_values("date").reset_index(drop=True)
    behind, _ = _trading_days_behind(frame.set_index("date")["btc_source"], days)
    label = FILLED if behind > STALE_AFTER_DAYS else "provisional"
    published = ~frame["btc_source"].isin(UNPUBLISHED)
    if flows is None or flows.empty or not published.any():
        return frame
    tail = frame.index[published[published].index[-1] + 1:]
    if not len(tail):
        return frame
    flow_usd = frame.loc[tail, "date"].map(flows)
    price = frame.loc[tail, "price_usd"]
    have = flow_usd.notna() & price.gt(0)
    flow_btc = (flow_usd / price).where(have, 0.0)
    frame.loc[tail, "btc_held"] = frame.at[tail[0] - 1, "btc_held"] + flow_btc.cumsum()
    frame.loc[tail, "flow_btc"] = flow_btc
    frame.loc[tail, "flow_usd"] = flow_usd.where(have, 0.0)
    frame.loc[tail, "other_change_btc"] = 0.0
    frame.loc[tail, "btc_source"] = np.where(have, label, "carried forward")
    frame.loc[tail, "net_assets_usd"] = frame.loc[tail, "btc_held"] * price
    return frame


def _reconcile_snapshots(frame, exact, flows, last):
    """Recover current-only funds without treating drift in estimated holdings as creations.

    Keep historical flows. Roll any estimates following a late snapshot from the
    corrected position until the next anchor. Use a share delta only if both
    adjacent trading days have observed shares.
    """
    rows = frame.set_index("date").sort_index()
    anchors = exact.index.intersection(rows.index)
    if anchors.empty:
        return frame
    # A retained daily-flow row is replaceable even on or before the old cutoff.
    recover = rows.index.isin(anchors) & (rows.btc_source.isin([FILLED, disclosures.MODELED]) | (rows.index > last))
    # A reissued position can revise an already-reconciled observation.
    # Settlement-dated Invesco positions are realigned separately.
    if "fund" in rows and rows.fund.iloc[0] != "BTCO":
        observed = exact.btc_held.reindex(rows.index)
        revised = observed.gt(0) & ~np.isclose(observed, rows.btc_held, rtol=1e-9, atol=1e-9)
        recover |= revised & rows.btc_source.isin([RECONCILED, UNKNOWN_FLOW])
    if not recover.any():
        return frame
    first = min(rows.index.get_loc(rows.index[recover][0]), rows.index.searchsorted(last, side="right"))
    rolling = False
    for i in range(max(1, first), len(rows)):
        day, prev = rows.index[i], rows.index[i - 1]
        source = rows.at[day, "btc_source"]
        if source in UNPUBLISHED:
            # Even if the flow feed is unavailable, carry the corrected position.
            if rolling:
                for column in ("btc_held", "shares_outstanding", "btc_per_share"):
                    rows.at[day, column] = rows.at[prev, column]
                rows.at[day, "net_assets_usd"] = rows.at[day, "btc_held"] * rows.at[day, "price_usd"]
                rows.loc[day, ["flow_usd", "flow_btc", "other_change_btc"]] = 0.
            continue
        if not recover.iloc[i]:
            # If publication skips sessions during a recovery, use their actual
            # daily flows rather than interpolating to the next issuer balance.
            if source == "interpolated" and rows.at[prev, "btc_source"] in (FILLED, "carried forward"):
                usd = flows.get(day, np.nan) if flows is not None else np.nan
                if pd.isna(usd):
                    rows.at[day, "btc_source"] = "carried forward"
                    rows.at[day, "btc_held"] = rows.at[prev, "btc_held"]
                    rows.at[day, "net_assets_usd"] = rows.at[day, "btc_held"] * rows.at[day, "price_usd"]
                    rows.loc[day, ["flow_usd", "flow_btc", "other_change_btc"]] = 0.
                    continue
                rows.at[day, "flow_usd"] = usd
                rows.at[day, "flow_btc"] = usd / rows.at[day, "price_usd"]
                rows.at[day, "other_change_btc"] = 0.
                rows.at[day, "btc_source"] = source = FILLED
                rolling = True
            if rolling and source == FILLED:
                rows.at[day, "btc_held"] = rows.at[prev, "btc_held"] + rows.at[day, "flow_btc"]
                rows.at[day, "net_assets_usd"] = rows.at[day, "btc_held"] * rows.at[day, "price_usd"]
                per_share = rows.at[prev, "btc_per_share"]
                if per_share > 0:
                    rows.at[day, "btc_per_share"] = per_share
                    rows.at[day, "shares_outstanding"] = rows.at[day, "btc_held"] / per_share
                continue
            if rolling:
                rows.at[day, "other_change_btc"] = (rows.at[day, "btc_held"] - rows.at[prev, "btc_held"]
                                                     - rows.at[day, "flow_btc"])
            rolling = False
            continue
        snap = exact.loc[day]
        held = snap.btc_held
        shares = snap.shares_outstanding
        nav = snap.get("nav", np.nan)
        assets = snap.get("net_assets", np.nan)
        rows.at[day, "btc_held"] = held
        rows.at[day, "shares_outstanding"] = shares
        rows.at[day, "btc_per_share"] = held / shares if shares > 0 else np.nan
        if pd.notna(nav):
            rows.at[day, "nav"] = nav
        rows.at[day, "net_assets_usd"] = assets if pd.notna(assets) else held * rows.at[day, "price_usd"]
        prior_source = rows.at[prev, "btc_source"]
        rows.at[day, "btc_source"] = "exact"
        if prev in anchors and shares > 0 and exact.at[prev, "shares_outstanding"] > 0:
            created = shares - exact.at[prev, "shares_outstanding"]
            coins = created * held / shares
            rows.at[day, "flow_btc"] = coins
            rows.at[day, "flow_usd"] = created * nav if pd.notna(nav) else coins * rows.at[day, "price_usd"]
        elif source in (FILLED, RECONCILED, UNKNOWN_FLOW):
            rows.at[day, "btc_source"] = UNKNOWN_FLOW if source == UNKNOWN_FLOW else RECONCILED
        elif prior_source in (FILLED, "carried forward"):
            usd = flows.get(day, np.nan) if flows is not None else np.nan
            rows.at[day, "flow_usd"] = usd
            rows.at[day, "flow_btc"] = usd / rows.at[day, "price_usd"]
            rows.at[day, "btc_source"] = RECONCILED if pd.notna(usd) else UNKNOWN_FLOW
        rows.at[day, "other_change_btc"] = held - rows.at[prev, "btc_held"] - rows.at[day, "flow_btc"]
        rolling = True
    return rows.reset_index()


def _calibrate_rebuilt(rows, reported):
    """Refit only historical model balances to newly recovered SEC quantities.

    Preserve the flow observations. Fade the correction between filing dates
    and back to zero at the first collected position. A model adjustment is
    never a subscription or redemption. Repeating the fit is a no-op.
    """
    rebuilt = rows.btc_source.eq("rebuilt") & rows.btc_held.gt(0)
    # Before snapshot collection, an old filing-derived anchor can itself
    # have been superseded (e.g. BITB June 2024). It is not an issuer snapshot.
    surrounded = rebuilt.shift(fill_value=False) & rebuilt.shift(-1, fill_value=False)
    legacy_anchor = rows.btc_source.eq("exact") & surrounded & rows.index.isin(reported.index)
    rebuilt |= legacy_anchor
    anchors = rows.index[rebuilt].intersection(reported.index).sort_values()
    if anchors.empty:
        return
    gap = reported.loc[anchors] - rows.loc[anchors, "btc_held"]
    gap = gap.where(gap.abs() > 0.0001, 0.0)
    if gap.eq(0).all():
        return
    # A large discontinuity requires inspection of the filing, not a refit.
    if (gap.abs() / rows.loc[anchors, "btc_held"] > 0.05).any():
        raise ValueError("reported BTC is more than 5% from historical ETF reconstruction")
    offsets = pd.Series(np.nan, index=rows.index)
    offsets.loc[~rebuilt] = 0.0
    offsets.iloc[0] = 0.0
    offsets.loc[anchors] = gap
    offsets = offsets.interpolate(method="time").fillna(0)
    old = rows.loc[rebuilt, "btc_held"]
    new = old + offsets.loc[rebuilt]
    if new.lt(0).any():
        raise ValueError("negative balance from ETF filing correction")
    rows.loc[rebuilt, "btc_held"] = new
    rows.loc[legacy_anchor & offsets.ne(0), "btc_source"] = "rebuilt"
    for column in ("net_assets_usd", "shares_outstanding"):
        if column in rows:
            rows.loc[rebuilt, column] *= new / old


def _resolve_flows(frame, flows, issuer_history):
    """Give each flow independent provenance, including the first day after a gap.

    A change across a gap cannot be assigned to either endpoint. Use the
    secondary trade-date series on both sides or leave the flow unavailable.
    Never spread a quarter-end holding evenly over the intervening sessions.
    """
    rows = frame.sort_values("date").reset_index(drop=True)
    if rows.empty:
        return rows
    fund = rows.fund.iloc[0]
    source = rows.btc_source.copy()
    has_shares = rows.shares_outstanding.gt(0)
    observed = has_shares & source.isin(["issuer history", "exact", RECONCILED, UNKNOWN_FLOW])
    paired = observed & observed.shift(fill_value=False)
    if fund in ("HODL", "EZBC"):
        # Shares were inferred from rounded NAV and fund assets.
        paired[:] = False
    method = pd.Series("estimated", index=rows.index)
    method.loc[source.eq("exact")] = "holdings"
    method.loc[paired & rows.nav.gt(0)] = "shares"
    method.loc[source.isin([FILLED, RECONCILED, "provisional"])] = "provisional"
    if "flow_source" in rows:
        # Current-only funds retain rows of previous releases.
        method = rows.flow_source.fillna(method)

    gap = source.isin(["interpolated", "carried forward"])
    after_gap = gap.shift(fill_value=False) & ~source.isin([FILLED, RECONCILED, "provisional"])
    need_feed = gap | after_gap | source.eq(UNKNOWN_FLOW) | rows.flow_usd.isna() | rows.flow_btc.isna()
    if issuer_history:
        # An exact holding after a missing share count is still usable if the
        # preceding holding was independently observed on that trading day.
        need_feed |= source.eq("issuer history") & ~has_shares
        # A filing can supply holdings on a day with no issuer history.
        # Use a dated flow across such holes when available. The final
        # T+1 session can still use two independently observed balances.
        no_history = source.eq("exact") & ~has_shares & rows.nav.isna()
        if flows is not None:
            need_feed |= (no_history | no_history.shift(fill_value=False)) & rows.date.isin(flows.index)
    secondary = rows.date.map(flows) if flows is not None else pd.Series(np.nan, index=rows.index)
    # Retained provisional observations can be revised, including an
    # explicit zero. An issuer balance fixes the position, not the flow.
    latest = rows.date.max()
    refreshable = (rows.date.ge(latest - pd.Timedelta(days=30))
                   & method.eq("provisional") & source.isin([FILLED, RECONCILED, "provisional"])
                   & secondary.notna())
    revised = refreshable & ~np.isclose(secondary, rows.flow_usd, equal_nan=True, rtol=1e-9, atol=.001)
    need_feed |= revised
    # Skip launch seed rows. The Mini Trust distribution is not a creation.
    first = FIRST_TRADE.get(fund, LAUNCH)
    for i in rows.index[need_feed & rows.date.ge(first)]:
        price = rows.at[i, "price_usd"]
        usd = secondary.at[i]
        known = pd.notna(usd) and np.isfinite(usd) and pd.notna(price) and price > 0
        coins = usd / price if known else np.nan
        if (gap.at[i] or source.at[i] in (FILLED, "provisional")) and i > 0:
            balance = rows.at[i - 1, "btc_held"] + (coins if known else 0.0)
            if balance < 0:
                known, coins, balance = False, np.nan, rows.at[i - 1, "btc_held"]
            label = "provisional" if source.at[i] == "provisional" else FILLED
            rows.at[i, "btc_source"] = label if known else "carried forward"
            rows.at[i, "btc_held"] = balance
            rows.at[i, "net_assets_usd"] = balance * price
            rows.loc[i, ["shares_outstanding", "btc_per_share"]] = np.nan
        elif source.at[i] in ("exact", RECONCILED, UNKNOWN_FLOW):
            rows.at[i, "btc_source"] = RECONCILED if known else UNKNOWN_FLOW
        rows.at[i, "flow_usd"] = usd if known else np.nan
        rows.at[i, "flow_btc"] = coins
        method.at[i] = "provisional" if known else "unavailable"
        if "flow_basis" in rows:
            rows.at[i, "flow_basis"] = ""
    # Roll a changed estimated balance only until the next observed anchor.
    changed = need_feed & rows.btc_source.isin([FILLED, "provisional", "carried forward"])
    if changed.any():
        running = False
        for i in range(max(1, int(changed.idxmax())), len(rows)):
            if rows.at[i, "btc_source"] not in (FILLED, "provisional", "carried forward"):
                running = False
                continue
            running |= bool(changed.at[i])
            if running:
                amount = rows.at[i, "flow_btc"]
                held = rows.at[i - 1, "btc_held"] + (amount if pd.notna(amount) else 0.)
                rows.at[i, "btc_held"] = held
                rows.at[i, "net_assets_usd"] = held * rows.at[i, "price_usd"]
    # A prior fitted holding or a missing price cannot masquerade as a zero.
    missing = (rows.btc_source.isin(["carried forward", UNKNOWN_FLOW])
               | rows[["flow_usd", "flow_btc"]].isna().any(axis=1))
    rows.loc[missing, ["flow_btc", "flow_usd"]] = np.nan
    method.loc[missing] = "unavailable"
    rows["flow_source"] = method
    # A rolling BTC estimate does not establish a new published share count.
    synthetic = rows.btc_source.isin([FILLED, "provisional", "carried forward"])
    rows.loc[synthetic, ["shares_outstanding", "btc_per_share"]] = np.nan
    # Record the change in the balance separately from flows. Keep any
    # historical first-day residual, where yesterday's balance isn't included.
    delta = rows.btc_held.diff() - rows.flow_btc
    rows.loc[1:, "other_change_btc"] = delta.iloc[1:]
    if rows.date.iloc[0] == first and source.iloc[0] == "rebuilt":
        rows.at[0, "other_change_btc"] = np.nan
    return rows


def _report_against_provisional(daily: pd.DataFrame, flows: pd.Series | None, through: pd.Timestamp) -> None:
    """Warn about funds without recent issuer data, and issuer flows the provisional data contradicts."""
    days = pd.DatetimeIndex(sorted(daily["date"].unique()))
    days = days[days <= through]
    if not len(days):
        return
    for fund, rows in daily.groupby("fund"):
        rows = rows.sort_values("date").set_index("date")
        behind, last = _trading_days_behind(rows["btc_source"], days)
        if behind > STALE_AFTER_DAYS:
            since = last.date() if last is not None else "launch"
            field = "position" if fund == "BTCW" else "data"
            warnings.warn(f"ETF {fund}: no issuer {field} since {since} ({behind} trading days)",
                          RuntimeWarning, stacklevel=2)
        if flows is None:
            continue
        # A flow is the issuer's own only when that day and the one before are both issuer data.
        issuer = rows["btc_source"].isin(["exact", "issuer history", RECONCILED, UNKNOWN_FLOW])
        checked = rows[issuer & issuer.shift(fill_value=False) & ~rows.btc_source.isin([RECONCILED, UNKNOWN_FLOW])].loc[days[-min(len(days), PROVISIONAL_CHECK_DAYS)]:]
        for day, row in checked.iterrows():
            other = flows.get((fund, day))
            if other is not None and abs(row["flow_usd"] - other) > PROVISIONAL_TOLERANCE_USD:
                warnings.warn(f"ETF {fund} {day.date()}: issuer flow {row['flow_usd'] / 1e6:+.1f}M "
                              f"but provisional {other / 1e6:+.1f}M", RuntimeWarning, stacklevel=2)


def build_tables(inputs: dict[str, pd.DataFrame], through: pd.Timestamp) -> dict[str, pd.DataFrame]:
    """The three published tables from etf.collect's inputs: histories, snapshots, sec,
    nav_history, previous_daily (the last release's etf_daily.csv, or None) and provisional
    (fund, date, flow_usd from funds.provisional_flows, or None)."""
    histories, sec, nav_history = inputs["histories"], inputs["sec"].copy(), inputs["nav_history"]
    previous = inputs.get("previous_daily")
    previous = None if previous is None or previous.empty else previous.assign(date=pd.to_datetime(previous["date"]))
    snapshots = inputs["snapshots"]
    through = pd.Timestamp(through)
    provisional = inputs.get("provisional")
    flows = supplement.observations(provisional, previous, through)

    calendar = _calendar(histories, snapshots, through)
    if previous is not None:
        previous = previous.loc[(previous.date <= through) & previous.date.map(is_us_trading_day)].copy()
        if not previous.empty:
            prior_days = pd.date_range(previous.date.min(), through, freq="B")
            calendar = calendar.union(prior_days[prior_days.map(is_us_trading_day)])
    # A settlement-dated fund's file for the day after the cutoff holds the cutoff's trades.
    snapshots = _trade_date_snapshots(snapshots, calendar.union(pd.DatetimeIndex([next_us_trading_day(through)])))
    snapshots = snapshots[snapshots["date"] <= through]
    sec = sec[sec["quarter_end"] <= through]
    # A quarter end that falls on a weekend or holiday belongs to the last trading day before it.
    sec["trade_date"] = sec["quarter_end"].map(
        lambda date: date if is_us_trading_day(date) else previous_us_trading_day(date))
    nav_only = {fund: group.set_index("date")["nav"].sort_index() for fund, group in nav_history.groupby("fund")}

    prices = _reference_prices(histories)
    # Funds whose own index is not published are priced at VanEck's index, else 21Shares'.
    vaneck = prices.get(funds.MARKETVECTOR, pd.Series(dtype=float)).reindex(calendar)
    secondary = prices.get("ARKB", pd.Series(dtype=float)).reindex(calendar)
    fallback, fallback_basis = supplement.price_fallback(
        calendar, vaneck, secondary, provisional, previous, inputs.get("market_close"))
    if not fallback.gt(0).any():
        raise RuntimeError("no dated ETF reference prices available")
    index_prices = {index: series.reindex(calendar) for index, series in prices.items()}
    history = histories.copy()
    own = pd.Series([index_prices.get(funds.FUND_INDEX[f], pd.Series(dtype=float)).get(d, np.nan)
                     for f, d in zip(history.fund, history.date)], index=history.index)
    history["reference_price"] = history.get("index_price", own).fillna(own).fillna(history["date"].map(fallback))

    with_history = set(history["fund"])
    # Funds without a history this run keep the previous release's rows and continue from them.
    # Their trailing unpublished days are dropped, to be rebuilt from the snapshots collected
    # since, else from the provisional flows.
    kept = {}
    for fund, rows in (previous.groupby("fund") if previous is not None else []):
        if fund in with_history:
            continue
        rows = rows.set_index("date").sort_index()
        published = rows.index[~rows["btc_source"].isin(UNPUBLISHED)]
        if len(published):
            kept[fund] = rows.loc[:published.max()]
    issuer = {fund: _issuer_fund(fund, history, snapshots, sec, calendar)
              for fund in funds.CURRENT if fund in with_history}
    sec = _recover_estimated_coins(sec, issuer)

    frames = []
    for fund in funds.CURRENT:
        if fund in issuer:
            frame = issuer[fund]
        elif fund in kept:
            last = kept[fund].index.max()
            frame = _interpolated_fund(fund, nav_only, snapshots, sec, calendar,
                                       start=(last, kept[fund].at[last, "btc_held"]))
        else:
            frame = _interpolated_fund(fund, nav_only, snapshots, sec, calendar)
        current_only = fund not in issuer
        # After the fund's latest data (not yet published, or its reader failing) the last value
        # is carried forward. A settlement-dated fund's last history day has no next day's share
        # count yet, so its latest trade-date data is the day before.
        last_history = history.loc[(history.fund == fund) & history.date.map(is_us_trading_day).astype(bool), "date"].max()
        if fund in issuer and fund in funds.SETTLEMENT_DATED and pd.notna(last_history):
            earlier = calendar[calendar < last_history]
            last_history = earlier[-1] if len(earlier) else pd.NaT
        latest = [snapshots.loc[snapshots.fund == fund, "date"].max(),
                  sec.loc[(sec.fund == fund) & (sec.btc > 0), "trade_date"].max(),
                  last_history]
        if fund in kept:
            latest.append(kept[fund].index.max())
        latest = max((d for d in latest if pd.notna(d)), default=None)
        if latest is None:
            continue
        frame.loc[frame.index > latest, "btc_source"] = "carried forward"
        key = "ARKB" if fund == "ARKB" else funds.FUND_INDEX[fund]
        own = index_prices.get(key, pd.Series(np.nan, index=calendar))
        basis = (np.where(calendar >= funds.FTSE_START, funds.FTSE_BITCOIN, funds.BRRNY)
                 if fund == "ARKB" else funds.FUND_INDEX[fund])
        frame["price_usd"] = own.fillna(fallback)
        frame["price_basis"] = np.where(own.notna(), basis, fallback_basis)
        frame = frame[frame["btc_held"].notna()].copy()
        exact = snapshots[snapshots.fund == fund].set_index("date")
        if "shares_outstanding" not in frame:
            frame["shares_outstanding"] = exact["shares_outstanding"].reindex(frame.index)
        frame["btc_per_share"] = frame["btc_held"] / frame["shares_outstanding"]
        if funds.FUND_INDEX[fund] == funds.BRRNY and current_only:
            # NAV / the fund's own index is its bitcoin per share, so shares follow from holdings
            # on days without a published count; only a NAV published for that day is used.
            same_day_nav = nav_only.get(fund, pd.Series(dtype=float)).reindex(frame.index)
            derived = frame["btc_held"] / (same_day_nav / frame["price_usd"])
            frame["shares_outstanding"] = frame["shares_outstanding"].fillna(derived)
            frame["btc_per_share"] = frame["btc_held"] / frame["shares_outstanding"]
        shares_observed = (
            frame.pop("shares_observed")
            if "shares_observed" in frame
            else frame["shares_outstanding"].notna()
        )
        nav_observed = (
            frame.pop("nav_observed")
            if "nav_observed" in frame
            else frame["nav"].notna()
        )
        change = frame["btc_held"].diff()
        split = frame.pop("split_factor") if "split_factor" in frame else pd.Series(1.0, index=frame.index)
        valid_share_pair = shares_observed & shares_observed.shift(fill_value=False)
        created = (frame["shares_outstanding"] - frame["shares_outstanding"].shift() * split).where(valid_share_pair)
        # Creations and redemptions move shares; fees paid in bitcoin lower bitcoin per share.
        # Never derive flows from stale forward-filled shares: fall back to holdings change net of fee.
        day_gap = frame.index.to_series().diff().dt.days.fillna(1.0).clip(lower=0.0)
        fee_rate = SPONSOR_FEE.get(fund, 0.0)
        est_fee_btc = (frame["btc_held"].shift() * (fee_rate / 365.0) * day_gap).fillna(0.0) if fee_rate else 0.0
        fallback_flow_btc = change + est_fee_btc
        frame["flow_btc"] = (created * frame["btc_per_share"]).where(valid_share_pair, fallback_flow_btc)
        share_flow_usd = (created * frame["nav"]).where(valid_share_pair & nav_observed)
        frame["flow_usd"] = share_flow_usd.fillna(frame["flow_btc"] * frame["price_usd"])
        frame["other_change_btc"] = change - frame["flow_btc"]
        # Use shares x NAV only when both are fresh observations for that trade date; else btc_held x price_usd.
        frame["net_assets_usd"] = (frame["shares_outstanding"] * frame["nav"]).where(
            shares_observed & nav_observed, frame["btc_held"] * frame["price_usd"]
        )
        frame.insert(0, "fund", fund)
        frame = frame.rename_axis("date").reset_index()
        if fund in kept:
            reported = sec[(sec.fund == fund) & sec.reported_btc.gt(0)].set_index("trade_date").reported_btc
            _calibrate_rebuilt(kept[fund], reported)
            # Newly filed balances can also end a long run of secondary
            # flows. Preserve a directly observed, finer-precision snapshot.
            filed = reported[~reported.index.isin(exact.index)]
            if not filed.empty:
                updates = pd.DataFrame({"btc_held": filed, "shares_outstanding": np.nan})
                exact = pd.concat([exact, updates]).sort_index()
            old = kept[fund].reset_index()
            # Retire temporary reference marks when the issuing fund or a
            # 4pm provider supplies a price for the same trading session.
            if {"price_basis", "price_usd", "flow_usd", "flow_source"} <= set(old):
                updated = frame.set_index("date").reindex(old.date)
                updated.index = old.index
                proxy = [supplement.EST_PRICE, supplement.MARKET_CLOSE]
                upgrade = (old.price_basis.isin(proxy) & updated.price_usd.gt(0)
                           & (~updated.price_basis.isin(proxy) |
                              (old.price_basis.eq(supplement.MARKET_CLOSE)
                               & updated.price_basis.eq(supplement.EST_PRICE))))
                if upgrade.any():
                    old.loc[upgrade, ["price_usd", "price_basis"]] = updated.loc[upgrade, ["price_usd", "price_basis"]]
                    convert = upgrade & old.flow_source.eq("provisional") & old.btc_source.ne("rebuilt")
                    # Reconvert the dated USD flow below, preserving actual BTC balances.
                    old.loc[convert, "flow_btc"] = np.nan
                    held = upgrade & old.flow_source.eq("holdings")
                    old.loc[held, "flow_usd"] = old.loc[held, "flow_btc"] * old.loc[held, "price_usd"]
            frame = pd.concat([old, frame[frame["date"] > old["date"].max()]], ignore_index=True)
        has_flows = flows is not None and fund in flows.index.get_level_values("fund")
        fund_flows = flows.xs(fund, level="fund") if has_flows else None
        if fund in kept:
            frame = _reconcile_snapshots(frame, exact, fund_flows, last)
        frame = _fill_provisional(frame, fund_flows, calendar[calendar <= through])
        frame = _resolve_flows(frame, fund_flows, fund in issuer)
        if fund in CONTROLLED and fund in kept:
            frame = repair_rebuilt_flows(frame, sec, fund_flows)
        frame = disclosures.apply(frame, fund, inputs.get("disclosures"), snapshots, sec, fund_flows)
        if fund in issuer and previous is not None:
            frame = supplement.keep_observed(frame, previous.loc[previous.fund.eq(fund)])
        frames.append(frame[frame.date >= FIRST_TRADE.get(fund, LAUNCH)])

    daily = pd.concat(frames, ignore_index=True)
    daily = daily[daily["date"] > START].copy()  # flows start with trading on 2024-01-11
    if "flow_basis" not in daily:
        daily["flow_basis"] = ""
    daily["flow_basis"] = daily.flow_basis.fillna("")
    total = daily.groupby("date")["btc_held"].transform("sum")
    daily["market_share_pct"] = daily["btc_held"] / total * 100
    daily = daily[["fund", "date", "btc_held", "btc_source", "shares_outstanding", "btc_per_share", "nav",
                   "net_assets_usd", "price_usd", "price_basis", "flow_btc", "flow_usd", "other_change_btc",
                   "market_share_pct", "flow_source", "flow_basis"]].sort_values(["date", "fund"]).reset_index(drop=True)
    _report_against_provisional(daily, flows, through)

    totals = session_totals(daily)
    incomplete = totals.flow_status.eq("incomplete")
    if incomplete.any():
        omissions = [str(d.date()) for d in totals.index[incomplete][-5:]]
        warnings.warn(f"ETF incomplete fund coverage on {incomplete.sum()} sessions, "
                      f"latest {omissions}. Omitting incomplete totals.", RuntimeWarning, stacklevel=2)
    totals["flow_weighted_entry_price"] = _running_average_cost_basis(
        totals["total_flow_btc"], totals["total_flow_usd"]
    )
    totals = totals.reset_index()
    totals = totals[["date", "total_btc", "total_flow_btc", "total_flow_usd", "total_net_assets_usd",
                     "funds", "cumulative_flow_btc", "cumulative_flow_usd", "flow_weighted_entry_price",
                     "expected_funds", "flow_funds", "flow_status", "incomplete_sessions"]]

    quarterly = sec[(sec["btc"] > 0) & sec.quarter_end.dt.is_quarter_end].copy()
    quarterly["unrealized_gain_usd"] = quarterly["fair_value_usd"] - quarterly["cost_usd"]
    ours = daily.set_index(["fund", "date"])["btc_held"]
    quarterly["btc_daily_table"] = [ours.get((f, d), np.nan) for f, d in zip(quarterly.fund, quarterly.trade_date)]
    quarterly["daily_vs_sec_pct"] = (quarterly["btc_daily_table"] / quarterly["btc"] - 1) * 100
    quarterly = with_capital(quarterly, daily)
    quarterly = quarterly[["fund", "quarter_end", "trade_date", "btc", "reported_btc", "coin_source", "price_usd",
                           "price_source", "fair_value_usd", "cost_usd", "cost_per_btc", "unrealized_gain_usd",
                           "btc_daily_table", "daily_vs_sec_pct", *CAPITAL_COLUMNS]]
    costed = quarterly.dropna(subset=["cost_usd"])
    combined = costed.groupby("quarter_end").agg(
        trade_date=("trade_date", "first"), btc=("btc", "sum"), fair_value_usd=("fair_value_usd", "sum"),
        cost_usd=("cost_usd", "sum"), unrealized_gain_usd=("unrealized_gain_usd", "sum"),
        funds_with_cost=("fund", "nunique")).reset_index()
    combined["cost_per_btc"] = combined["cost_usd"] / combined["btc"]
    combined["fund"] = "ALL"
    quarterly = pd.concat([quarterly, combined], ignore_index=True).sort_values(["quarter_end", "fund"])

    return {"etf_daily.csv": daily, "etf_totals_daily.csv": totals, "etf_quarterly.csv": quarterly}
