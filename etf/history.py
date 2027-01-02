"""Preserve verified previous observations in full releases and same-day revisions."""
import pandas as pd

from .capital import CONTROLLED, CROSS_CHECKED
from .disclosures import FILE as DISCLOSURES, BTCO_BASIS, MODELED, PENDING
from .supplement import SOURCE_RANK


def check_history(old, new):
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


def changed(directory, stage, names):
    # Exclude collection timestamps, filing caches and derived rounding residuals.
    # A new dated snapshot or disclosure can inform the following day's flows.
    keys = {
        "etf_daily.csv": ["fund", "date"], "etf_quarterly.csv": ["fund", "quarter_end"],
        "etf_snapshots.csv": ["fund", "as_of"], "etf_nav_history.csv": ["fund", "date"],
        DISCLOSURES: ["fund", "date"],
    }
    # The filing cache is also recovery state, but additions alone never trigger a publication.
    counts = "etf_filing_counts.csv"
    if (directory / counts).exists():
        if counts not in names:
            raise ValueError("ETF release omitted its filing cache")
        old_counts, new_counts = (pd.read_csv(path / counts) for path in (directory, stage))
        if not old_counts.accession.isin(new_counts.accession).all() or new_counts.accession.duplicated().any():
            raise ValueError("ETF release lost or duplicated filing records")
    changed = False
    for name, index in keys.items():
        if name not in names:
            if (directory / name).exists():
                raise ValueError(f"ETF release omitted {name}")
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
        check_history(old, new)
        try:
            pd.testing.assert_frame_equal(old, new, check_dtype=False, check_like=True,
                                          check_exact=False, rtol=1e-10, atol=1e-9)
        except AssertionError:
            changed = True
    return changed
