"""Pipeline configuration: tickers, report date, hand-maintained reference data, the
columns each calculation covers, BRK series, model parameters and sentiment bands."""
import pandas as pd


# =============================================================================
# MARKET DATA CONFIGURATION
# =============================================================================

# Yahoo tickers by group. Market caps are built for `stocks` only.
TICKERS = {
    "stocks": [
        "AAPL",
        "MSFT",
        "GOOGL",
        "AMZN",
        "NVDA",
        "AVGO",
        "TSLA",
        "MU",
        "META",
        "BRK-B",
        "TSM",
        "SPCX",
        "2222.SR",
        "V",
        "JPM",
    ],
    # Price only (performance table); no market cap is built for these.
    "bitcoin_equities": [
        "COIN",
        "XYZ",
        "MSTR",
    ],
    "etfs": [
        "XLK",
        "QQQ",
        "IWM",
        "GLD",
        "XLF",
        "XLRE",
        "XLE",
        "SPY",
        "AGG",
        "WGMI",
        "VXUS",
    ],
    "indices": [
        "^SPGSCI",
    ],
    "commodities": ["GC=F", "SI=F"],
    "forex": [
        "DX-Y.NYB",
    ],
}

STOCK_TICKERS = TICKERS["stocks"]

# Start of the fetched market and on-chain history (candles start at genesis).
MARKET_DATA_START_DATE = "2010-01-01"

# Yahoo's share-count history is reliable from 2015; market caps start there.
MARKET_CAP_HISTORY_START_DATE = "2015-01-01"

# Former tickers whose share counts are stitched onto the current one. Yahoo prices
# already span the rename.
YAHOO_SHARE_TICKER_ALIASES = {
    "META": ["FB", "META"],
}

# FX pairs that convert non-USD listings to USD market caps. TSM is a USD-traded ADR.
YAHOO_MARKET_CAP_FX_TICKERS = {
    "2222.SR": "SARUSD=X",
}

def default_report_date() -> pd.Timestamp:
    """The last completed UTC day, whatever the machine's timezone."""
    return (
        pd.Timestamp.now(tz="UTC").normalize().tz_localize(None)
        - pd.Timedelta(days=1)
    )


# The last completed UTC day, whatever the machine's timezone.
REPORT_DATE = default_report_date()


# =============================================================================
# REFERENCE DATA
# =============================================================================

# When each hand-maintained figure below was last checked. The build fails once one is
# older than REFERENCE_DATA_MAX_AGE_DAYS; bump the date whenever you re-check a figure.
# The 2026-08-22 dates are the public baseline, not the original sourcing dates.
FIAT_MONEY_AS_OF = pd.Timestamp("2026-08-22")
PRECIOUS_METALS_AS_OF = pd.Timestamp("2026-08-22")
GOLD_BREAKDOWN_AS_OF = pd.Timestamp("2026-08-22")
POWER_LAW_BANDS_AS_OF = pd.Timestamp("2026-09-29")
BITCOIN_OWNERS_AS_OF = pd.Timestamp("2026-09-30")

# Gold supply grows ~1.7% a year and M0 faster, so a year-old figure is materially off.
REFERENCE_DATA_MAX_AGE_DAYS = 365

REFERENCE_DATA_VINTAGES = {
    "FIAT_MONEY_SUPPLY": FIAT_MONEY_AS_OF,
    "GOLD_SILVER_SUPPLY": PRECIOUS_METALS_AS_OF,
    "GOLD_SUPPLY_BREAKDOWN": GOLD_BREAKDOWN_AS_OF,
    "POWER_LAW_VALUATION_BANDS": POWER_LAW_BANDS_AS_OF,
    "BITCOIN_OWNER_ESTIMATES": BITCOIN_OWNERS_AS_OF,
}


# M0 money supply by country, USD trillions (central bank data).
FIAT_MONEY_SUPPLY = pd.DataFrame(
    {
        "Country": [
            "United States",
            "China",
            "Eurozone",
            "Japan",
            "United Kingdom",
            "Switzerland",
            "India",
            "Australia",
            "Russia",
        ],
        "US Dollar Trillion": [
            5.73,
            5.11,
            5.19,
            4.20,
            1.09,
            0.58,
            0.56,
            0.24,
            0.30,
        ],
    }
)

# Above-ground supply in troy ounces (World Gold Council estimates).
GOLD_SILVER_SUPPLY = pd.DataFrame(
    {
        "Metal": ["Gold", "Silver"],
        "Supply Troy Ounces": [6_100_000_000, 30_900_000_000],
    }
)

# Share of above-ground gold by use (World Gold Council).
GOLD_SUPPLY_BREAKDOWN = pd.DataFrame(
    {
        "Gold Supply Breakdown": [
            "Jewellery",
            "Private Investment",
            "Official Country Holdings",
            "Other",
        ],
        "Percentage Of Market": [47.00, 22.00, 17.00, 14.00],
    }
)

# Estimated bitcoin owners worldwide, millions, from Crypto.com's yearly market sizing.
# 2020 and 2021 report all crypto owners only; bitcoin is taken as about half of them.
BITCOIN_OWNER_ESTIMATES = pd.DataFrame(
    {
        "year": [2020, 2021, 2022, 2023, 2024, 2025],
        "value": [53, 148, 222, 296, 337, 365],
        "note": [
            "Inferred as approximately 50% of total crypto owners",
            "Inferred as approximately 50% of total crypto owners",
            "Bitcoin-specific estimate",
            "Bitcoin-specific estimate",
            "Bitcoin-specific estimate",
            "Bitcoin-specific estimate",
        ],
        "source_url": [
            "https://crypto.com/company-news/global-cryptocurrency-owners-grow-to-106-million",
            "https://crypto.com/research/2021-crypto-market-sizing-report-2022-forecast",
            "https://crypto.com/research/crypto-market-sizing-report-2022",
            "https://crypto.com/research/crypto-market-sizing-report-2023",
            "https://crypto.com/research/crypto-market-sizing-report-2024",
            "https://crypto.com/research/crypto-market-sizing-report-2025",
        ],
    }
)

# Internet users worldwide before the World Bank's world share begins in 2005 (Our World
# in Data, from ITU). These years are settled history, so they carry no vintage.
EARLY_INTERNET_USERS = pd.DataFrame(
    {
        "year": list(range(1990, 2005)),
        "value": [
            2_601_283.5, 4_270_533.5, 6_892_746.5, 10_009_239.0, 20_460_824.0,
            39_337_868.0, 77_498_790.0, 121_025_464.0, 188_656_720.0, 282_097_730.0,
            416_202_340.0, 503_744_830.0, 666_635_970.0, 783_017_900.0, 915_793_860.0,
        ],
    }
)
EARLY_INTERNET_USERS_URL = "https://ourworldindata.org/grapher/number-of-internet-users"

# Approved target prices in Bear, Base, Bull order. Article publication is separate.
# An unconfigured year has no forecast, never the previous year's cases.
PRICE_OUTLOOK_CASES = {
    2026: (70_000, 120_000, 160_000),
    2027: (50_000, 80_000, 120_000),
}


def price_outlook_for(report_date) -> pd.DataFrame:
    """Select annual targets by report year and keep independent technical levels."""
    date = pd.Timestamp(report_date)
    targets = PRICE_OUTLOOK_CASES.get(date.year)
    cases = []
    if targets is not None:
        bear, base, bull = targets
        if not 0 < bear < base < bull < float("inf"):
            raise ValueError(f"{date.year} targets must satisfy 0 < Bear < Base < Bull")
        cases = [
            {"label": "Bull Case", "price": bull, "type": "case", "color": "#00FF88"},
            {"label": "Base Case", "price": base, "type": "case", "color": "#FFD700"},
            {"label": "Bear Case", "price": bear, "type": "case", "color": "#FF3B30"},
        ]
    levels = [row for row in TECHNICAL_LEVELS if row["start_date"] <= date.date().isoformat()]
    return pd.DataFrame(cases + levels, columns=["label", "price", "type", "color", "start_date"]).assign(
        outlook_year=date.year, outlook_status="approved" if cases else "pending"
    )


# Price outlook levels for the dashboard and weekly report. The dashboard styles its
# cards and chart lines from `color`. Technical lines begin on `start_date`, the date
# of the named event (weekly levels use the week's Monday). Annual cases span the chart.
# Fixed editorial prices can differ from the candle feed's venue/close conventions;
# these dates locate their historical reference without recalculating the prices.
TECHNICAL_LEVELS = [
    {
        "label": "Resistance $126,219 - 2025 ATH",
        "start_date": "2025-10-06",
        "price": 126219,
        "type": "resistance",
        "color": "#9ca3af",
    },
    {
        "label": "Resistance $108,287 - 2024 ATH",
        "start_date": "2024-12-17",
        "price": 108287,
        "type": "resistance",
        "color": "#9ca3af",
    },
    {
        "label": "Resistance $100,000 - Psychological Level",
        "start_date": "2024-12-05",  # First crossing of $100,000.
        "price": 100000,
        "type": "resistance",
        "color": "#9ca3af",
    },
    {
        "label": "Resistance $93,638 - 2026 High Weekly Close",
        "start_date": "2026-01-12",  # Editorial anchor confirmed by the publisher.
        "price": 93638,
        "type": "resistance",
        "color": "#9ca3af",
    },
    {
        "label": "Resistance $86,130 - 2025 Breakout Pivot",
        "start_date": "2025-03-25",  # Editorial anchor confirmed by the publisher.
        "price": 86130,
        "type": "resistance",
        "color": "#9ca3af",
    },
    {
        "label": "Support $80,600 - Nov 2025 Low",
        "start_date": "2025-11-21",
        "price": 80600,
        "type": "support",
        "color": "#9ca3af",
    },
    {
        "label": "Support $73,757 - 2024 Prior ATH",
        "start_date": "2024-03-14",
        "price": 73757,
        "type": "support",
        "color": "#9ca3af",
    },
    {
        "label": "Support $46,229 - 2026 Weekly Low Close",
        "start_date": "2026-11-30",  # Monday of the candle that closed December 6.
        "price": 46228.97,
        "type": "support",
        "color": "#9ca3af",
    },
]


# =============================================================================
# REPORT CONFIGURATION
# =============================================================================

# Columns that get a rolling 4-year CAGR (Chart Library's CAGR charts).
CAGR_COLUMNS = [
    "price_close",
    "SPY_close",
    "QQQ_close",
    "XLK_close",
    "XLF_close",
    "GLD_close",
    "AGG_close",
    "DX-Y.NYB_close",
    "WGMI_close",
]

# Metrics that get 30-day and 365-day moving averages (Chart Library lines).
MOVING_AVERAGE_METRICS = [
    "hash_rate",
    "daily_active_addresses_sending",
    "tx_count_sum_24h",
    "transfer_volume_sum_24h_usd",
    "subsidy_sum_24h",
    "coinbase_sum_24h_usd",
]

# Price columns that get 7-day, 90-day, MTD and YTD changes (performance table, Chart
# Library return comparisons, quarterly report).
CHANGE_COLUMNS = [
    "price_close",
    # Equity ETFs
    "SPY_close",
    "QQQ_close",
    "IWM_close",
    "VXUS_close",
    # Sector ETFs
    "XLK_close",
    "XLF_close",
    "XLE_close",
    "XLRE_close",
    # Macro indicators
    "DX-Y.NYB_close",
    "GLD_close",
    "AGG_close",
    "^SPGSCI_close",
    # Bitcoin-related equities
    "MSTR_close",
    "XYZ_close",
    "COIN_close",
    "WGMI_close",
]

# Columns that get a year-over-year change (Chart Library's YoY chart).
YOY_COLUMNS = ["price_close"]

# Fundamentals table rows: {section: {label: (column, format_type)}}.
FUNDAMENTALS_TEMPLATE = {
    "Network Performance": {
        "Total Address Count": ("addrs_over_1sat_addr_count", "number"),
        "Addresses ≥ 10k Sats": ("addrs_over_10k_sats_addr_count", "number"),
        "Active Addresses / Block (24h Avg)": ("daily_active_addresses_sending", "number"),
        "Supply Held 1+ Year %": ("supply_pct_1_year_plus", "percent_point"),
        "Transaction Count": ("tx_count_sum_24h", "number"),
        "Transaction Volume": ("transfer_volume_sum_24h_usd", "currency"),
        "Transaction Fee USD": ("fees_sum_24h_usd", "currency"),
    },
    "Network Security": {
        "Hash Rate": ("hash_rate", "hashrate_ehs"),
        "Network Difficulty": ("difficulty", "difficulty_t"),
        "Miner Revenue": ("coinbase_sum_24h_usd", "currency"),
        "Fee % Of Reward": ("pct_fee_of_reward", "percent_point"),
    },
    "Network Economics": {
        "Bitcoin Supply": ("supply", "number"),
        "% Supply Issued": ("pct_supply_issued", "percent_ratio"),
        "Bitcoin Mined Per Day": ("subsidy_sum_24h", "number"),
        "Annual Inflation Rate": ("inflation_rate", "percent_point"),
        "Velocity": ("velocity_usd", "number2"),
    },
    "Network Valuation": {
        "Market Cap": ("market_cap", "currency"),
        "Bitcoin Price": ("price_close", "currency"),
        "Realized Price": ("realized_price", "currency"),
        "Thermocap Price": ("thermocap_price", "currency"),
    },
}


# =============================================================================
# BRK API CONFIGURATION
# =============================================================================

BRK_BULK_URL = "https://bitview.space/api/series/bulk"

BRK_METRICS = [
    # Stable Report Library column names. brk_contract.py resolves the v0.13 wire
    # names and reconstructs removed open-ended cohorts from disjoint bands.
    "timestamp",
    "price_close",
    "market_cap",
    "difficulty",
    "difficulty_adjustment",
    "hash_rate",
    "realized_price",
    "realized_cap",
    "sth_realized_price",
    "lth_realized_price",
    "supply",
    "sth_supply",
    "lth_supply",
    "utxos_over_1y_old_supply",
    "velocity_usd",
    "inflation_rate",
    # Valuation and profitability metrics
    "puell_multiple",
    "liveliness",
    "supply_in_profit",
    "supply_in_loss",
    "sopr_24h",
    # Non-zero address count (Metcalfe model)
    "addr_count",
    # Address counts by threshold (cumulative)
    "addrs_over_1sat_addr_count",
    "addrs_over_10sats_addr_count",
    "addrs_over_100sats_addr_count",
    "addrs_over_1k_sats_addr_count",
    "addrs_over_10k_sats_addr_count",
    "addrs_over_100k_sats_addr_count",
    "addrs_over_1m_sats_addr_count",
    "addrs_over_10m_sats_addr_count",
    "addrs_over_1btc_addr_count",
    "addrs_over_10btc_addr_count",
    "addrs_over_100btc_addr_count",
    "addrs_over_1k_btc_addr_count",
    "addrs_over_10k_btc_addr_count",
    # Trailing-24h mean of per-block active (sending OR receiving) address counts.
    # The published legacy column is daily_active_addresses_sending, not daily uniques.
    "active_addrs_average_24h",
    # UTXO age band supply
    "utxos_under_1m_old_supply",
    "utxos_under_3m_old_supply",
    "utxos_under_6m_old_supply",
    "utxos_under_1y_old_supply",
    "utxos_under_2y_old_supply",
    "utxos_under_3y_old_supply",
    "utxos_under_4y_old_supply",
    "utxos_under_5y_old_supply",
    "utxos_under_10y_old_supply",
    # Running totals from genesis; the daily flows below are built from them.
    "coinbase_cumulative",
    "coinbase_cumulative_usd",
    "subsidy_cumulative",
    "fees_cumulative",
    "fees_cumulative_usd",
    "tx_count_cumulative",
    "transfer_volume_cumulative_usd",
    "coindays_destroyed_cumulative",
    "realized_profit_cumulative",
    "realized_loss_cumulative",
    "lth_realized_profit_cumulative",
    "lth_realized_loss_cumulative",
    "sth_realized_profit_cumulative",
    "sth_realized_loss_cumulative",
    "utxos_over_1y_old_transfer_volume_cumulative",
    "utxos_over_2y_old_transfer_volume_cumulative",
    "utxos_over_3y_old_transfer_volume_cumulative",
    "utxos_over_4y_old_transfer_volume_cumulative",
    "utxos_over_5y_old_transfer_volume_cumulative",
    "utxos_over_10y_old_transfer_volume_cumulative",
]

# Daily flows, published under BRK's *_sum_24h names, each the difference between
# consecutive days' running totals so every block counts on exactly one UTC day. BRK's own
# *_sum_24h series are rolling 24-hour windows ending at each day's last block; they can
# count a block on two days and run about 0.6% a year high.
BRK_DAILY_FLOWS = {
    "coinbase_sum_24h": "coinbase_cumulative",
    "coinbase_sum_24h_usd": "coinbase_cumulative_usd",
    "subsidy_sum_24h": "subsidy_cumulative",
    "fees_sum_24h": "fees_cumulative",
    "fees_sum_24h_usd": "fees_cumulative_usd",
    "tx_count_sum_24h": "tx_count_cumulative",
    "transfer_volume_sum_24h_usd": "transfer_volume_cumulative_usd",
    "coindays_destroyed_sum_24h": "coindays_destroyed_cumulative",
    "realized_profit_sum_24h": "realized_profit_cumulative",
    "realized_loss_sum_24h": "realized_loss_cumulative",
}

# Series that need a Bitcoin price. BRK reports them as 0 before the first traded price
# (2010-08-16); those rows are blanked. A realized price of 0 means an empty cohort
# and is blanked wherever it occurs.
BRK_PRICE_DEPENDENT_METRICS = [
    "price_close",
    "market_cap",
    "realized_price",
    "realized_cap",
    "sth_realized_price",
    "lth_realized_price",
    "fees_sum_24h_usd",
    "fees_cumulative_usd",
    "coinbase_sum_24h_usd",
    "coinbase_cumulative_usd",
    "velocity_usd",
    "transfer_volume_sum_24h_usd",
    "transfer_volume_cumulative_usd",
    "nvt",
    "puell_multiple",
    "realized_profit_sum_24h",
    "realized_loss_sum_24h",
    "realized_profit_cumulative",
    "realized_loss_cumulative",
    "lth_realized_profit_cumulative",
    "lth_realized_loss_cumulative",
    "sth_realized_profit_cumulative",
    "sth_realized_loss_cumulative",
    "net_realized_pnl_sum_24h",
    "supply_in_profit",
    "supply_in_loss",
    "sopr_24h",
    "hash_price_ths",
]
BRK_REALIZED_PRICE_METRICS = ["realized_price", "sth_realized_price", "lth_realized_price"]

# =============================================================================
# MODEL PARAMETERS
# =============================================================================

# Network model inputs. The Metcalfe and power-law coefficients are fitted through the
# report date and published in the release manifest; these are the fixed parts.
BITCOIN_GENESIS_DATE = pd.Timestamp("2009-01-03")
METCALFE_ADDRESS_COLUMN = "addr_count"
HASH_RIBBON_FAST_WINDOW = 30
HASH_RIBBON_SLOW_WINDOW = 60

# Electricity tariffs (USD/kWh) for the mining cost models. A range is published because
# miners do not pay one global rate.
ELECTRICITY_TARIFFS_USD_PER_KWH = (0.03, 0.04, 0.05, 0.06, 0.07)
ELECTRICITY_BASE_TARIFF_USD_PER_KWH = 0.05

SATS_PER_BTC = 100_000_000

# =============================================================================
# EXTERNAL DATA SOURCES
# =============================================================================

# Coin Metrics monthly miner efficiency
MINER_DATA_SHEET_URL = "https://docs.google.com/spreadsheets/d/1GXaY6XE2mx5jnCu5uJFejwV95a0gYDJYHtDE0lmkGeA/edit?usp=sharing"

# Annual series published in annual_reference_data.csv
FRED_MEDIAN_INCOME_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=MEHOINUSA646N"
WORLD_BANK_INDICATOR_URL = "https://api.worldbank.org/v2/country/WLD/indicator/{code}"
# World Bank indicator code -> published series name
WORLD_BANK_INDICATORS = {
    "IT.NET.USER.ZS": "world_internet_users_pct",
    "SP.POP.TOTL": "world_population",
}

# The published release. A failed annual fetch reuses that series from it, and the ETF
# tables carry their history from it (read locally in the release workflow).
RELEASE_BASE_URL = "https://secretsatoshis.github.io/Bitcoin-Report-Library/csv"


# =============================================================================
# API CONFIGURATION
# =============================================================================

# HTTP request timeout, seconds
API_TIMEOUT = 30


# =============================================================================
# INVESTOR SENTIMENT
# =============================================================================

# Market sentiment label: the NUPL emotion-cycle zone of the 7-day average NUPL, averaged
# so one day's move cannot flip it. Entries are (upper bound, label).
NUPL_SENTIMENT_ZONES = [
    (0.0, "Capitulation"),
    (0.25, "Hope / Fear"),
    (0.5, "Optimism / Anxiety"),
    (0.75, "Belief / Denial"),
    (float("inf"), "Euphoria / Greed"),
]
NUPL_SENTIMENT_WINDOW_DAYS = 7

# Valuation label from `power_law_price_multiple`, banded at -1, 0, +1 and +2 standard
# deviations of the multiple's log10 spread since 2015 (0.2388 at the last review). The
# thresholds are fixed; re-check them yearly and bump POWER_LAW_BANDS_AS_OF.
POWER_LAW_VALUATION_BANDS = [
    (0.58, "Undervalued"),
    (1.00, "Below Fair Value"),
    (1.73, "Above Fair Value"),
    (3.00, "Overvalued"),
    (float("inf"), "Extremely Overvalued"),
]
