"""One reader per US spot bitcoin ETF, each returning today's published position.

Funds that publish their past also have a history reader returning daily rows of
date, shares_outstanding, nav and net_assets, plus index_price where the fund publishes the
bitcoin price its NAV uses (HODL, ARKB). Funds that publish only their past NAV have a NAV
reader returning date and nav.
"""
from __future__ import annotations

import csv
import html
import io
import json
import math
import os
import re
import subprocess
import tempfile
import threading
import warnings
import zipfile
from functools import wraps
from pathlib import Path

import numpy as np
import pandas as pd

from .common import (
    CHROME_HEADERS, Snapshot, excel_date, get, iso_date, number, post_json,
    previous_us_trading_day, spreadsheet2003_rows, xlsx_rows,
)

HERE = Path(__file__).resolve().parent

_CACHED_FUNCTIONS: list = []


def _per_run_cache(fn):
    """Thread-safe per-run cache so current + history readers share one HTTP download."""
    lock = threading.Lock()
    store: dict = {}

    @wraps(fn)
    def wrapper(*args):
        with lock:
            if args not in store:
                store[args] = fn(*args)
            return store[args]

    def cache_clear():
        with lock:
            store.clear()

    wrapper.cache_clear = cache_clear
    _CACHED_FUNCTIONS.append(wrapper)
    return wrapper


def clear_caches() -> None:
    """Clear all per-run ETF download caches (called at the start of each collect run)."""
    for fn in _CACHED_FUNCTIONS:
        fn.cache_clear()

# Provisional USD flows from The Commoner Bitcoin ETF Tracker by TFTC. Its licenseNote
# distinguishes TFTC's work from the underlying SoSoValue and Farside figures.
PROVISIONAL_FLOWS = "https://www.tftc.io/bitcoin-etf-flows/data.json"
IBIT_HOLDINGS = "https://www.ishares.com/us/products/333011/ishares-bitcoin-trust-etf/latest-holdings.csv"
IBIT_DOWNLOAD = ("https://www.blackrock.com/varnish-api/blk-one01-product-data/product-data/api/v1/"
                 "get-fund-document?appType=PRODUCT_PAGE&appSubType=ISHARES&targetSite=us-ishares"
                 "&locale=en_US&portfolioId=333011&component=fundDownload&userType=individual")
GRAYSCALE = {
    "GBTC": "https://reporting-prod-20231113144948145500000003.s3.us-east-1.amazonaws.com/product-performance/672e88c7-dac6-4fcd-9069-18eef01a2c73.xlsx",
    "BTC": "https://reporting-prod-20231113144948145500000003.s3.amazonaws.com/product-performance/9ba286d6-3067-4153-b430-81d9d7a25696.xlsx",
}
FBTC_DOCUMENTS = ("https://fundresearch.fidelity.com/prospectus/eproredirect?clientId=Fidelity"
                  "&applicationId=MFL&securityIdType=CUSIP&critical=N&securityId=315948109")
FBTC_PDF = ("https://www.actionsxchangerepository.fidelity.com/ShowDocument/documentPDF.htm?clientId=Fidelity"
            "&applicationId=MFL&securityId=315948109&docType=DALY&docFormat=pdf&securityIdType=CUSIP"
            "&collectionId={collection_id}&docName=FBTC_Holdings.pdf&criticalIndicator=Y&pdfReaderStatus=Y")
BITB_PAGE = "https://bitbetf.com/"
# Same trust (CIK 1869699). Keep ARKB as the release key across the ticker change.
# https://www.21shares.com/en-us/products-us/tbit
ARKB_DETAILS = "https://api.secondary.21shares.com/api/product_details/TBIT"
ARKB_HISTORY = "https://api.secondary.21shares.com/api/product_valuation_history/TBIT"
HODL_HOLDINGS = "https://www.vaneck.com/Main/HoldingsBlock/GetDataset/?blockId=348327&pageId=243755&ticker=HODL"
HODL_HISTORY = "https://www.vaneck.com/us/en/investments/bitcoin-etf-hodl/downloads/fundhistoprices/"
# Product paths published by Eaton Vance, Morgan Stanley Investment Management's
# fund site, at /products/etfs/digital-assets/morgan-stanley-bitcoin-trust.html.
MSBT_EATON_VANCE = "https://www.eatonvance.com/im/json/imwebdata/data/product/EF/100761/"
MSBT_DATA = "https://www.morganstanley.com/im/json/imwebdata/data/product/EF/100761/"
BRRR_WIDGETS = ("https://www-api.coinshares.com/api/v2/Widgets?ApiKey=094DA478-140C-4E3E-B394-7A19BBE8326B"
                "&names=VALKYRIE_HOLDINGS_BRRR,VALKYRIE_DAILY_BRRR")
EZBC_API = "https://www.franklintempleton.com/api/pds/price-and-performance"
EZBC_VARIABLES = {"productId": "39639", "countryCode": "US", "languageCode": "en_US", "shareClassCode": "SINGLCLASS"}
BTCO_API = "https://dng-api.invesco.com/cache/v1/accounts/en_US/shareclasses/46091J101"
BTCO_DETAILS = f"{BTCO_API}?expand=nav&idType=cusip&variationType=fundDetails&productType=ETF"
BTCO_HOLDINGS = f"{BTCO_API}/holdings/fund?idType=cusip&productType=ETF"
BTCO_PRICES = (f"{BTCO_API}/prices?idType=cusip&variationType=priceListing&productType=ETF"
               "&productSubType=ETF-Non-40%20Act")
BTCW_PAGE = "https://www.wisdomtree.com/us/products/crypto/btcw"
BTCW_FLOWS = "https://www.wisdomtree.com/-/media/us-media-files/xls/irwebsite_inflows.xlsx"
BTCW_AUM = "https://www.wisdomtree.com/-/media/us-media-files/xls/irwebsite_aum.xlsx"
BTCW_FLOW_BASIS = "WisdomTree reported flow"


# --------------------------------------------------------------------------- IBIT

@_per_run_cache
def _ibit_historical() -> list[list[str]]:
    return spreadsheet2003_rows(get(IBIT_DOWNLOAD).content, "Historical")


def ibit_current() -> Snapshot:
    rows = list(csv.reader(io.StringIO(get(IBIT_HOLDINGS).text)))
    meta = {row[0]: row[1] for row in rows if len(row) >= 2}
    header = next(i for i, row in enumerate(rows) if row and row[0] == "Ticker")
    columns = rows[header]
    bitcoin = next(dict(zip(columns, row)) for row in rows[header + 1:] if row and row[0] == "BTC")
    as_of = iso_date(meta["Fund Holdings as of"], "%b %d, %Y")
    nav_row = next((row for row in _ibit_historical()[1:] if row and iso_date(row[0], "%b %d, %Y") == as_of), None)
    return Snapshot("IBIT", as_of, number(bitcoin["Quantity"]), IBIT_HOLDINGS,
                    shares_outstanding=number(meta["Shares Outstanding"]),
                    nav=number(nav_row[1]) if nav_row is not None else None,
                    net_assets=number(bitcoin["Market Value"]))


def ibit_history() -> pd.DataFrame:
    # Rows before the fund's first NAV carry "--" placeholders.
    rows = [row for row in _ibit_historical()[1:] if row and row[0] and row[1] not in ("", "--") and row[3] not in ("", "--")]
    frame = pd.DataFrame({
        "date": [iso_date(row[0], "%b %d, %Y") for row in rows],
        "nav": [number(row[1]) for row in rows],
        "shares_outstanding": [number(row[3]) for row in rows],
    })
    frame["net_assets"] = frame["nav"] * frame["shares_outstanding"]
    return frame


# --------------------------------------------------------------------------- Grayscale (GBTC, BTC)

@_per_run_cache
def _grayscale(fund: str) -> tuple[list[list], list[list]]:
    content = get(GRAYSCALE[fund]).content
    return xlsx_rows(content, "Daily Performance"), xlsx_rows(content, "Holdings")


def grayscale_current(fund: str) -> Snapshot:
    daily, holdings = _grayscale(fund)
    head = daily[0]
    latest = dict(zip(head, daily[1]))
    per_share = dict(zip(holdings[0], holdings[1]))
    as_of = excel_date(per_share["Date"])
    if excel_date(latest["Date"]) != as_of:
        raise ValueError(f"{fund}: holdings dated {as_of} but performance dated {excel_date(latest['Date'])}")
    shares = number(latest["Shares Outstanding"])
    btc_per_share = number(per_share["Asset/Share"])
    return Snapshot(fund, as_of, shares * btc_per_share, GRAYSCALE[fund], shares_outstanding=shares,
                    btc_per_share=btc_per_share, nav=number(latest["NAV Per Share"]), net_assets=number(latest["AUM"]))


def grayscale_history(fund: str) -> pd.DataFrame:
    daily, _ = _grayscale(fund)
    head = daily[0]
    records = [dict(zip(head, row)) for row in daily[1:] if row and row[0]]
    return pd.DataFrame({
        "date": [excel_date(r["Date"]) for r in records],
        "nav": [number(r["NAV Per Share"]) for r in records],
        "shares_outstanding": [number(r["Shares Outstanding"]) for r in records],
        "net_assets": [number(r["AUM"]) for r in records],
    })


# --------------------------------------------------------------------------- FBTC

def _match_first(text: str, patterns: tuple[str, ...], field: str) -> re.Match:
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match is not None:
            return match
    snippet = re.sub(r"\s+", " ", text).strip()[:200]
    raise ValueError(f"FBTC PDF: could not parse {field} (excerpt: {snippet!r})")


def _fbtc_pdf_url() -> str:
    """Resolve the daily holdings link anew. Old collection IDs still serve valid, stale PDFs."""
    redirect = re.search(
        r"""https://www\.actionsxchangerepository\.fidelity\.com/ShowDocument/ComplianceEnvelope\.htm\?[^"'\s<>]+""",
        get(FBTC_DOCUMENTS).text,
    )
    if not redirect:
        raise ValueError("FBTC: Fidelity document menu missing")
    menu = get(html.unescape(redirect[0])).text
    match = re.search(
        r"getDocumentMenu\(\s*'Fidelity',\s*'MFL',\s*'DALY',[^)]*?'CUSIP',\s*'(\d+)',"
        r"[^)]*?'FBTC_Holdings\.pdf'", menu,
    )
    if not match:
        raise ValueError("FBTC: daily holdings document missing")
    return FBTC_PDF.format(collection_id=match[1])


def fbtc_current() -> Snapshot:
    url = _fbtc_pdf_url()
    with tempfile.NamedTemporaryFile(suffix=".pdf") as handle:
        handle.write(get(url).content)
        handle.flush()
        proc = subprocess.run(["pdftotext", "-layout", handle.name, "-"], capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"FBTC pdftotext failed (exit {proc.returncode}): {proc.stderr.strip()[:200]}")
        text = proc.stdout
    if not text.strip():
        raise ValueError("FBTC PDF: pdftotext produced empty output")
    date_match = _match_first(
        text,
        (
            r"Holding\s+as\s+of[:\s]+(\S+)",
            r"As\s+of[:\s]+(\d{1,2}-[A-Za-z]{3}-\d{2,4}|\d{1,2}/\d{1,2}/\d{2,4})",
        ),
        "as-of date",
    )
    raw_date = date_match.group(1).strip().rstrip(",.")
    as_of = iso_date(raw_date.title(), "%d-%b-%y", "%d-%b-%Y", "%m/%d/%Y", "%Y-%m-%d")

    shares_match = _match_first(
        text,
        (
            r"Current\s+Shares\s+Outstanding[:\s]+([\d,]+(?:\.\d+)?)",
            r"Shares\s+Outstanding[:\s]+([\d,]+(?:\.\d+)?)",
        ),
        "shares outstanding",
    )
    shares = number(shares_match.group(1))

    bitcoin = _match_first(
        text,
        (
            r"BITCOIN\s+Crypto\s+Asset\s+US\s+Dollar\s+([\d.,]+)\s+\$\s*([\d.,]+)",
            r"BITCOIN\b[^\n]*?\b([\d,]+\.\d+)\s+\$?\s*([\d,]+\.\d+)",
        ),
        "bitcoin holding",
    )
    btc_qty = number(bitcoin.group(1))
    btc_mv = number(bitcoin.group(2))

    total_match = re.search(r"Total[:\s]+\$\s*([\d.,]+)", text, re.IGNORECASE)
    total = number(total_match.group(1)) if total_match is not None else btc_mv
    if not (shares > 0 and btc_qty > 0 and total > 0):
        raise ValueError("FBTC PDF: expected positive holdings, shares and assets")
    return Snapshot("FBTC", as_of, btc_qty, url, shares_outstanding=shares,
                    nav=total / shares, net_assets=total)


# --------------------------------------------------------------------------- BITB

def _bitb_json(page: str, *keys: str, expect: type | tuple[type, ...] | None = None):
    """Extract a JSON field from either raw HTML or Next.js RSC-escaped script payloads."""
    candidates = [page]
    if '\\"' in page:
        candidates.append(page.replace('\\\\"', '"').replace('\\"', '"'))
    decoder = json.JSONDecoder()
    for text in candidates:
        for key in keys:
            marker = f'"{key}":'
            pos = 0
            while True:
                start = text.find(marker, pos)
                if start < 0:
                    break
                pos = start + len(marker)
                try:
                    value, _ = decoder.raw_decode(text, pos)
                except json.JSONDecodeError:
                    continue
                if expect is None or isinstance(value, expect):
                    return value
    raise ValueError(f"page data has no {keys[0]!r}")


@_per_run_cache
def _bitb_page() -> str:
    return get(BITB_PAGE, headers={"User-Agent": CHROME_HEADERS["User-Agent"]}).text


def bitb_current() -> tuple[Snapshot, list[dict]]:
    page = _bitb_page()
    holdings = _bitb_json(page, "holdings", expect=dict)
    bitcoin = next(
        item for item in holdings["basket"]
        if (item.get("name") or item.get("companyName")) == "BITCOIN"
    )
    # The new product page omits wallet disclosures. They are supplemental
    # and can have a different cutoff from the published investment book.
    try:
        wallets = _bitb_json(page, "walletBalances", expect=list)
    except ValueError:
        wallets = []
    as_of = iso_date(holdings["asOfDate"], "%Y-%m-%d")
    btc_held = float(bitcoin["assetInTrust"] if "assetInTrust" in bitcoin else bitcoin["shares"])
    btc_per_share = float(bitcoin["assetPerShare"]) if bitcoin.get("assetPerShare") else None
    shares = (
        round(btc_held / btc_per_share)
        if btc_per_share and btc_per_share > 0
        else float(_bitb_json(page, "sharesOutstanding", expect=(int, float)))
    )
    if not (math.isfinite(btc_held) and math.isfinite(shares) and shares > 0):
        raise ValueError("BITB: invalid holdings or shares outstanding")
    # A separately dated price card may be a session behind. Match by date,
    # and never substitute the gross BTC market value for the fund's NAV.
    nav = None
    try:
        history = bitb_nav_history()
        same_day = history.loc[history["date"] == as_of, "nav"]
        if len(same_day) == 1:
            nav = float(same_day.iloc[0])
    except (KeyError, ValueError, TypeError, IndexError):
        # The independent NAV reader reports a missing or malformed chart.
        pass
    snapshot = Snapshot(
        "BITB",
        as_of,
        btc_held,
        BITB_PAGE,
        shares_outstanding=float(shares),
        btc_per_share=btc_per_share,
        nav=nav,
        net_assets=nav * shares if nav is not None else None,
    )
    if wallets:
        active = [w for w in wallets if isinstance(w, dict) and w.get("active")]
        if all(isinstance(w.get("balance"), (int, float)) for w in active):
            wallet_total = sum(w["balance"] for w in active)
            snapshot.note = f"{len(active)} custody addresses holding {wallet_total:,.8f} BTC"
    return snapshot, wallets


def bitb_nav_history() -> pd.DataFrame:
    """Daily NAV from the page's chart data (handles both RSC UTC objects and legacy NY arrays)."""
    page = _bitb_page()
    try:
        points = _bitb_json(page, "navSeries", expect=list)
        # New format uses UTC midnight. Converting it to New York time would
        # move each valuation back a day, including Mondays onto Sundays.
        utc_series = True
    except ValueError:
        points = _bitb_json(page, "navMarketPrice", "navAndMarketPrice", expect=dict)["chart"]["nav"]
        utc_series = False
    if not points:
        raise ValueError("BITB: no NAV observations")
    if points and isinstance(points[0], dict):
        stamps = pd.to_datetime([point["t"] for point in points], unit="ms", utc=True)
        navs = [float(point["v"]) for point in points]
    else:
        stamps = pd.to_datetime([point[0] for point in points], unit="ms", utc=True)
        if not utc_series:
            stamps = stamps.tz_convert("America/New_York")
        navs = [float(point[1]) for point in points]
    if stamps.hasnans or not all(math.isfinite(v) and v > 0 for v in navs):
        raise ValueError("BITB: invalid NAV observation")
    frame = pd.DataFrame({"date": stamps.strftime("%Y-%m-%d"), "nav": navs}).drop_duplicates()
    if frame["date"].duplicated().any():
        raise ValueError("BITB: conflicting NAV values for a single session")
    return frame.sort_values("date").reset_index(drop=True)


# --------------------------------------------------------------------------- ARKB

def arkb_current() -> Snapshot:
    """21Shares dates these holdings by valuation, unlike the retired ARK CSV."""
    product = get(ARKB_DETAILS).json()["data"]
    if product["ticker"] != "TBIT" or product["currency"]["short_name"] != "USD":
        raise ValueError("TBIT: unexpected product or currency")
    bitcoin = [row for row in product["constituents"] if row.get("ticker") == "BTC"]
    if len(bitcoin) != 1:
        raise ValueError("TBIT: expected a single bitcoin constituent")
    as_of = iso_date(product["valuation_date"], "%Y-%m-%d")
    coins = float(bitcoin[0]["quantity"])
    shares = float(product["total_units_outstanding"])
    nav = float(product["nav_per_unit"])
    assets = float(product["total_nav"])
    if not all(math.isfinite(v) and v > 0 for v in (coins, shares, nav, assets)):
        raise ValueError("TBIT: invalid holdings or valuation")
    if not math.isclose(assets / shares, nav, abs_tol=0.00501):
        raise ValueError("TBIT: per-unit NAV does not match total NAV and shares")
    return Snapshot("ARKB", as_of, coins, ARKB_DETAILS, shares_outstanding=shares,
                    nav=nav, net_assets=assets, note="21Shares TBIT valuation-date holdings")


def arkb_history() -> pd.DataFrame:
    """21Shares' daily valuation record: units outstanding, total NAV and the index price."""
    rows = [row for row in get(ARKB_HISTORY).json()["data"]
            if row.get("total_nav") and row.get("total_units_outstanding") and row.get("index")]
    frame = pd.DataFrame({
        "date": [row["valuation_date"] for row in rows],
        "nav": [float(row["nav_per_share"]) for row in rows],
        "shares_outstanding": [float(row["total_units_outstanding"]) for row in rows],
        "net_assets": [float(row["total_nav"]) for row in rows],
        "index_price": [float(row["index"]) for row in rows],
    }).sort_values("date").reset_index(drop=True)
    # The per-unit field occasionally repeats a stale observation. Trust AUM
    # divided by units only when the result tracks the surrounding BTC per
    # share at this fund's own index. Otherwise keep a gap for reconciliation.
    implied = frame.net_assets / frame.shares_outstanding
    discrepancy = (implied - frame.nav).abs() > 0.006
    per_coin = implied / frame.index_price
    typical = per_coin.where(~discrepancy).rolling(9, center=True, min_periods=2).median()
    supported = (per_coin / typical - 1).abs() < 0.002
    frame.loc[discrepancy & supported, "nav"] = implied
    unresolved = discrepancy & ~supported
    if unresolved.any():
        warnings.warn("TBIT: omitted inconsistent valuations without benchmark confirmation",
                      RuntimeWarning, stacklevel=2)
    return frame.loc[~unresolved].reset_index(drop=True)


# --------------------------------------------------------------------------- HODL

def _basket_shares(frame: pd.DataFrame, basket: int | pd.Series, nav_tolerance: float) -> pd.Series:
    """Infer shares only if the disclosed assets and rounded NAV imply a unique basket count.

    The raw quotient wiggles with NAV rounding even on days with no creations.
    The bounds allow for AUM rounded to cents. Leave uncertain counts missing.
    """
    assets, nav = frame["net_assets"], frame["nav"]
    nav = nav.where(nav > nav_tolerance)
    lower = np.ceil((assets - 0.005) / (nav + nav_tolerance) / basket)
    upper = np.floor((assets + 0.005) / (nav - nav_tolerance) / basket)
    valid = np.isfinite(lower) & (lower == upper) & (lower > 0)
    if not valid.all():
        warnings.warn(f"Ambiguous ETF basket counts on {int((~valid).sum())} observations",
                      RuntimeWarning, stacklevel=2)
    return (lower * basket).where(valid)


def hodl_current() -> Snapshot:
    data = get(HODL_HOLDINGS, headers={"User-Agent": CHROME_HEADERS["User-Agent"]}).json()
    bitcoin = next(h for h in data["Holdings"] if h["HoldingName"] == "Bitcoin")
    return Snapshot("HODL", data["AsOfDate"][:10], number(bitcoin["Shares"]), HODL_HOLDINGS,
                    net_assets=number(bitcoin["MV"]), note="custody quantity, whole coins")


def hodl_history() -> pd.DataFrame:
    response = get(HODL_HISTORY, headers={"User-Agent": CHROME_HEADERS["User-Agent"]})
    sheet = xlsx_rows(response.content, _first_sheet(response.content))
    head = next(i for i, row in enumerate(sheet) if row and row[0] == "Date")
    records = [dict(zip(sheet[head], row)) for row in sheet[head + 1:] if row and row[0]]
    frame = pd.DataFrame({
        "date": [iso_date(r["Date"], "%m/%d/%Y") for r in records],
        "nav": [number(r["NAV"]) for r in records],
        "net_assets": [number(r["AUM"]) for r in records],
        "index_price": [number(r["Index Level"]) for r in records],
        "traded": [r.get("Volume") not in (None, "", "--") for r in records],
    })
    # VanEck's 10-K (CIK 1838028): 50k baskets until March 4, 2024, then 25k.
    # Ignore pre-launch seed positions. The issuer's four-place NAV can be
    # double-rounded through five places (maximum error 0.000055).
    frame = frame.loc[frame["date"] >= "2024-01-10"].copy()
    basket = frame["date"].lt("2024-03-04").map({True: 50_000, False: 25_000})
    frame["shares_outstanding"] = _basket_shares(frame, basket, 0.000055)
    return frame


def _first_sheet(content: bytes) -> str:
    workbook = zipfile.ZipFile(io.BytesIO(content)).read("xl/workbook.xml").decode()
    match = re.search(r'<(?:\w+:)?sheet\b[^>]*\bname="([^"]+)"', workbook)
    if match is None:
        raise ValueError("xlsx workbook has no named sheet")
    return match.group(1)


# --------------------------------------------------------------------------- MSBT

def _msbt_document(path: str, *, optional: bool = False) -> tuple[dict, str]:
    """Use the issuer's public Eaton Vance distribution and the original MSIM feed."""
    from requests import RequestException

    for base in (MSBT_EATON_VANCE, MSBT_DATA):
        url = base + path
        try:
            payload = get(url, timeout=15, attempts=2).json()
            if not isinstance(payload, dict):
                raise ValueError("expected JSON object")
            doc = payload.get("en", payload)
            if not isinstance(doc, dict) or not doc:
                raise ValueError("empty or invalid MSBT product document")
            if (str(doc.get("id", "100761")) != "100761"
                    or str(doc.get("fundTicker", "MSBT")).strip() != "MSBT"):
                raise ValueError("incorrect fund identity")
            return doc, url
        except (RequestException, ValueError) as error:
            if base == MSBT_EATON_VANCE:
                continue
            if not optional:
                raise ValueError(f"MSBT {path} unavailable from both publishers: {error}") from error
            warnings.warn(f"MSBT {path} unavailable: {error}", RuntimeWarning, stacklevel=2)
    return {}, ""


def _msbt_date(*documents: dict) -> str | None:
    """All dates supplied for the observation must agree."""
    dates = {iso_date(raw, "%m/%d/%Y", "%Y-%m-%d", "%b %d, %Y", "%m-%d-%Y")
             for doc in documents if isinstance(doc, dict)
             for key in ("effectiveDate", "effective_date", "asOfDate", "asofDate", "navAsOfDate", "navCurrentDate")
             if (raw := doc.get(key)) and str(raw).strip() != "--"}
    return dates.pop() if len(dates) == 1 else None


def _msbt_usd(doc: dict) -> tuple[dict, dict]:
    classes = doc.get("shareClasses") or []
    if len(classes) != 1 or classes[0].get("ccy", "USD") != "USD":
        raise ValueError("MSBT expected a single USD share class")
    currencies = [c for c in classes[0].get("currencies", []) if c.get("id", "USD") == "USD"]
    if len(currencies) != 1:
        raise ValueError("MSBT expected one USD series")
    return classes[0], currencies[0]


def _msbt_optional_number(raw) -> float | None:
    if raw is None or str(raw).strip() in ("", "--", "-"):
        return None
    value = number(raw)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("MSBT expected a positive number")
    return value


def msbt_current() -> Snapshot:
    holdings, holdings_url = _msbt_document("chart/etfTradeDateHoldingsCurrent.json")
    bitcoin = [row for row in holdings.get("holdings") or [] if isinstance(row, dict)
               and str(row.get("securityDescription") or row.get("securityName") or row.get("ticker")
                       or "").strip().upper() in {"BITCOIN", "BTC"}]
    if len(bitcoin) != 1:
        raise ValueError("MSBT expected exactly one BITCOIN row")
    row = bitcoin[0]
    as_of = _msbt_date(holdings, row)
    if not as_of or as_of != _msbt_date(holdings):
        raise ValueError("MSBT missing or conflicting holdings dates")
    qty = _msbt_optional_number(row.get("quantity") if row.get("quantity") is not None else row.get("shares"))
    if qty is None:
        raise ValueError("MSBT bitcoin holding missing quantity")

    # Pricing and assets can lag a freshly published BTC position. Do not join
    # those files by arrival date, or discard the position if either is offline.
    nav = shares = total = None
    fine_nav = False
    pricing, _ = _msbt_document("detail/en-pricing.json", optional=True)
    if pricing:
        try:
            cls, currency = _msbt_usd(pricing)
            prices = currency["pricings"]
            if _msbt_date(prices, currency, cls, pricing, pricing.get("dateControl")) == as_of:
                precise = _msbt_optional_number(prices.get("nav6f"))
                nav = precise or _msbt_optional_number(prices.get("nav2f") or prices.get("nav"))
                fine_nav = precise is not None
                count = _msbt_optional_number(prices.get("outstandingShares"))
                if count is not None and count.is_integer():
                    shares = count
        except (ValueError, TypeError, AttributeError, KeyError) as error:
            warnings.warn(f"MSBT pricing fields skipped: {error}", RuntimeWarning, stacklevel=2)
    assets, _ = _msbt_document("detail/en-netAsset.json", optional=True)
    if assets:
        try:
            asset = assets.get("netAsset", assets)
            if (asset.get("ccy", "USD") == "USD" and asset.get("denominator", "million") == "million"
                    and _msbt_date(asset, assets) == as_of):
                millions = _msbt_optional_number(asset.get("value2f"))
                if millions:
                    total = millions * 1e6
        except (ValueError, TypeError, AttributeError) as error:
            warnings.warn(f"MSBT net assets skipped: {error}", RuntimeWarning, stacklevel=2)

    # The decimal millions display can be truncated. Prefer direct shares and
    # six-place NAV. Use the basket inference only if the share count is absent.
    note = ""
    if shares and fine_nav:
        if total is not None and abs(shares * nav - total) > 10_000 + 0.0000005 * shares:
            raise ValueError("MSBT outstanding shares and NAV disagree with dated assets")
        total = shares * nav
        note = "issuer outstanding shares × six-decimal NAV"
    elif not shares and total and fine_nav:
        candidate = round(total / nav / 10_000) * 10_000
        if candidate > 0 and abs(candidate * nav - total) <= 5_000 + 0.0000005 * candidate:
            shares = candidate
            note = "shares inferred from rounded net assets and NAV"
    return Snapshot("MSBT", as_of, qty, holdings_url, shares_outstanding=shares,
                    nav=nav, net_assets=total, note=note)


def msbt_nav_history() -> pd.DataFrame:
    doc, _ = _msbt_document("chart/historicalNav.json")
    _, currency = _msbt_usd(doc)
    series = currency.get("series") or {}
    dates, navs = series.get("category"), series.get("data")
    if not isinstance(dates, list) or not dates or not isinstance(navs, list) or len(dates) != len(navs):
        raise ValueError("MSBT missing or mismatched daily NAV history")
    # The published series contains a zero marker on May 11, 2026. Keep a
    # hole on the affected date rather than treating a placeholder as a price.
    frame = pd.DataFrame({"date": [iso_date(d, "%m/%d/%Y", "%Y-%m-%d") for d in dates],
                          "nav": [number(v) for v in navs]})
    if frame.date.duplicated().any() or not np.isfinite(frame.nav).all() or frame.nav.lt(0).any():
        raise ValueError("MSBT duplicate date or invalid NAV")
    frame = frame.loc[frame.nav.gt(0)]
    if frame.empty:
        raise ValueError("MSBT no positive NAV observations")
    cutoff = _msbt_date(doc.get("dateControl"))
    if cutoff and frame.date.max() > cutoff:
        raise ValueError("MSBT NAV history extends beyond the issuer's pricing date")
    return frame.sort_values("date").reset_index(drop=True)


# --------------------------------------------------------------------------- BRRR

def brrr_current() -> Snapshot:
    widgets = get(BRRR_WIDGETS, headers={"Referer": "https://coinshares.com/"}).json()
    meta = {}
    for widget in widgets:
        for section in widget["sections"]:
            values = {m["key"]: m["value"] for m in section["meta"]}
            if values.get("securityname") == "BITCOIN" or section["type"] == "VALKYRIE_PERFORMANCE_DAILY":
                meta.update(values)
    # CoinShares stamps the basket with its effective trading day and the
    # performance widget with the previous close. Do not merge stale widgets.
    published = iso_date(meta["date"], "%Y/%m/%d", "%Y-%m-%d")
    as_of = iso_date(meta["RateDate"], "%Y-%m-%d")
    if previous_us_trading_day(published).date().isoformat() != as_of:
        raise ValueError("BRRR: basket and NAV do not describe the same close")
    return Snapshot("BRRR", as_of, number(meta["shares"]), BRRR_WIDGETS,
                    shares_outstanding=number(meta["sharesoutstanding"]), nav=number(meta["NAV"]),
                    net_assets=number(meta["netassets"]))


# --------------------------------------------------------------------------- EZBC

EZBC_FACTS = ("query FundFact($productId: String!, $countryCode: String!, $shareClassCode: String!, "
              "$languageCode: String!) { FundFact(fundid: $productId, shareclasscode: $shareClassCode, "
              "countrycode: $countryCode, languagecode: $languageCode) { elemnamestd elemvalue asofdatestd } }")
EZBC_PRICES = ("query PricingDetails($productId: String!, $countryCode: String!, $languageCode: String!, "
               "$shareClassCode: String!) { PricesHistory(fundid: $productId, shareclasscode: $shareClassCode, "
               "countrycode: $countryCode, languagecode: $languageCode) { prices { asofdatestd navstd "
               "totalnetassets } } }")


@_per_run_cache
def _ezbc_prices() -> list[dict]:
    data = post_json(f"{EZBC_API}?op=PricingDetails&id=4", {"query": EZBC_PRICES, "variables": EZBC_VARIABLES,
                                                            "operationName": "PricingDetails"})["data"]
    history = data["PricesHistory"]
    return (history[0] if isinstance(history, list) else history)["prices"]


def ezbc_current() -> Snapshot:
    facts = post_json(f"{EZBC_API}?op=FundFact&id=2", {"query": EZBC_FACTS, "variables": EZBC_VARIABLES,
                                                       "operationName": "FundFact"})["data"]["FundFact"]
    fact = {row["elemnamestd"]: row for row in facts}
    as_of = fact["BITCOIN_IN_FUND"]["asofdatestd"]
    if fact["SHARES_OUTSTANDING"]["asofdatestd"] != as_of:
        raise ValueError("EZBC: bitcoin and shares outstanding are dated differently")
    price = next((p for p in _ezbc_prices() if p["asofdatestd"] == as_of), None)
    return Snapshot("EZBC", as_of, number(fact["BITCOIN_IN_FUND"]["elemvalue"]), f"{EZBC_API}?op=FundFact",
                    shares_outstanding=number(fact["SHARES_OUTSTANDING"]["elemvalue"]),
                    nav=number(price["navstd"]) if price else None,
                    net_assets=number(price["totalnetassets"]) if price else None)


def ezbc_history() -> pd.DataFrame:
    prices = [p for p in _ezbc_prices() if p.get("navstd") and p.get("totalnetassets")]
    frame = pd.DataFrame({
        "date": [p["asofdatestd"] for p in prices],
        "nav": [number(p["navstd"]) for p in prices],
        "net_assets": [number(p["totalnetassets"]) for p in prices],
    })
    # Franklin's 10-Q (CIK 1992870): 50k shares per creation unit, NAV in cents.
    frame["shares_outstanding"] = _basket_shares(frame, 50_000, 0.005)
    return frame


# --------------------------------------------------------------------------- BTCO

@_per_run_cache
def _btco_response(url, read) -> dict:
    """Use the same dated payload for the position and outstanding-share readers."""
    return read(url).json()


def _btco_positive(value, name):
    try:
        result = float(value)
    except (ValueError, TypeError, OverflowError):
        result = np.nan
    if isinstance(value, bool) or not np.isfinite(result) or result <= 0:
        raise ValueError(f"BTCO: invalid {name}")
    return result


def _btco_observation(details, *, require_identity):
    from .common import is_us_trading_day

    prices = _btco_response(BTCO_PRICES, get)
    for item, currency_key in ((details, "currencyCode"), (prices, "currency")):
        if item.get("cusip", None if require_identity else "46091J101") != "46091J101":
            raise ValueError("BTCO: unexpected CUSIP")
        if item.get(currency_key, None if require_identity else "USD") != "USD":
            raise ValueError("BTCO: expected USD")
    # On holidays the publication date can advance beyond the actual NAV date.
    as_of = iso_date(details.get("effectiveBusinessDate") or details["effectiveDate"], "%Y-%m-%d")
    if (as_of != prices["effectiveDate"] or details.get("shareclassTotalNetAssetsEffectiveDate") != as_of
            or not is_us_trading_day(as_of)):
        raise ValueError("BTCO: holdings and prices are dated differently")
    shares = _btco_positive(prices.get("sharesOutstanding"), "shares")
    nav = _btco_positive(prices.get("nav"), "NAV")
    assets = _btco_positive(details.get("shareclassTotalNetAssets"), "assets")
    # Sponsor NAV is rounded to six decimals and assets to cents. An out-of-sync
    # share count can otherwise create a fictitious subscription or redemption.
    if not shares.is_integer() or abs(shares * nav - assets) > shares * 0.0000005 + 0.005001:
        raise ValueError("BTCO: shares times NAV does not reconcile with reported assets")
    return {"fund": "BTCO", "date": as_of, "shares_outstanding": shares, "nav": nav,
            "net_assets": assets, "source": BTCO_PRICES}


def btco_share_observation() -> dict:
    """Dated issuer shares and NAV, even when Invesco omits its crypto quantity."""
    return _btco_observation(_btco_response(BTCO_DETAILS, get), require_identity=True)


def btco_current() -> Snapshot:
    details = _btco_response(BTCO_DETAILS, get)
    if details.get("units") is not None:
        units = _btco_positive(details["units"], "BTC quantity")
        obs = _btco_observation(details, require_identity=False)
        source = BTCO_DETAILS
    else:
        # Invesco removed total crypto units from the summary. The standard
        # portfolio feed reports physical BTC and a separate cash line.
        portfolio = _btco_response(BTCO_HOLDINGS, get)
        matches = [row for row in portfolio.get("holdings", [])
                   if row.get("cusip") == "IVZBTCUSD" and row.get("issuerName") == "PHYSICAL BITCOIN"
                   and row.get("securityTypeCode") == "CDTY" and row.get("currency") == "USD"]
        if len(matches) != 1 or portfolio.get("cusip") != "46091J101":
            raise ValueError("BTCO: Invesco supplied no BTC quantity with a unique fund and asset identity")
        units = _btco_positive(matches[0].get("units"), "BTC quantity")
        obs = _btco_observation(details, require_identity=True)
        if (portfolio.get("effectiveBusinessDate") or portfolio.get("effectiveDate")) != obs["date"]:
            raise ValueError("BTCO: portfolio and NAV are dated differently")
        source = BTCO_HOLDINGS
    return Snapshot("BTCO", obs["date"], units, source,
                    shares_outstanding=obs["shares_outstanding"], nav=obs["nav"], net_assets=obs["net_assets"])


def btco_nav_history() -> pd.DataFrame:
    payload = get(f"{BTCO_API}/navs?idType=cusip&productType=ETF").json()
    if payload.get("cusip") != "46091J101" or payload.get("currency") != "USD":
        raise ValueError("BTCO: unexpected historical CUSIP or currency")
    series = [item["data"] for item in payload["lineChartData"] if item.get("type") == "NAV"]
    if len(series) != 1 or not series[0]:
        raise ValueError("BTCO: expected one nonempty historical NAV series")
    points = series[0]
    frame = pd.DataFrame({"date": [iso_date(p["date"], "%m/%d/%Y") for p in points],
                          "nav": [_btco_positive(p["value"], "historical NAV") for p in points]})
    frame = frame.drop_duplicates()
    if frame.date.duplicated().any():
        raise ValueError("BTCO: conflicting historical NAVs")
    # The sponsor includes carried prices on nontrading days. These dates
    # are prices only and cannot generate share observations or sessions.
    return frame.sort_values("date").reset_index(drop=True)


# --------------------------------------------------------------------------- BTCW

def _btcw_ir_series(url: str, sheet: str, measure: str) -> pd.Series:
    """Daily US fund row in the issuer's investor-relations workbooks, converted from millions."""
    from .common import is_us_trading_day

    rows = xlsx_rows(get(url).content, sheet)
    if not rows or rows[0][:1] != [f"WisdomTree, Inc.|{measure}|$ in millions"]:
        raise ValueError("BTCW: unexpected measure or units in investor-relations workbook")
    headings = [row for row in rows if row[:5] == ["Category", "Name", "Ticker", "TER", "Division"]]
    totals = [row for row in rows if row[:1] == ["WT-US"]]
    us = [row for row in rows if len(row) > 4 and row[4] == "WT-US"]
    match = [r for r in us if r[2] == "BTCW"]
    if len(headings) != 1 or len(totals) != 1 or len(match) != 1 or match[0][1] != "WisdomTree Bitcoin Fund":
        raise ValueError("BTCW: missing or ambiguous US fund or division total")
    labels = headings[0][5:]
    if not labels or labels != rows[1][5:] or len(set(labels)) != len(labels):
        raise ValueError("BTCW: inconsistent date headers")
    values = {}
    for i, label in enumerate(labels, 5):
        day = pd.Timestamp(iso_date(label, "%Y-%m-%d"))
        if not is_us_trading_day(day):
            continue
        # Net inflows omit inactive cells. Accept a blank as zero only when the
        # dated US division has a numeric total and the US detail proves that sum.
        total = totals[0][i] if i < len(totals[0]) else None
        legs = [r[i] for r in us if i < len(r) and r[i] is not None]
        if total is None or not legs:
            continue
        if not all(isinstance(v, (float, int)) and math.isfinite(v) for v in [total, *legs]):
            raise ValueError(f"BTCW: invalid US division data for {label}")
        if abs(math.fsum(legs) - total) * 1e6 > .01:
            warnings.warn(f"BTCW: {sheet} US total failed to reconcile on {label}", RuntimeWarning, stacklevel=2)
            continue
        value = match[0][i] if i < len(match[0]) else None
        if sheet == "Daily_EOP" and (value is None or value <= 0):
            continue
        values[day] = round((value or 0.) * 1e6, 2)
    return pd.Series(values, dtype=float).sort_index()


def _btcw_anchors(previous_daily, opening):
    """Dated counts only. No shares derived from a price proxy or an undated web summary."""
    from .common import is_us_trading_day
    from .sec import FACTS_URL, REPORT_FORMS, SEC_HEADERS

    anchors = {}
    required = {"fund", "date", "flow_basis", "shares_outstanding"}
    if previous_daily is not None and required.issubset(previous_daily):
        prior = previous_daily.loc[previous_daily.fund.eq("BTCW") & previous_daily.flow_basis.eq(BTCW_FLOW_BASIS)]
        for r in prior.dropna(subset=["shares_outstanding"]).itertuples():
            if pd.Timestamp(r.date) == opening and r.shares_outstanding > 0 and r.shares_outstanding % 5000 == 0:
                anchors[opening] = r.shares_outstanding
    try:
        data = get(FACTS_URL.format(cik=1850391), headers=SEC_HEADERS).json()
        if int(data["cik"]) != 1850391:
            raise ValueError("wrong WisdomTree trust")
        facts = data["facts"]["us-gaap"]["SharesOutstanding"]["units"]["shares"]
        reported = {}
        for r in facts:
            if r.get("form") not in REPORT_FORMS or "start" in r:
                continue
            day = pd.Timestamp(r["end"])
            shares = float(r["val"])
            if day.is_quarter_end and shares > 0 and shares % 5000 == 0:
                trade = day if is_us_trading_day(day) else previous_us_trading_day(day)
                reported.setdefault(trade, set()).add(shares)
        for day, counts in reported.items():
            anchors[day] = next(iter(counts)) if len(counts) == 1 else None
    except (OSError, KeyError, TypeError, ValueError) as exc:
        warnings.warn(f"BTCW: SEC share anchors unavailable ({exc})", RuntimeWarning, stacklevel=2)
    return anchors


def btcw_disclosures(previous_daily=None) -> pd.DataFrame:
    """WisdomTree daily trade-date inflows and end-of-day assets from https://ir.wisdomtree.com/.

    EOP assets use the day's NAV and pre-settlement shares. Add that day's
    signed flow once to estimate the assets on trade basis. Infer 5,000-share
    basket changes only from an anchored prior count. Never infer a BTC position.
    """
    flows = _btcw_ir_series(BTCW_FLOWS, "Daily", "Net Inflows")
    assets = _btcw_ir_series(BTCW_AUM, "Daily_EOP", "Assets Under Management")
    dates = flows.index.intersection(assets.index).sort_values()
    if dates.empty:
        raise ValueError("BTCW: no matching dated US inflow and AUM disclosures")
    anchors = _btcw_anchors(previous_daily, previous_us_trading_day(dates[0]))
    result = []
    for day in dates:
        amount, pre = flows.at[day], assets.at[day]
        if pre + amount <= 0:
            raise ValueError(f"BTCW: invalid trade-date assets on {day.date()}")
        prior = anchors.get(previous_us_trading_day(day))
        shares = nav = None
        if prior:
            nav = pre / prior
            change = 5000 * round(amount / (5000 * nav))
            # Inflows are published to the dollar, AUM to cents. Allow $1
            # rounding, never shift a change to an adjacent session.
            if abs(amount - change * nav) > 1 or prior + change <= 0:
                warnings.warn(f"BTCW: incompatible basket and NAV on {day.date()}", RuntimeWarning, stacklevel=2)
                continue
            shares = prior + change
            if day in anchors and anchors[day] != shares:
                warnings.warn(f"BTCW: share anchor conflict on {day.date()}", RuntimeWarning, stacklevel=2)
                continue
            anchors[day] = shares
        result.append({"fund": "BTCW", "date": day, "flow_usd": amount, "issuer_net_assets": pre,
                       "net_assets": round(pre + amount, 2), "shares_outstanding": shares, "nav": nav,
                       "source": BTCW_FLOWS})
    if not result:
        raise ValueError("BTCW: no verified US disclosure rows")
    return pd.DataFrame(result)


@_per_run_cache
def _btcw_page() -> dict:
    """WisdomTree's fund data loads only inside its web page, so BTCW is read in a headless
    browser, once per run for both today's holdings and the NAV history.

    Needs PLAYWRIGHT_MODULE (the path to playwright or playwright-core's index.mjs) and Node
    18 or newer from NODE_BINARY (default: the newest nvm install, else `node` on PATH).
    """
    module = os.environ.get("PLAYWRIGHT_MODULE")
    if not module:
        raise RuntimeError("PLAYWRIGHT_MODULE is not set")
    result = subprocess.run([_node(), str(HERE / "btcw.mjs"), module, BTCW_PAGE], capture_output=True,
                            text=True, timeout=180)
    if result.returncode:
        detail = next((line for line in result.stderr.splitlines() if "Error:" in line), result.stderr.strip()[-200:])
        raise RuntimeError(f"BTCW browser read failed: {detail.strip()}")
    return json.loads(result.stdout)


def btcw_current() -> Snapshot:
    data = _btcw_page()
    bitcoin = next(h for h in data["holdings"] if h["securityName"] == "BITCOIN")
    as_of = iso_date(bitcoin["dt"][:10], "%Y-%m-%d")
    # The HTML summaries are undated and may reflect a later close.
    matches = [row for row in data["navHistory"] if row["dt"][:10] == as_of]
    if len(matches) > 1:
        raise ValueError("BTCW: multiple valuations for the holdings date")
    row = matches[0] if matches else {}
    shares = float(row["sharesOutstanding"]) if row.get("sharesOutstanding") else None
    nav = float(row["nav"]) if row.get("nav") else None
    return Snapshot("BTCW", as_of, float(bitcoin["shares"]), BTCW_PAGE,
                    shares_outstanding=shares, nav=nav, net_assets=shares * nav if shares and nav else None)


def btcw_history() -> pd.DataFrame:
    """WisdomTree's daily NAV history: NAV and shares outstanding; net assets is their product."""
    rows = [row for row in _btcw_page()["navHistory"] if row.get("nav") and row.get("sharesOutstanding")]
    frame = pd.DataFrame({
        "date": [row["dt"][:10] for row in rows],
        "nav": [float(row["nav"]) for row in rows],
        "shares_outstanding": [float(row["sharesOutstanding"]) for row in rows],
    })
    frame["net_assets"] = frame["nav"] * frame["shares_outstanding"]
    return frame.sort_values("date").reset_index(drop=True)


def provisional_flows() -> pd.DataFrame:
    """Each fund's flow in USD for every day the provisional dataset lists (fund, date, flow_usd)."""
    days = get(PROVISIONAL_FLOWS).json()["days"]
    rows = []
    for day in days:
        try:
            session = pd.Timestamp(day.get("date"))
        except (ValueError, TypeError):
            continue
        if pd.isna(session) or session.tz is not None or session != session.normalize():
            continue
        flows = day.get("perEtfUsd") or {}
        if not isinstance(flows, dict):
            continue
        raw_price = day.get("btcCloseUsd")
        price = raw_price if type(raw_price) in (int, float) and math.isfinite(raw_price) and raw_price > 0 else np.nan
        for ticker, value in flows.items():
            fund = "ARKB" if ticker == "TBIT" else ticker
            if fund in CURRENT and type(value) in (int, float) and math.isfinite(value):
                rows.append({"fund": fund, "date": session, "flow_usd": float(value), "btc_close_usd": price})
    if not rows:
        raise ValueError("the provisional flow dataset lists no fund flows")
    frame = pd.DataFrame(rows)
    frame["date"] = pd.to_datetime(frame["date"])
    # Never count both aliases, or silently pick a value when the feeds disagree.
    frame = frame.drop_duplicates()
    conflict = frame.duplicated(["fund", "date"], keep=False)
    if conflict.any():
        warnings.warn("Conflicting provisional ETF flows omitted for affected funds and dates",
                      RuntimeWarning, stacklevel=2)
    return frame.loc[~conflict].reset_index(drop=True)


def _node() -> str:
    if os.environ.get("NODE_BINARY"):
        return os.environ["NODE_BINARY"]
    installs = sorted(Path.home().glob(".nvm/versions/node/v*/bin/node"),
                      key=lambda p: [int(x) for x in p.parts[-3][1:].split(".")])
    return str(installs[-1]) if installs else "node"


CURRENT = {
    "IBIT": ibit_current,
    "FBTC": fbtc_current,
    "GBTC": lambda: grayscale_current("GBTC"),
    "BTC": lambda: grayscale_current("BTC"),
    "BITB": lambda: bitb_current()[0],
    "ARKB": arkb_current,
    "HODL": hodl_current,
    "MSBT": msbt_current,
    "BRRR": brrr_current,
    "EZBC": ezbc_current,
    "BTCO": btco_current,
    "BTCW": btcw_current,
}
HISTORY = {
    "IBIT": ibit_history,
    "GBTC": lambda: grayscale_history("GBTC"),
    "BTC": lambda: grayscale_history("BTC"),
    "HODL": hodl_history,
    "EZBC": ezbc_history,
    "ARKB": arkb_history,
    "BTCW": btcw_history,
}
# The bitcoin price each fund's NAV uses, as named in its 10-Q. Grayscale moved from the CoinDesk
# Bitcoin Price Index (XBX) to the CoinDesk Bitcoin Benchmark Rate on 2026-04-01.
BRRNY = "CME CF Bitcoin Reference Rate - New York Variant"
MARKETVECTOR = "MarketVector Bitcoin Benchmark Rate"
# 21Shares changed benchmarks before the ticker change. Its history is not restated.
# https://www.21shares.com/en-us/products-us/tbit
FTSE_BITCOIN = "FTSE Bitcoin Index"
FTSE_START = pd.Timestamp("2026-08-27")
FUND_INDEX = {
    "IBIT": BRRNY, "BITB": BRRNY, "ARKB": BRRNY, "BRRR": BRRNY, "EZBC": BRRNY, "BTCW": BRRNY,
    "HODL": MARKETVECTOR,
    "GBTC": "CoinDesk Bitcoin Benchmark Rate", "BTC": "CoinDesk Bitcoin Benchmark Rate",
    "MSBT": "CoinDesk Bitcoin Benchmark 4PM NY Settlement Rate",
    "FBTC": "Fidelity Bitcoin Reference Rate",
    "BTCO": "Lukka Prime Bitcoin Reference Rate",
}
# NAV history only; BRRR's published series is a rounded cumulative return, too coarse to use.
NAV_HISTORY = {"BITB": bitb_nav_history, "MSBT": msbt_nav_history, "BTCO": btco_nav_history}
# Funds whose daily share counts change on settlement day (T+1) rather than trade day: shifted
# back one trading day, their daily flows match trade-date flow tables and their quarter ends
# match the SEC exactly. Their figure for a day is the trade-date position of the previous trading day.
SETTLEMENT_DATED = {"IBIT", "BTCW", "GBTC", "BTC", "HODL", "EZBC"}
# Subset whose published holdings snapshots are ALSO settlement-dated (T+1).
# IBIT (latest-holdings.csv) and EZBC (FundFact BITCOIN_IN_FUND) already stamp holdings on
# trade date T while stamping shares outstanding on settlement date T+1.
SETTLEMENT_DATED_HOLDINGS = {"BTCW", "GBTC", "BTC", "HODL"}
TOP5_FUNDS = ("IBIT", "FBTC", "GBTC", "BTC", "BITB")
SEC_CIK = {
    "IBIT": 1980994, "FBTC": 1852317, "GBTC": 1588489, "BTC": 2015034, "BITB": 1763415, "ARKB": 1869699,
    "HODL": 1838028, "MSBT": 2103612, "BRRR": 1841175, "EZBC": 1992870, "BTCO": 1855781, "BTCW": 1850391,
}
