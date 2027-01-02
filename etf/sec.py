"""Quarter-end bitcoin holdings and cost basis for each fund from its SEC filings.

The filings tag the bitcoin's fair value and cost each quarter. The coin count comes from, in
order: a tagged count (CryptoAssetNumberOfUnits, or the investment balance in the schedule of
investments); a count written in the filing's text ("N bitcoin"), taken when it agrees with
fair value / accounting price to within 1%; otherwise fair value / accounting price. The
accounting price for a quarter end is the median fair value / coins of the funds with a tagged
count; quarters with none fall back to VanEck's 4pm index price. `coin_source` says which.
"""
from __future__ import annotations

import html
import math
import re
import time
import warnings
import xml.etree.ElementTree as ET

import pandas as pd
from requests import RequestException

from .capital import brrr_capital, fbtc_capital
from .common import _parse_xml, get, is_us_trading_day, previous_us_trading_day

FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{document}"
# The SEC asks automated clients to identify themselves.
SEC_HEADERS = {"User-Agent": "Secret Satoshis Bitcoin-Report-Library data@secretsatoshis.com"}
FAIR_VALUE_TAGS = ("CryptoAssetFairValue", "InvestmentOwnedAtFairValue",
                   "InvestmentInPhysicalCommoditiesFairValueDisclosure")
COST_TAGS = ("CryptoAssetCost", "InvestmentOwnedAtCost")
UNITS_TAGS = ("CryptoAssetNumberOfUnits", "InvestmentOwnedBalanceContracts", "InvestmentOwnedBalanceShares")
TEXT_COUNT = re.compile(r"(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d+)\s*(?:bitcoins?|BTC)\b", re.IGNORECASE)
TEXT_MATCH_TOLERANCE = 0.01
REPORT_FORMS = {"10-Q", "10-K", "10-Q/A", "10-K/A"}

# Companyfacts omits custom concepts and dimensioned facts. These are the
# identifiable position/cost tags in each trust's schedule of investments.
# Never accept a generic share count as bitcoin without the Bitcoin dimension.
# BTCO's issuer-specific tag is spelled "Cyptocurrency" in the filing.
INLINE_FIELDS = {
    1980994: {"ibit:BitcoinBalance": ("btc", "xbrli:pure")},
    1992870: {"ezbc:NumberOfBitcoin": ("btc", "ezbc:BTC"),
              "ezbc:CryptoAssetNumberOfUnitsHeld": ("btc", "ezbc:Bitcoin")},
    1869699: {"us-gaap:InvestmentOwnedAtCost": ("cost", "iso4217:USD")},
    1852317: {"us-gaap:InvestmentOwnedBalanceShares": ("btc", "xbrli:shares")},
    1841175: {"us-gaap:CryptoAssetNumberOfUnits": ("btc", "brrr:Unit")},
    1855781: {"btco:NumberOfCyptocurrency": ("btc", "btco:Cryptocurrency")},
    1838028: {"hodl:CryptoAssetNumberOfUnitsHeld": ("btc", "hodl:Bitcoin"),
              "hodl:CryptoAssetNumberOfUnitsDecimal": ("btc", "xbrli:pure"),
              "hodl:QuantityOfBitcoininBitcoin": ("btc", "xbrli:pure")},
    1763415: {"bitb:InvestmentOwnedBalanceContractsQuantityOfBitcoin": ("btc", "bitb:Bitcoin"),
              "bitb:QuantityOfBitcoin": ("btc", "xbrli:pure")},
    1850391: {"btcw:InvestmentInBitcoinAtCost": ("cost", "iso4217:USD"),
              "cik0001850391:InvestmentInBitcoinAtCost": ("cost", "iso4217:USD")},
}
ALTERNATE_UNITS = {
    "hodl:QuantityOfBitcoininBitcoin": "hodl:bitcoin",
    "btco:NumberOfCyptocurrency": "btco:Cyptocurrency",
}


def _schedule_coins(root, cik, end, contexts, units):
    """Recover quantity from the same schedule row as the dated USD disclosures."""
    amounts = set()
    for row in root.iterfind(".//{*}tr"):
        value = " ".join(" ".join(row.itertext()).split())
        match = re.match(r"^Bitcoin (?:\(a\) )?(\d{1,3}(?:,\d{3})+(?:\.\d+)?) \$", value)
        if not match:
            continue
        facts = {(v.get("name"), v.get("contextRef")) for v in row.iterfind(".//{*}nonFraction")
                 if contexts.get(v.get("contextRef")) and units.get(v.get("unitRef")) == "iso4217:USD"}
        if cik == 1852317:
            # The hidden FBTC quantity dimension can be stale (Q1 2025).
            valid = any(("us-gaap:InvestmentOwnedAtCost", ref) in facts and
                        ("us-gaap:InvestmentOwnedAtFairValue", ref) in facts for _, ref in facts)
        else:
            valid = any(name == "us-gaap:InvestmentsFairValueDisclosure" for name, _ in facts)
        if valid:
            amounts.add(float(match[1].replace(",", "")))
    if len(amounts) != 1:
        return None
    coins = amounts.pop()
    if cik == 1850391:
        # BTCW's schedule is rounded. Retain higher precision only if the
        # narrative balance is at the same close and reconciles to that row.
        day = pd.Timestamp(end) if is_us_trading_day(end) else previous_us_trading_day(end)
        date = day.strftime("%B %d, %Y")
        pattern = (rf"As of {date}(?: \(the last business day\))?, the Trust had a net closing "
                   r"balance of ([\d,]+\.\d+) bitcoins?\b")
        text = " ".join(" ".join(root.itertext()).split())
        balances = {float(v.replace(",", "")) for v in re.findall(pattern, text, re.IGNORECASE)}
        if len(balances) == 1 and abs(next(iter(balances)) - coins) <= 0.5:
            coins = balances.pop()
    return coins


def _inline_balances(page: str, cik: int, end: str) -> dict[str, float]:
    """Unambiguous positive facts at this filing's own quarter end only."""
    fields = INLINE_FIELDS.get(cik)
    if not fields or not end:
        return {}
    try:
        root = _parse_xml(page)
    except (ET.ParseError, ValueError):
        # Some historical filings are HTML without well-formed inline XBRL.
        return {}
    units = {unit.get("id"): unit.findtext("{*}measure") for unit in root.iterfind(".//{*}unit")
             if len(unit) == 1 and unit.get("id")}
    contexts = {}
    for context in root.iterfind(".//{*}context"):
        if (not context.get("id") or context.findtext("{*}period/{*}instant") != end
                or context.findtext("{*}entity/{*}identifier", "").strip().lstrip("0") != str(cik)):
            continue
        segment = context.find("{*}entity/{*}segment")
        bitcoin = segment is not None and "bitcoin" in "".join(segment.itertext()).lower()
        if segment is not None and not bitcoin:
            continue
        contexts[context.get("id")] = bitcoin
    found: dict[str, set[float]] = {}
    for fact in root.iterfind(".//{*}nonFraction"):
        name, ref = fact.get("name"), fact.get("contextRef")
        if name not in fields or ref not in contexts or fact.get("sign") == "-":
            continue
        field, unit = fields[name]
        measure = units.get(fact.get("unitRef"))
        if not measure or measure not in (unit, ALTERNATE_UNITS.get(name)):
            continue
        if name.startswith("us-gaap:") and not contexts[ref]:
            continue
        if fact.get("format", "").split(":")[-1] not in ("", "num-dot-decimal", "numdotdecimal"):
            continue
        value = "".join(fact.itertext()).strip()
        if not re.fullmatch(r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?", value):
            continue
        try:
            number = float(value.replace(",", "")) * 10.0 ** int(fact.get("scale", "0"))
        except (ValueError, OverflowError):
            continue
        if math.isfinite(number) and number > 0:
            found.setdefault(field, set()).add(number)
    if cik in (1852317, 1850391) and "btc" not in found:
        coins = _schedule_coins(root, cik, end, contexts, units)
        if coins:
            found["schedule_btc"] = {coins}
    return {key: next(iter(values)) for key, values in found.items() if len(values) == 1}


def _quarter_values(facts: dict, tags) -> dict[str, float]:
    """Point-in-time values from 10-Q/10-K filings by period end.

    Funds switched tags over time, so all listed tags are merged with the first taking
    precedence; within a tag the latest filing for a date wins.
    """
    values: dict[str, float] = {}
    for tag in reversed(tags):
        allowed = {"pure", "number", "bitcoin", "shares", "btc"} if tag in UNITS_TAGS else {"usd"}
        observations = [o for measure, unit in facts.get(tag, {}).get("units", {}).items()
                        if measure.lower() in allowed for o in unit
                        if o.get("form") in REPORT_FORMS and "start" not in o]
        for o in sorted(observations, key=lambda o: o.get("filed", "")):
            values[o["end"]] = float(o["val"])
    return values


def _filing_balances(cik: int, cache: dict, needed: set[str]) -> tuple[dict, dict]:
    """Read missing facts only. Upgrade legacy text-only cache records by accession."""
    if not needed:
        return {}, {}
    recent = get(SUBMISSIONS_URL.format(cik=cik), headers=SEC_HEADERS).json()["filings"]["recent"]
    time.sleep(0.2)
    report_dates = recent.get("reportDate") or [""] * len(recent["form"])
    counts_by_date: dict[str, list[float]] = {}
    balances: dict[str, dict] = {}
    for form, accession, document, report_date in zip(
        recent["form"], recent["accessionNumber"], recent["primaryDocument"], report_dates
    ):
        key = str(report_date or "").strip()
        if form not in REPORT_FORMS or (key and key not in needed):
            continue
        entry = cache.get(accession)
        if entry is None or (isinstance(entry, list) and cik in INLINE_FIELDS):
            try:
                page = get(ARCHIVE_URL.format(cik=cik, accession=accession.replace("-", ""), document=document),
                           headers=SEC_HEADERS).text
            except RequestException:
                if entry is None:
                    raise
                warnings.warn(f"SEC {accession}: keeping cached filing text after unavailable inline data",
                              RuntimeWarning, stacklevel=2)
                counts_by_date.setdefault(key, []).extend(entry)
                continue
            finally:
                time.sleep(0.2)
            text = html.unescape(re.sub(r"<[^>]+>", " ", page))
            counts = sorted({float(m.group(1).replace(",", "")) for m in TEXT_COUNT.finditer(text)})
            entry = {"counts": counts, "balances": _inline_balances(page, cik, key)}
            cache[accession] = entry
        if isinstance(entry, dict):
            # Submissions are newest first, including amended filings.
            for field, value in entry["balances"].items():
                balances.setdefault(key, {}).setdefault(field, value)
            entry = entry["counts"]
        counts_by_date.setdefault(key, []).extend(entry)
    return counts_by_date, balances


def _candidate_text_counts(counts_by_date: dict[str, list[float]], quarter_end: str) -> list[float]:
    """Return text counts from filings whose reportDate matches `quarter_end` (within +-5 days)."""
    if quarter_end in counts_by_date:
        return counts_by_date[quarter_end]
    target = pd.Timestamp(quarter_end)
    nearby: list[float] = []
    for filing_date, values in counts_by_date.items():
        if not filing_date:
            continue
        try:
            if abs((pd.Timestamp(filing_date) - target).days) <= 5:
                nearby.extend(values)
        except ValueError:
            continue
    if nearby:
        return nearby
    return counts_by_date.get("", [])


def quarter_ends(ciks: dict[str, int], reference: pd.Series, cache: dict) -> pd.DataFrame:
    """One row per fund and quarter end: fair value, cost, coins and cost per coin.

    `cache` holds text counts and inline balances by SEC filing accession.
    """
    rows, text_counts, schedule = [], {}, {}
    for fund, cik in ciks.items():
        facts = get(FACTS_URL.format(cik=cik), headers=SEC_HEADERS).json()["facts"].get("us-gaap", {})
        time.sleep(0.2)
        reader = {"BRRR": brrr_capital, "FBTC": fbtc_capital}.get(fund)
        capital = reader(facts) if reader else {}
        fair = _quarter_values(facts, FAIR_VALUE_TAGS)
        cost = _quarter_values(facts, COST_TAGS)
        units = _quarter_values(facts, UNITS_TAGS)
        needed = {end for end, value in fair.items()
                  if value > 0 and (end not in units or end not in cost)}
        text_counts[fund], inline = _filing_balances(cik, cache, needed)
        for end, value in fair.items():
            extra = inline.get(end, {})
            issued, redeemed = capital.get(end, (None, None))
            if end not in units and "btc" not in extra and "schedule_btc" in extra:
                schedule[len(rows)] = extra["schedule_btc"]
            rows.append({"fund": fund, "quarter_end": end, "fair_value_usd": value,
                         "issued_usd": issued, "redeemed_usd": redeemed,
                         "cost_usd": cost.get(end, extra.get("cost")),
                         "reported_btc": units.get(end, extra.get("btc"))})
    frame = pd.DataFrame(rows)

    # Accounting price per quarter end from funds that tag both fair value and coins.
    tagged = frame[frame.reported_btc.fillna(0) > 100]
    implied = (tagged.fair_value_usd / tagged.reported_btc).groupby(tagged.quarter_end).median()
    frame["price_usd"] = frame.quarter_end.map(implied)
    frame["price_source"] = frame.price_usd.notna().map({True: "fair value / reported coins", False: ""})
    fallback = frame.price_usd.isna()
    frame.loc[fallback, "price_usd"] = pd.to_datetime(frame.loc[fallback, "quarter_end"]).map(reference)
    frame.loc[fallback & frame.price_usd.notna(), "price_source"] = "4pm index (fallback)"

    estimate = frame.fair_value_usd / frame.price_usd
    frame["coin_source"] = frame.reported_btc.notna().map({True: "tagged", False: "fair value / price"})
    for i, coins in schedule.items():
        frame.at[i, "reported_btc"] = coins
        frame.at[i, "coin_source"] = "filing text"
    for i in frame.index[frame.reported_btc.isna() & (estimate > 0)]:
        scoped = _candidate_text_counts(text_counts[frame.at[i, "fund"]], str(frame.at[i, "quarter_end"]))
        candidates = [c for c in scoped if abs(c / estimate[i] - 1) <= TEXT_MATCH_TOLERANCE]
        if candidates:
            frame.at[i, "reported_btc"] = min(candidates, key=lambda c: abs(c / estimate[i] - 1))
            frame.at[i, "coin_source"] = "filing text"
    frame["btc"] = frame.reported_btc.fillna(estimate)
    frame["cost_per_btc"] = frame.cost_usd / frame.btc
    return frame.sort_values(["fund", "quarter_end"]).reset_index(drop=True)
