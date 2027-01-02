"""Generate the data-release landing page, sitemap and structured data.

The daily workflow runs this after each release. Everything is derived from the manifest
and the CSVs on disk.
"""

from __future__ import annotations

import csv
import gzip
import html
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CSV_DIR = ROOT / "csv"
BASE = "https://secretsatoshis.github.io/Bitcoin-Report-Library"
SITE = "https://secretsatoshis.com"
CODE_REPOSITORY = "https://github.com/SecretSatoshis/Bitcoin-Report-Library"
CODE_LICENSE = "https://www.gnu.org/licenses/gpl-3.0.html"
SOCIAL_IMAGE = f"{SITE}/assets/images/social-card.jpg?v=4"
SOCIAL_ALT = "The Secret Satoshis Newsletter: a yearly Bitcoin price outlook and weekly market analysis that tracks it"
DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
MANIFEST = CSV_DIR / "release_manifest.json"


def is_gzip(path: Path) -> bool:
    return path.name.endswith(".csv.gz")


def release_files() -> list[Path]:
    """The files the release manifest lists, so the page describes exactly the release."""
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    return sorted(CSV_DIR / name for name in manifest["files"])


def release_date() -> str | None:
    """The report date main.py recorded for this release, if a manifest exists."""
    try:
        return json.loads(MANIFEST.read_text(encoding="utf-8"))["report_date"]
    except (OSError, ValueError, KeyError):
        return None


def describe(path: Path, cutoff: str | None = None) -> dict:
    """Row count, column count and real date coverage, streamed from the file.

    Coverage never extends past ``cutoff`` (the release date): candle files carry the
    scheduled end of an open week or month, which is not an observation.
    """
    opener = gzip.open if is_gzip(path) else open
    header, rows, first, last = [], 0, None, None
    with opener(path, "rt", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, [])
        year_column = {"annual_reference_data.csv": "year", "price_outlook.csv": "outlook_year"}.get(path.name)
        if year_column:
            indices = [header.index(year_column)]
        elif "observation_date" in header:
            indices = [header.index("observation_date")]
        else:
            fields = {"date", "report date", "current date", "baseline date", "start date", "trade_date", "as_of"}
            indices = [i for i, field in enumerate(header) if field.casefold() in fields]
        for row in reader:
            rows += 1
            for i in indices:
                if i >= len(row):
                    continue
                value = row[i].strip()
                if year_column:
                    if not (len(value) == 4 and value.isdigit()):
                        continue
                elif not DATE.fullmatch(value) or (cutoff is not None and value > cutoff):
                    continue
                if first is None or value < first:
                    first = value
                if last is None or value > last:
                    last = value
    stem = path.name.removesuffix(".gz").removesuffix(".csv")
    return {
        "name": path.name,
        "label": stem.replace("_", " ").strip().capitalize()
                 + (" (outlook year)" if year_column == "outlook_year" else " (observation years)" if year_column else ""),
        "format": "application/gzip" if is_gzip(path) else "text/csv",
        "columns": len(header),
        "rows": rows,
        "first": first,
        "last": last,
        "size": path.stat().st_size,
    }


def human_size(n: int) -> str:
    return f"{n / 1024:.0f} KB" if n < 1024 * 1024 else f"{n / 1048576:.1f} MB"


def collect() -> tuple[list[dict], str, str]:
    cutoff = release_date()
    files = [describe(p, cutoff) for p in release_files()]
    dated = [f for f in files if f["first"]]
    first = min(f["first"] for f in dated) if dated else ""
    last = cutoff or (max(f["last"] for f in dated) if dated else "")
    return files, first, last


def structured(files: list[dict], first: str, last: str) -> dict:
    return {
        "@context": "https://schema.org",
        "@type": "Dataset",
        "name": "Secret Satoshis Bitcoin Data Release",
        "description": (
            "A daily Bitcoin market and on-chain data release covering price, market "
            "capitalisation, supply, mining, network activity, valuation models and "
            "multi-asset performance comparisons. Published as CSV and regenerated "
            "each day by an open pipeline."
        ),
        "url": f"{BASE}/",
        "isAccessibleForFree": True,
        "dateModified": last,
        "temporalCoverage": f"{first}/{last}",
        "keywords": ["Bitcoin", "on-chain data", "market data", "open data", "BTC"],
        "creator": {"@type": "Organization", "name": "Secret Satoshis", "url": f"{SITE}/"},
        # The GPL-3.0 licence covers the code, not the third-party data.
        "isBasedOn": {
            "@type": "SoftwareSourceCode",
            "name": "Bitcoin Report Library",
            "codeRepository": CODE_REPOSITORY,
            "license": CODE_LICENSE,
        },
        "distribution": [
            {
                "@type": "DataDownload",
                "encodingFormat": f["format"],
                "contentUrl": f"{BASE}/csv/{f['name']}",
                "name": f["label"],
            }
            for f in files
        ],
    }


def write_sitemap(files: list[dict], last: str) -> None:
    urls = [(f"{BASE}/", "1.0")] + [(f"{BASE}/csv/{f['name']}", "0.5") for f in files]
    lines = ['<?xml version="1.0" encoding="UTF-8"?>',
             '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">']
    for loc, priority in urls:
        lines += ["  <url>", f"    <loc>{loc}</loc>", f"    <lastmod>{last}</lastmod>",
                  "    <changefreq>daily</changefreq>",
                  f"    <priority>{priority}</priority>", "  </url>"]
    lines.append("</urlset>")
    (ROOT / "sitemap.xml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_index(files: list[dict], first: str, last: str) -> None:
    esc = html.escape
    # Reuse the homepage shell; its assets provide the existing styles and mobile menu.
    templates = ROOT / "templates"
    navigation = (templates / "site-nav.html").read_text(encoding="utf-8").strip()
    footer = (templates / "site-footer.html").read_text(encoding="utf-8").strip()
    footer = footer.replace("{{YEAR}}", esc(last[:4]))
    rows = "\n".join(
        "        <tr>\n"
        f'          <td class="f"><a href="csv/{f["name"]}">{esc(f["label"])}</a>'
        f'<br><code>{esc(f["name"])}</code></td>\n'
        f'          <td>{f["first"] + " → " + f["last"] if f["first"] else "—"}</td>\n'
        f'          <td class="num">{f["rows"]:,}</td>\n'
        f'          <td class="num">{f["columns"]}</td>\n'
        f'          <td class="num">{human_size(f["size"])}</td>\n'
        "        </tr>"
        for f in files
    )
    description = (
        f"The daily Secret Satoshis Bitcoin data release: {len(files)} CSV files covering "
        "price, supply, mining, network activity and valuation, regenerated each day by an "
        "open pipeline."
    )
    (ROOT / "index.html").write_text(f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Bitcoin Data Release | Secret Satoshis</title>
<meta name="description" content="{esc(description, quote=True)}">
<link rel="canonical" href="{BASE}/">
<meta name="robots" content="index, follow, max-image-preview:large">
<meta name="theme-color" content="#08080c">
<link rel="icon" href="{SITE}/favicon.ico" sizes="32x32">
<link rel="apple-touch-icon" href="{SITE}/assets/images/favicon.png">
<link rel="stylesheet" href="{SITE}/css/fonts.css?v=1">
<link rel="stylesheet" href="{SITE}/css/style.css?v=25">
<meta property="og:type" content="website">
<meta property="og:site_name" content="Secret Satoshis">
<meta property="og:title" content="Bitcoin Data Release | Secret Satoshis">
<meta property="og:description" content="{esc(description, quote=True)}">
<meta property="og:url" content="{BASE}/">
<meta property="og:image" content="{SOCIAL_IMAGE}">
<meta property="og:image:alt" content="{SOCIAL_ALT}">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:image" content="{SOCIAL_IMAGE}">
<script type="application/ld+json">
{json.dumps(structured(files, first, last), indent=2)}
</script>
<style>
  :root {{ color-scheme: dark; }}
  .wrap {{ box-sizing:content-box; max-width:1000px; margin:0 auto;
         padding:calc(var(--nav-h) + 64px) clamp(20px,5vw,48px) 96px;
         font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:15px; line-height:1.65; }}
  .wrap .eyebrow {{ font-size:12px; letter-spacing:.18em; text-transform:uppercase; color:#5a5a74; margin:0 0 16px; }}
  .wrap .eyebrow span {{ color:#F7931A; }}
  .wrap h1 {{ font-size:clamp(28px,5vw,40px); line-height:1.1; margin:0 0 20px; letter-spacing:-.02em; }}
  .wrap p {{ max-width:66ch; margin:1em 0; color:#9090a8; font-weight:300; }}
  .wrap a {{ color:#F7931A; text-decoration:underline; text-underline-offset:3px; }}
  .wrap h2 {{ font-size:12px; letter-spacing:.16em; text-transform:uppercase; color:#5a5a74; margin:48px 0 14px; }}
  .tablewrap {{ overflow-x:auto; border:1px solid #1c1c2e; background:#0e0e16; }}
  table {{ border-collapse:collapse; width:100%; min-width:720px; font-size:13px; }}
  th {{ text-align:left; font-size:10px; letter-spacing:.14em; text-transform:uppercase;
        color:#5a5a74; padding:12px 16px; border-bottom:1px solid #2a2a42; background:#0b0b12; white-space:nowrap; }}
  td {{ padding:11px 16px; border-bottom:1px solid #1c1c2e; color:#9090a8; font-weight:300; vertical-align:top; }}
  tr:last-child td {{ border-bottom:0; }}
  td.f {{ color:#e4e4ef; }}
  td.f code {{ display:inline-block; margin-top:3px; font-size:11px; color:#5a5a74; }}
  td.num {{ text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap; }}
  .wrap .release-updated {{ margin:56px 0 0; padding-top:22px; border-top:1px solid #1c1c2e; font-size:12px; color:#5a5a74; }}
</style>
</head>
<body id="top">
  <a class="skip-link" href="#main-content">Skip to content</a>
{navigation}
  <main class="wrap" id="main-content">
    <p class="eyebrow"><span>//</span> Open Data</p>
    <h1>Bitcoin Data Release</h1>
    <p>
      The daily Secret Satoshis Bitcoin data release. {len(files)} CSV files covering price, market
      capitalisation, supply, mining, network activity, valuation models and multi-asset
      performance, regenerated each day by an open pipeline and read directly by
      <a href="https://dashboard.secretsatoshis.com/">the Market Dashboard</a>,
      <a href="https://charts.secretsatoshis.com/">the Chart Library</a> and
      <a href="{SITE}/">secretsatoshis.com</a>.
    </p>
    <p>
      Coverage runs <strong>{first}</strong> to <strong>{last}</strong>. The code that produces
      these files is public at
      <a href="{CODE_REPOSITORY}">Bitcoin-Report-Library</a> and licensed GPL-3.0; the market data
      it ingests is third-party and keeps the terms of its upstream publishers. Nothing here is
      investment advice.
    </p>

    <h2>Files</h2>
    <div class="tablewrap">
      <table>
        <thead>
          <tr><th>File</th><th>Coverage</th><th>Rows</th><th>Cols</th><th>Size</th></tr>
        </thead>
        <tbody>
{rows}
        </tbody>
      </table>
    </div>

    <p class="release-updated">Updated {last}.</p>
  </main>
{footer}
<script src="{SITE}/js/main.js?v=18"></script>
</body>
</html>
""", encoding="utf-8")


def main() -> None:
    files, first, last = collect()
    write_index(files, first, last)
    write_sitemap(files, last)
    print(f"release page: {len(files)} files, coverage {first} to {last}")


if __name__ == "__main__":
    main()
