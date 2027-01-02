import { relativeRankBaselines, relativeRankRollingPeriods, type RelativeRankPeriod, type RelativeRankChange, correlationGroups, correlationLabel, correlationName, correlationPeriods, num, type DashboardData, type EtfSummary, type Row, type Metric } from "./data";
import { PAGE_TITLE, PAGE_DESCRIPTION, PAGE_URL } from "./site";
const SOCIAL_IMAGE = "https://secretsatoshis.com/assets/images/dashboard-social-card.jpg";
const SOCIAL_IMAGE_ALT = "The Bitcoin Market Dashboard: Bitcoin's market performance, on-chain conditions, valuation, and network activity, updated daily";
function structuredData(d: DashboardData) {
  return {
    "@context": "https://schema.org",
    "@graph": [
      {
        "@type": "Organization",
        "@id": "https://secretsatoshis.com/#organization",
        name: "Secret Satoshis",
        url: "https://secretsatoshis.com/",
      },
      {
        "@type": "WebPage",
        "@id": `${PAGE_URL}#webpage`,
        name: PAGE_TITLE,
        description: PAGE_DESCRIPTION,
        url: PAGE_URL,
        dateModified: d.reportDate,
        publisher: { "@id": "https://secretsatoshis.com/#organization" },
      },
      {
        "@type": "Dataset",
        "@id": `${PAGE_URL}#dataset`,
        name: "Secret Satoshis Bitcoin Market Dashboard Dataset",
        description: PAGE_DESCRIPTION,
        url: PAGE_URL,
        dateModified: d.reportDate,
        isAccessibleForFree: true,
        creator: { "@id": "https://secretsatoshis.com/#organization" },
        distribution: [
          {
            "@type": "DataDownload",
            encodingFormat: "application/json",
            contentUrl: `${PAGE_URL}data/dashboard.json`,
          },
          {
            "@type": "DataDownload",
            encodingFormat: "text/csv",
            contentUrl: "https://secretsatoshis.github.io/Bitcoin-Report-Library/csv/release_manifest.json",
          },
        ],
      },
    ],
  };
}
export const escape = (v: unknown) =>
  String(v ?? "").replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ]!,
  );
export function format(value: unknown, kind = "number", digits = 0): string {
  const n = num(value);
  if (n === null) return "Unavailable";
  const scale =
    kind === "trillion"
      ? 1e12
      : kind === "billion"
        ? 1e9
        : kind === "million"
          ? 1e6
          : 1;
  const suffix =
    kind === "trillion"
      ? "T"
      : kind === "billion"
        ? "B"
        : kind === "million"
          ? "M"
          : kind === "percent"
            ? "%"
            : "";
  const prefix = ["usd", "trillion", "billion", "million"].includes(kind)
    ? "$"
    : "";
  return (
    prefix +
    (n / scale).toLocaleString("en-US", {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    }) +
    suffix
  );
}
function delta(value: unknown, digits = 2): string {
  const n = num(value);
  return n === null
    ? '<span class="muted">Unavailable</span>'
    : `<span class="delta ${n > 0 ? "positive" : n < 0 ? "negative" : "flat"}">${format(n, "percent", digits)} <span aria-hidden="true">${n > 0 ? "▲" : n < 0 ? "▼" : "–"}</span></span>`;
}
function tooltip(text: string): string {
  return `<span class="help"><button type="button" class="help-button" aria-label="About this metric" aria-expanded="false">i</button><span class="help-text" role="tooltip">${escape(text)}</span></span>`;
}
function sparkline(metric: Metric): string {
  const values = metric.history
    .map((r) => r.value)
    .filter((v): v is number => v !== null);
  if (values.length !== metric.history.length) return "";
  const lo = Math.min(...values),
    hi = Math.max(...values),
    range = hi - lo || 1;
  const points = values
    .map((v, i) => `${(i * 100) / (values.length - 1)},${22 - ((v - lo) / range) * 20}`)
    .join(" ");
  const good = metric.downIsGood
    ? (metric.change ?? 0) <= 0
    : (metric.change ?? 0) >= 0;
  return `<svg class="sparkline ${good ? "positive" : "negative"}" viewBox="0 0 100 24" preserveAspectRatio="none" role="img" aria-label="${escape(metric.title)} over 30 days"><polyline points="${points} 100,24 0,24" fill="currentColor" fill-opacity="0.22" stroke="none"/><polyline points="${points}" fill="none" stroke="currentColor" stroke-width="1.5" vector-effect="non-scaling-stroke"/></svg>`;
}
function card(m: Metric): string {
  const change =
    m.change === null
      ? "Unavailable"
      : format(m.change * 100, "percent", m.title === "Bitcoin Supply" ? 2 : 1);
  const up = (m.change ?? 0) >= 0;
  const good = m.downIsGood ? (m.change ?? 0) <= 0 : up;
  const arrow = m.change === null ? "" : up ? "▲ " : "▼ ";
  return `<article class="metric-card"><div class="metric-label">${escape(m.title)}${tooltip(m.description)}</div><div class="metric-row"><strong class="metric-value">${format(m.value, m.format, ["million", "billion", "trillion"].includes(m.format) ? 2 : 0)}</strong>${sparkline(m)}</div><p class="metric-comparison"><span class="${good ? "positive" : "negative"}">${arrow}${change}</span> <span class="muted">vs 30d ago</span></p></article>`;
}
function table(
  headings: string[],
  rows: string[][],
  label: string,
  classes = "",
): string {
  return `<div class="table-scroll" role="region" aria-label="${escape(label)}" tabindex="0"><table class="${classes}"><thead><tr>${headings.map((h) => `<th scope="col">${escape(h)}</th>`).join("")}</tr></thead><tbody>${rows.map((r) => `<tr>${r.map((c, i) => (i === 0 ? `<th scope="row">${c}</th>` : `<td>${c}</td>`)).join("")}</tr>`).join("")}</tbody></table></div>`;
}
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec", "Yearly"];
// Fixed bounds keep return colours comparable across years.
function heatColor(n: number, yearly: boolean): { background: string; text: string } {
  const bound = yearly ? (n < 0 ? 80 : 150) : 40;
  return divergingColor(n, bound);
}
// Diverging scale: red below zero, soft grey near zero, green above; full colour at ±bound.
function divergingColor(n: number, bound: number): { background: string; text: string } {
  const weight = Math.min(1, Math.abs(n) / bound);
  const neutral = [170, 172, 182],
    target = n < 0 ? [214, 72, 66] : [26, 142, 78];
  const rgb = neutral.map((c, i) => Math.round(c + weight * (target[i] - c)));
  const luminance = rgb
    .map((channel) => {
      const s = channel / 255;
      return s <= 0.04045 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
    })
    .reduce((sum, v, i) => sum + v * [0.2126, 0.7152, 0.0722][i], 0);
  return { background: `rgb(${rgb.join(",")})`, text: luminance > 0.3 ? "#08080c" : "#ffffff" };
}
export function correlationMatrix(rows: Row[] | null, period = 90): string {
  if (!rows) return '<p class="methodology">The 90-day correlation matrix is unavailable in this data release.</p>';
  const tickers = correlationGroups.flatMap((g) => g.tickers);
  const starts = new Set(correlationGroups.map((g) => g.tickers[0]));
  const groups = correlationGroups.map((group, index) => {
    const body = group.tickers.map((ticker, i) => {
      const row = rows.find((r) => r.Ticker === ticker)!;
      return `<tr>${i === 0 ? `<th id="corr-${period}-group-${index}" scope="rowgroup" rowspan="${group.tickers.length}" class="correlation-group">${escape(group.title)}</th>` : ""}<th id="corr-${period}-row-${escape(ticker)}" scope="row" class="correlation-ticker" title="${escape(row.Asset)}"><span class="correlation-row-label"><span class="correlation-name">${escape(correlationName(row))}</span><span class="correlation-symbol">[${escape(correlationLabel(ticker))}]</span></span></th>${tickers.map((other) => {
        if (tickers.indexOf(other) > tickers.indexOf(ticker))
          return '<td class="correlation-unused" aria-hidden="true"></td>';
        const n = num(row[other]);
        const classes = [starts.has(other) ? "correlation-boundary" : "", ticker === other ? "correlation-diagonal" : ""].filter(Boolean).join(" ");
        const headers = `corr-${period}-group-${index} corr-${period}-row-${escape(ticker)} corr-${period}-col-${escape(other)}`;
        const title = `${correlationLabel(ticker)} / ${correlationLabel(other)}: ${n === null ? "Unavailable" : n.toFixed(2)}`;
        if (n === null) return `<td class="empty ${classes}" headers="${headers}" title="${escape(title)}">—</td>`;
        const { background, text } = divergingColor(n, 1);
        return `<td class="${classes}" headers="${headers}" title="${escape(title)}" style="background:${background};color:${text}">${n.toFixed(2)}</td>`;
      }).join("")}</tr>`;
    }).join("");
    return `<tbody>${body}</tbody>`;
  }).join("");
  return `<div class="table-scroll correlation-scroll" role="region" aria-label="${period}-day asset correlation matrix" tabindex="0"><table class="heatmap correlation-matrix"><caption class="sr-only">${period}-day Pearson return correlations for Bitcoin and ${tickers.length - 1} assets, grouped on both axes. Each pair appears once in the lower triangle.</caption><colgroup><col class="correlation-group-column"><col class="correlation-ticker-column"></colgroup>${correlationGroups.map((g) => `<colgroup span="${g.tickers.length}"></colgroup>`).join("")}<thead><tr><th rowspan="2" scope="col" class="correlation-group">Asset group</th><th rowspan="2" scope="col" class="correlation-ticker">Asset</th>${correlationGroups.map((g) => `<th colspan="${g.tickers.length}" scope="colgroup" class="correlation-boundary">${escape(g.title)}</th>`).join("")}</tr><tr>${tickers.map((t) => `<th id="corr-${period}-col-${escape(t)}" scope="col" class="${starts.has(t) ? "correlation-boundary" : ""}" title="${escape(rows.find((r) => r.Ticker === t)!.Asset)}">${escape(correlationLabel(t))}</th>`).join("")}</tr></thead>${groups}</table></div><div class="correlation-legend" aria-label="Correlation color scale"><span class="correlation-scale" aria-hidden="true"></span><span>−1 <span class="muted">Opposite</span></span><span>0 <span class="muted">Uncorrelated</span></span><span>+1 <span class="muted">Together</span></span></div>`;
}
function correlationSection(d: DashboardData): string {
  if (!d.correlations) return correlationMatrix(null);
  return `<div class="correlation-tools"><h3 id="correlation-matrix-title">90-Day Correlation Matrix</h3><div class="correlation-periods" role="tablist" aria-label="Correlation time frame">${correlationPeriods.map((period) => `<button type="button" role="tab" id="correlation-tab-${period}" data-correlation-period="${period}" aria-controls="correlation-panel-${period}" aria-selected="${period === 90}" tabindex="${period === 90 ? 0 : -1}">${period} days</button>`).join("")}</div></div>${correlationPeriods.map((period) => `<div role="tabpanel" id="correlation-panel-${period}" aria-labelledby="correlation-tab-${period}" ${period === 90 ? "" : "hidden"}>${correlationMatrix(d.correlations![period], period)}</div>`).join("")}`;
}
function heatmap(rows: Row[], d: DashboardData, reference = false): string {
  const body = rows.map((r) => {
    let year = r.Year === "4-Year Average" ? "4 Year Avg" : r.Year;
    if (year === d.year && !d.reportDate.endsWith("12-31")) year += " (YTD)";
    return `<tr><th scope="row">${escape(year)}</th>${MONTHS.map((key) => {
      const n = num(r[key]);
      if (n === null) return `<td class="empty">—</td>`;
      const { background, text } = heatColor(n, key === "Yearly");
      return `<td style="background:${background};color:${text}">${format(n, "percent", key === "Yearly" ? 0 : 1)}</td>`;
    }).join("")}</tr>`;
  });
  return `<div class="table-scroll" role="region" aria-label="${reference ? "Statistical reference" : "Historical monthly returns"}" tabindex="0"><table class="heatmap"><thead><tr><th scope="col">${reference ? "Period" : "Year"}</th>${MONTHS.map((c) => `<th scope="col">${c}</th>`).join("")}</tr></thead><tbody>${body.join("")}</tbody></table></div>`;
}
function chart(id: string, title: string): string {
  const isPrice = id === "dashboard-price-outlook";
  const file = isPrice
    ? "frame.html"
    : id.endsWith("mtd")
      ? "seasonal-mtd.html"
      : "seasonal-ytd.html";
  const loading = isPrice ? "eager" : "lazy";
  return `<div class="chart-container"><p class="chart-error" role="alert" data-chart-error="${id}" hidden></p><iframe src="/shared-chart/${file}" title="${escape(title)}" data-chart-frame="${id}" data-chart-src="/data/charts/${id}.json" ${isPrice ? "data-price-outlook-frame" : ""} class="shared-chart" loading="${loading}"></iframe><noscript><p>Interactive charts require JavaScript. <a href="https://secretsatoshis.github.io/Bitcoin-Report-Library/">Download the source data.</a></p></noscript></div>`;
}
function sectionHeading(title: string, subtitle: string): string {
  return `<div class="section-heading"><h2>${title}</h2><p>${subtitle}</p></div>`;
}
const NAV_LINKS = [
  ["https://newsletter.secretsatoshis.com/p/start-here", "Start Here"],
  ["https://agent21.secretsatoshis.com/", "Agent 21"],
  ["https://charts.secretsatoshis.com/", "Charts"],
  ["https://dashboard.secretsatoshis.com/", "Dashboard"],
  ["https://newsletter.secretsatoshis.com/", "Newsletter"],
];
const SECTIONS = [
  ["bitcoin-snapshot", "Snapshot"],
  ["bitcoin-price", "Price"],
  ["performance", "Performance"],
  ["correlation", "Correlation"],
  ["monthly-bitcoin-price-return-heatmap", "Returns"],
  ["seasonal-returns", "Seasonality"],
  ["relative-valuation", "Valuation"],
  ["network-fundamentals", "Network"],
  ["bitcoin-roi-by-time-frame", "ROI"],
];
function performanceSection(d: DashboardData): string {
  const returns = ["7 Day", "30 Day", "90 Day", "365 Day", "2 Year", "4 Year", "WTD", "MTD", "YTD"];
  return d.performance
    .map(
      (g) =>
        `<div class="performance-group" data-quarterly-visual="${g.id}"><h3 id="${g.title.toLowerCase().replaceAll(" ", "-")}">${escape(g.title)}</h3>${table(
          ["Asset", "Price", ...returns],
          g.rows.map((r) => [
            r.Asset === "Bitcoin - [BTC]"
              ? `<span class="accent">${escape(r.Asset)}</span>`
              : escape(r.Asset),
            format(r.Price, "usd"),
            ...returns.map((period) => delta(r[period + " Return (%)"])),
          ]),
          g.title,
          "performance",
        )}</div>`,
    )
    .join("");
}
function fundamentalsTable(d: DashboardData): string {
  const rows = d.fundamentals
    .map((r, i) => {
      const first = i === 0 || d.fundamentals[i - 1].Section !== r.Section;
      const span = d.fundamentals.filter((x) => x.Section === r.Section).length;
      const category = first
        ? `<th scope="rowgroup" rowspan="${span}" class="group">${escape(r.Section)}</th>`
        : "";
      return `<tr class="${first ? "group-start" : ""}">${category}<td class="metric-name">${escape(r.Metric)}</td><td>${escape(r["Current Value"] || "Unavailable")}</td><td>${escape(r["7 Days Ago"] || "Unavailable")}</td><td>${delta(r["7 Day Change (%)"])}</td><td>${escape(r["52W Low"] || "Unavailable")}</td><td>${escape(r["52W High"] || "Unavailable")}</td></tr>`;
    })
    .join("");
  return `<div class="table-scroll" role="region" aria-label="Network fundamentals" tabindex="0"><table class="fundamentals"><thead><tr>${["Category", "Metric", "Current Value", "7 Days Ago", "7d Change", "52W Low", "52W High"].map((h) => `<th scope="col">${h}</th>`).join("")}</tr></thead><tbody>${rows}</tbody></table></div>`;
}
const rankTogglePeriods = relativeRankRollingPeriods;
const defaultRankPeriod: RelativeRankPeriod = "7d";
const relativeAssetLabel = (asset: string) => asset === "Berkshire Hathaway Class B" ? "Berkshire Hathaway" : asset;
const rankPeriodLabels: Record<RelativeRankPeriod, string> = { daily: "Daily", wtd: "WTD", qtd: "QTD", ytd: "YTD", "7d": "7 Day", "30d": "30 Day", "90d": "90 Day", "365d": "365 Day" };
const rankPeriodDescriptions: Record<RelativeRankPeriod, string> = {
  daily: "since the previous day's close", wtd: "since the start of this week",
  qtd: "since the start of this quarter", ytd: "since the start of this year",
  "7d": "over the past seven days",
  "30d": "over the past 30 days",
  "90d": "over the past 90 days",
  "365d": "over the past 365 days",
};
export function rankChip(asset: string, period: RelativeRankPeriod, comparison?: RelativeRankChange): string {
  const change = comparison?.comparableChange ?? comparison?.change ?? null;
  const direction = change === null ? "unavailable" : change > 0 ? "positive" : change < 0 ? "negative" : "flat";
  const text = change === null ? "N/A" : change === 0 ? "—" : `${change > 0 ? "↑" : "↓"} ${Math.abs(change)}`;
  let description = `Rank history is unavailable for this ${rankPeriodLabels[period]} comparison.`;
  if (comparison) {
    const dates = `${comparison.baselineDate} → ${comparison.currentDate} (UTC report dates)`;
    description = comparison.comparableChange !== undefined && comparison.comparableChange !== comparison.change
      ? `Coverage changed. Among assets present on both dates: ${change === 0 ? "unchanged" : change! > 0 ? "up " + change : "down " + Math.abs(change!)}. Absolute ranks #${comparison.previousRank} → #${comparison.currentRank}. ${dates}.`
      : comparison.status === "available"
      ? `${change === 0 ? `Unchanged at #${comparison.currentRank}` : `Moved from #${comparison.previousRank} to #${comparison.currentRank}`} ${rankPeriodDescriptions[period]}. ${dates}.`
      : `${comparison.status === "missing_current" ? "Current market cap is unavailable"
        : comparison.status === "missing_baseline" ? "Market cap is unavailable at the period's baseline"
        : "Market cap is unavailable at both dates"}. ${dates}.`;
  }
  return `<button type="button" class="rank-chip delta ${direction}" data-rank-period="${period}" data-rank-description="${escape(description)}" aria-label="${escape(relativeAssetLabel(asset) + ': ' + description)}" ${period === defaultRankPeriod ? "" : "hidden"}>${text}</button>`;
}
function rankControls(reportDate: string): string {
  const baselines = relativeRankBaselines(reportDate);
  const labels = rankTogglePeriods.map((period) =>
    `<span data-rank-comparison="${period}" ${period === defaultRankPeriod ? "" : "hidden"}>${rankPeriodLabels[period]} position change · ${baselines[period]} → ${reportDate}</span>`
  ).join("");
  const buttons = rankTogglePeriods.map((period) => {
    const selected = period === defaultRankPeriod;
    return `<button type="button" data-rank-toggle="${period}" aria-pressed="${selected}" aria-controls="relative-value-table" tabindex="${selected ? 0 : -1}" aria-label="${rankPeriodLabels[period]}: ${rankPeriodDescriptions[period]}">${rankPeriodLabels[period]}</button>`;
  }).join("");
  return `<div class="relative-tools"><p class="relative-comparison" aria-live="polite" aria-atomic="true">${labels}</p><div class="relative-periods" role="group" aria-label="Position change timeframe">${buttons}</div></div>`;
}

function relativeRow(r: DashboardData["relative"][number], changes: DashboardData["relativeRankChanges"], widest: number) {
  const chips = rankTogglePeriods.map((period) => rankChip(r.Asset, period, changes?.[period][r.Asset])).join("");
  const label = r.Asset === "Bitcoin" ? '<span class="accent">Bitcoin</span>' : escape(relativeAssetLabel(r.Asset));
  const share = r.btcShare
    ? `<span class="share"><span class="share-bar" style="width:${((num(r.btcShare) ?? 0) / widest) * 100}%"></span><span class="share-value">${format(r.btcShare, "percent", 1)}</span></span>`
    : "—";
  const cells = [
    format(r["Market Cap (USD)"], "trillion", 2),
    format(r["BTC Price at Market Cap"], "usd"),
    delta(r["Move Needed (%)"], 0),
    share,
  ].map((html) => `<td>${html}</td>`).join("");
  return `<tr><td class="rank-change">${chips}</td><th scope="row" class="relative-asset">${label}</th>${cells}</tr>`;
}

function relativeTable(d: DashboardData): string {
  const shares = d.relative.map((r) => num(r.btcShare)).filter((n): n is number => n !== null);
  const widest = Math.max(100, ...shares);
  const headings = ["Position change", "Asset", "Market Cap (USD)", "Hypothetical BTC Price (USD)", "Change from Current BTC Price (%)", "BTC / Asset Market Cap (%)"];
  const controls = rankControls(d.reportDate);
  const rows = d.relative.map((r) => relativeRow(r, d.relativeRankChanges, widest)).join("");
  return `${controls}<div class="table-scroll" role="region" aria-label="Relative valuation" tabindex="0"><table class="relative" id="relative-value-table" aria-describedby="relative-rank-methodology"><thead><tr>${headings.map((h) => `<th scope="col">${escape(h)}</th>`).join("")}</tr></thead><tbody>${rows}</tbody></table></div><div id="relative-rank-tooltip" class="rank-tooltip" role="tooltip" hidden></div><p id="relative-rank-methodology" class="relative-methodology">Arrows compare only assets with valid caps on both dates. Hover or focus for absolute ranks and changes in coverage. M0 amounts are fixed reference values. Historical metal values use estimated supply. Stock caps use dated closes with a bounded holiday carry. Unavailable prices remain blank.${d.relativeRankChanges ? "" : " Rank history is unavailable for this release."}</p>`;
}
function formatSignedFlowUsd(value: number | null): string {
  if (value === null) return "Unavailable";
  const abs = Math.abs(value);
  if (abs < 0.5) return "$0";
  const sign = value > 0 ? "+" : "-";
  if (abs >= 1e9) return `${sign}$${(abs / 1e9).toFixed(2)}B`;
  if (abs >= 1e6) return `${sign}$${(abs / 1e6).toFixed(1)}M`;
  return `${sign}$${Math.round(abs).toLocaleString("en-US")}`;
}
function formatSignedBtc(value: number | null): string {
  if (value === null) return "Unavailable";
  const rounded = Math.round(Math.abs(value));
  if (rounded === 0) return "0 BTC";
  const sign = value > 0 ? "+" : "-";
  return `${sign}${rounded.toLocaleString("en-US")} BTC`;
}
function flowChip(value: number | null, text: string): string {
  if (value === null) return '<span class="muted">Unavailable</span>';
  const normalized = text === "$0" || text === "0" ? 0 : value;
  const cls = normalized > 0 ? "positive" : normalized < 0 ? "negative" : "flat";
  return `<span class="delta ${cls}">${escape(text)}</span>`;
}
const holdingSources = new Map([
    ["exact", "Issuer / filing"], ["issuer history", "Issuer history"],
    ["exact + daily flows", "Issuer"], ["exact + unknown flow", "Issuer"],
    ["provisional", "Provisional"], ["daily flows", "Estimated"],
    ["interpolated", "Interpolated"], ["rebuilt", "Rebuilt"],
    ["carried forward", "Carried forward"],
    ["estimated from issuer flows", "Issuer flow estimate"],
  ]);
function etfRows(etf: EtfSummary): string[][] {
  return etf.funds.map((f) => [
    `<span class="etf-ticker">${escape(f.fund === "ARKB" && etf.asOf >= "2026-12-15" ? "TBIT" : f.fund)}</span>`,
    format(f.btcHeld, "number", 0),
    format(f.netAssetsUsd, "billion", 2),
    f.marketSharePct !== null ? `${f.marketSharePct.toFixed(1)}%` : "—",
    flowChip(f.flowBtc, formatSignedBtc(f.flowBtc).replace(" BTC", "")),
    flowChip(f.flowUsd, formatSignedFlowUsd(f.flowUsd)),
    flowChip(f.flow7dUsd, formatSignedFlowUsd(f.flow7dUsd)),
    escape(holdingSources.get(f.btcSource) ?? "Unknown"),
    f.flow7dUsd === null ? "Incomplete" : escape(f.flowSource7d),
  ]);
}
function etfSection(etf: EtfSummary): string {
  const flowCls = (v: number | null) =>
    v === null ? "muted" : v > 0 ? "positive" : v < 0 ? "negative" : "muted";
  const cards = [
    {
      label: "Total BTC Held",
      value: `${format(etf.totalBtc, "number", 0)} BTC`,
      sub:
        etf.supplySharePct !== null
          ? `${etf.supplySharePct.toFixed(2)}% of circulating supply`
          : `${etf.fundCount} US spot ETFs`,
      cls: "",
    },
    {
      label: "Total AUM",
      value: format(etf.totalAumUsd, "billion", 2),
      sub: `${etf.fundCount} US spot ETFs · ${etf.asOfLabel}`,
      cls: "",
    },
    {
      label: "Latest Daily Net Flow",
      value: formatSignedFlowUsd(etf.latestFlowUsd),
      sub: `${formatSignedBtc(etf.latestFlowBtc)} · ${etf.quality1d}`,
      cls: flowCls(etf.latestFlowUsd),
    },
    {
      label: "7D / 30D Net Flows",
      value: formatSignedFlowUsd(etf.flow7dUsd),
      sub: `7D ${etf.quality7d} · 30D ${formatSignedFlowUsd(etf.flow30dUsd)} (${etf.quality30d})`,
      cls: flowCls(etf.flow7dUsd),
    },
  ]
    .map(
      (c) =>
        `<article class="etf-card"><div class="metric-label">${escape(c.label)}</div><strong class="etf-value ${c.cls}">${escape(c.value)}</strong><p class="metric-comparison muted">${escape(c.sub)}</p></article>`,
    )
    .join("");
  const rows = etfRows(etf);
  return `<section id="etf-flows" class="dashboard-section">${sectionHeading(
    "Spot Bitcoin ETF Flows",
    `US spot Bitcoin ETF holdings, assets under management, and net creations/redemptions through ${escape(etf.asOfLabel)}.${etf.delayed ? ` Delayed. Expected session ${escape(etf.expectedSession!)}.` : ""}`,
  )}<div class="etf-grid">${cards}</div><h3 id="etf-fund-breakdown">Holdings &amp; Flows by Fund</h3>${table(
    ["Fund", "BTC Held", "AUM (USD)", "Share", "Daily Flow (BTC)", "Daily Flow (USD)", "7D Flow (USD)", "Holdings source", "7D flow source"],
    rows,
    "US spot Bitcoin ETF holdings and flows",
    "etf-table",
  )}<p class="methodology">Flows use shares, holding changes or issuer estimates as identified above. Provisional observations may use <a href="https://www.tftc.io/bitcoin-etf-flows/">TFTC — tftc.io/bitcoin-etf-flows</a> via SoSoValue (<a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>). “Includes TFTC” means at least one day used that feed, even if the issuer has since confirmed holdings. <a href="https://github.com/SecretSatoshis/Bitcoin-Report-Library/blob/main/csv/etf_health.json">Check issuer freshness</a>${etf.entryPrice !== null ? ` · Flow-weighted entry price: ${format(etf.entryPrice, "usd")}` : ""}.</p><div class="section-cta"><a href="https://charts.secretsatoshis.com/">Explore full ETF holdings &amp; flow charts →</a><a href="https://agent21.secretsatoshis.com/">Ask Agent 21 about today’s ETF flows →</a></div></section>`;
}
export function renderDashboard(d: DashboardData): string {
  const cases = d.cases
    .map(
      (c) =>
        `<div class="case" style="--case-color:${escape(c.color)}"><span>${escape(c.label)}</span><strong>${format(c.price, "usd")}</strong></div>`,
    )
    .join("");
  const sentiment = [
    ["Supply in Profit", format(d.sentiment.supplyInProfit, "percent", 1), "Share of bitcoin whose current price exceeds its last-moved price.", ""],
    [
      "On-Chain Sentiment (NUPL)",
      d.sentiment.sentiment,
      "NUPL zone of the trailing seven-day average; derived from holder unrealized profits and losses.",
      d.sentiment.nupl7d !== null ? `7d avg NUPL: ${d.sentiment.nupl7d.toFixed(2)}` : "",
    ],
    ["Bitcoin Valuation", d.sentiment.valuation, "Bitcoin price divided by fitted power-law fair value.", ""],
  ]
    .map(
      ([label, value, description, sub]) =>
        `<article class="metric-card"><div class="metric-label">${label}${tooltip(description)}</div><div class="sentiment-reading"><strong class="sentiment-value">${escape(value)}</strong>${sub ? `<span class="sentiment-sub muted">${escape(sub)}</span>` : ""}</div></article>`,
    )
    .join("");
  const sectionLinks = d.etf
    ? [...SECTIONS.slice(0, 2), ["etf-flows", "ETF Flows"], ...SECTIONS.slice(2)]
    : SECTIONS;
  const footerGroup = (title: string, links: string[][]) =>
    `<div><h2>${title}</h2><ul>${links.map(([url, label]) => `<li><a href="${url}">${label}</a></li>`).join("")}</ul></div>`;
  return `<!doctype html><html lang="en"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>${escape(PAGE_TITLE)}</title><meta name="description" content="${escape(PAGE_DESCRIPTION)}"><link rel="canonical" href="${PAGE_URL}"><meta name="robots" content="index, follow, max-image-preview:large"><meta name="theme-color" content="#08080c">
<meta property="og:type" content="website"><meta property="og:site_name" content="Secret Satoshis"><meta property="og:locale" content="en_US">
<meta property="og:title" content="${escape(PAGE_TITLE)}"><meta property="og:description" content="${escape(PAGE_DESCRIPTION)}"><meta property="og:url" content="${PAGE_URL}">
<meta property="og:image" content="${SOCIAL_IMAGE}"><meta property="og:image:width" content="1200"><meta property="og:image:height" content="630"><meta property="og:image:alt" content="${escape(SOCIAL_IMAGE_ALT)}">
<meta name="twitter:card" content="summary_large_image"><meta name="twitter:site" content="@SecretSatoshis"><meta name="twitter:creator" content="@SecretSatoshis">
<meta name="twitter:title" content="${escape(PAGE_TITLE)}"><meta name="twitter:description" content="${escape(PAGE_DESCRIPTION)}"><meta name="twitter:image" content="${SOCIAL_IMAGE}"><meta name="twitter:image:alt" content="${escape(SOCIAL_IMAGE_ALT)}">
<script type="application/ld+json">${JSON.stringify(structuredData(d)).replace(/</g, "\\u003c")}</script>
<script defer src="/analytics.js?v=1"></script>
<link rel="icon" href="/favicon.ico"><link rel="stylesheet" href="../src/styles.css"><script type="module" src="../src/main.ts"></script></head><body>
<a class="skip-link" href="#bitcoin-snapshot">Skip to dashboard</a><header class="site-nav"><a href="https://secretsatoshis.com/" class="brand"><span class="accent">//</span> SECRET SATOSHIS</a><button id="nav-toggle" type="button" aria-label="Open menu" aria-controls="site-links" aria-expanded="false">≡</button><nav id="site-links" aria-label="Primary navigation">${NAV_LINKS.map(([url, label]) => `<a href="${url}" ${label === "Dashboard" ? 'aria-current="page"' : ""}>${label}</a>`).join("")}</nav></header>
<section class="hero" data-dashboard-date="${d.reportDate}" data-revision="${escape(d.revision ?? "")}" data-dashboard-date-label="${escape(d.dateLabel)}" aria-labelledby="dashboard-title"><div class="hero-grid"><div><h1 id="dashboard-title">Bitcoin Market Dashboard<span class="accent">.</span></h1><p class="hero-description">Track Bitcoin’s market performance, on-chain conditions, valuation, and network activity, updated daily.</p><p class="hero-source">Explore the data and models behind the dashboard. <a href="https://secretsatoshis.github.io/Bitcoin-Report-Library/">View the source data.</a></p></div><dl class="release-status" aria-label="Dashboard status"><div><dt>Latest data</dt><dd>${d.dateLabel}</dd></div><div><dt>Refresh cadence</dt><dd>Daily</dd></div></dl></div></section>
<div id="staleness-banner" class="staleness-banner" role="status" hidden><div class="staleness-inner"><span class="staleness-dot" aria-hidden="true"></span><span id="staleness-text"></span></div></div>
<nav class="section-nav" aria-label="Dashboard sections"><div>${sectionLinks.map(([id, label]) => `<a href="#${id}">${label}</a>`).join("")}</div></nav>
<main>
${d.regimeSummary.length ? `<aside class="regime-banner" aria-label="Market regime summary"><div class="regime-header"><span class="regime-kicker">Market Regime</span><span class="regime-date">${escape(d.dateLabel)}</span></div><p class="regime-text">${d.regimeSummary.map(escape).join(" ")}</p></aside>` : ""}
<section id="bitcoin-snapshot" class="dashboard-section">${sectionHeading("Bitcoin Snapshot", "Headline metrics — market, on-chain, and sentiment.")}<div class="visual-block" data-newsletter-visual="bitcoin-snapshot-market-data"><h3 id="market-data">Market Data</h3><div class="metric-grid">${d.metrics.slice(0, 3).map(card).join("")}</div></div><h3 id="on-chain-data">On-chain Data</h3><div class="metric-grid">${d.metrics.slice(3).map(card).join("")}</div><h3 id="investor-sentiment">Investor Sentiment</h3><div class="metric-grid sentiment-grid">${sentiment}</div></section>
<section id="bitcoin-price" class="dashboard-section" data-newsletter-visual="bitcoin-price">${sectionHeading("Bitcoin Price", "Price vs on-chain valuation models and moving averages.")}<h3 id="price-outlook">Secret Satoshis ${d.year} Price Outlook</h3>${cases ? `<div class="case-grid">${cases}</div>` : `<p class="muted">The ${d.year} price targets are pending. The chart shows support and resistance levels.</p>`}${chart(d.charts[0].id, d.charts[0].title)}<div class="section-cta"><a href="https://charts.secretsatoshis.com/">Explore all 54 full-screen charts on Charts →</a><a href="https://agent21.secretsatoshis.com/">Ask Agent 21 about today’s market →</a></div></section>
${d.etf ? etfSection(d.etf) : ""}
<section id="performance" class="dashboard-section">${sectionHeading("Performance", "Compare Bitcoin and other assets’ returns across the same periods.")}${performanceSection(d)}</section>
<section id="correlation" class="dashboard-section">${sectionHeading("Correlation", "Return correlations across Bitcoin and major markets.")}${correlationSection(d)}</section>
<section id="monthly-bitcoin-price-return-heatmap" class="dashboard-section" data-newsletter-visual="monthly-return-heatmap">${sectionHeading("Monthly Bitcoin Price Return Heatmap", "Monthly returns by year, measured from the previous period’s close.")}<h3 id="statistical-reference">Statistical Reference</h3>${heatmap(d.heatmap.reference, d, true)}<h3 id="historical-returns-by-year">Historical Returns by Year</h3>${heatmap(d.heatmap.years, d)}</section>
<section id="seasonal-returns" class="dashboard-section">${sectionHeading("Seasonal Returns", "Compare this month’s and this year’s price paths with historical years.")}${d.charts
    .slice(1)
    .map(
      (p, i) =>
        `<div class="seasonal-block" data-newsletter-visual="seasonal-${i === 0 ? "mtd" : "ytd"}"><h3 id="${i === 0 ? "mtd" : "ytd"}-returns-comparison">${escape(p.title)}</h3>${chart(p.id, p.title)}</div>`,
    )
    .join("")}</section>
<section id="relative-valuation" class="dashboard-section" data-quarterly-visual="relative-valuation">${sectionHeading("Relative Valuation", "Bitcoin’s hypothetical price if its market cap matched each reference asset. These are comparison scenarios, not forecasts.")}${relativeTable(d)}</section>
<section id="network-fundamentals" class="dashboard-section">${sectionHeading("Network Fundamentals", "Network health, security &amp; on-chain economics.")}${fundamentalsTable(d)}<div class="section-cta"><a href="https://charts.secretsatoshis.com/">View on-chain &amp; mining charts →</a><a href="https://newsletter.secretsatoshis.com/">Subscribe to the weekly Market Outlook →</a><a href="https://agent21.secretsatoshis.com/">Ask Agent 21 about today’s market →</a></div></section>
<section id="bitcoin-roi-by-time-frame" class="dashboard-section">${sectionHeading("Bitcoin ROI by Time Frame", "Returns by holding period.")}${table(
    ["Period", "ROI", "Start Price"],
    d.roi.map((r) => [escape(r["Time Frame"]), delta(r["ROI (%)"], 1), format(r["Start Price"], "usd")]),
    "Bitcoin holding-period returns",
    "roi",
  )}</section>
</main>
<footer class="site-footer"><div class="footer-inner"><div class="footer-top"><div><a class="brand" href="https://secretsatoshis.com/"><span class="accent">//</span> SECRET SATOSHIS</a><p>Bitcoin market analysis for long-term investors</p></div>${footerGroup("Platform", NAV_LINKS.slice(0, 3))}${footerGroup("Data", [
    ["https://dashboard.secretsatoshis.com/", "Market Dashboard"],
    ["https://charts.secretsatoshis.com/", "Chart Library"],
    ["https://github.com/SecretSatoshis", "GitHub"],
  ])}${footerGroup("Connect", [
    ["https://x.com/SecretSatoshis", "𝕏 @SecretSatoshis"],
    ["https://linkedin.com/company/secretsatoshis/", "LinkedIn"],
    ["https://treybrunson.com/", "TreyBrunson.com"],
  ])}</div><div class="footer-bottom"><span>© ${d.year} Secret Satoshis · Don’t trust. Verify.</span><a href="https://www.tradingview.com/">Charts by TradingView</a><a href="/shared-chart/assets/NOTICE">Chart attribution</a><a href="/shared-chart/assets/LICENSE">Apache 2.0 license</a></div></div></footer>
</body></html>`;
}
