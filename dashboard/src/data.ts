import Papa from "papaparse";

export type Row = Record<string, string>;
export type Tables = Record<string, Row[]>;
export interface ReleaseManifest {
  schema_version: number;
  report_date: string;
  release_id: string;
  revision?: string;
  etf_sessions?: string[];
  generated_at: string;
  files: Record<string, { sha256: string; size_bytes: number }>;
}
export interface Series {
  id: string;
  name: string;
  axis: string;
  role: string;
  color: string;
  lineWidth: number;
  lineStyle: string;
  opacity: number;
  start: number;
  values: (number | null)[];
}
export interface Candle {
  time: string;
  periodEnd: string;
  observationDate: string;
  complete: boolean;
  open: number;
  high: number;
  low: number;
  close: number;
}
export interface ChartPayload {
  revision?: string;
  schemaVersion: 2;
  id: string;
  family: string;
  title: string;
  description: string;
  category: string;
  source: string;
  reportDate: string;
  coverage: string;
  axisKind: "time" | "days";
  axes: Record<string, { unit: string; label: string; mode: string }>;
  defaultRange: string;
  ranges?: string[];
  x: (string | number)[];
  series: Series[];
  events: { date: string; name: string; originalDate?: string }[];
  unavailable: string[];
  readingPoint: string | number;
  note: string;
  defaultPresentation?: string;
  defaultInterval?: string;
  rangeAnchorDate?: string;
  rangeEndDate?: string;
  referenceLines?: {
    name: string;
    price: number;
    color: string;
    type?: string;
    startDate?: string;
    lineStyle?: "solid" | "dashed";
    labelAlign?: "left" | "right";
  }[];
  candleViews?: Record<
    string,
    {
      x: string[];
      series?: Series[];
      candles?: Candle[];
      events: ChartPayload["events"];
      readingPoint: string;
      interval: string;
      offset?: number;
      ohlc?: number[][];
    }
  >;
  xAxisLabel?: string;
  seriesOrder?: string[];
  defaultHiddenSeries?: string[];
}
export interface EtfFundRow {
  fund: string;
  btcHeld: number;
  netAssetsUsd: number | null;
  marketSharePct: number | null;
  flowBtc: number | null;
  flowUsd: number | null;
  flow7dUsd: number | null;
  btcSource: string;
  usesDailyFeed7d: boolean;
  flowSource7d: string;
}
export interface EtfSummary {
  asOf: string;
  asOfLabel: string;
  expectedSession: string | null;
  delayed: boolean;
  quality1d: string;
  quality7d: string;
  quality30d: string;
  fundCount: number;
  totalBtc: number;
  supplySharePct: number | null;
  totalAumUsd: number | null;
  latestFlowBtc: number | null;
  latestFlowUsd: number | null;
  flow7dBtc: number | null;
  flow7dUsd: number | null;
  flow30dBtc: number | null;
  flow30dUsd: number | null;
  cumulativeFlowUsd: number | null;
  entryPrice: number | null;
  funds: EtfFundRow[];
}
export interface Metric {
  name: string;
  title: string;
  value: number | null;
  change: number | null;
  history: { date: string; value: number | null }[];
  format: string;
  description: string;
  downIsGood?: boolean;
}
export interface DashboardData {
  revision?: string;
  reportDate: string;
  dateLabel: string;
  month: string;
  year: string;
  regimeSummary: string[];
  metrics: Metric[];
  sentiment: {
    supplyInProfit: number | null;
    sentiment: string;
    nupl7d: number | null;
    valuation: string;
  };
  etf: EtfSummary | null;
  performance: { id: string; title: string; rows: Row[] }[];
  correlations: CorrelationMatrices | null;
  heatmap: { reference: Row[]; years: Row[] };
  relative: (Row & { btcShare: string })[];
  relativeRankChanges: RelativeRankChanges | null;
  fundamentals: Row[];
  roi: Row[];
  cases: Row[];
  charts: ChartPayload[];
}

export const inputFiles = [
  "summary_table.csv",
  "summary_history.csv",
  "fundamentals_table.csv",
  "performance_table.csv",
  "monthly_heatmap_data.csv",
  "relative_value_comparison.csv",
  "roi_table.csv",
  "onchain_price_models.csv",
  "mtd_price_paths.csv",
  "ytd_price_paths.csv",
  "price_outlook.csv",
  "bitcoin_candles.csv.gz",
];
export const CORRELATION_FILE = "correlation_matrix.csv";
export const correlationPeriods = [30, 90, 365];
export type CorrelationMatrices = Record<number, Row[]>;
export const RELATIVE_RANK_FILE = "relative_value_rank_changes.csv";
export const ETF_TOTALS_FILE = "etf_totals_daily.csv";
export const ETF_DAILY_FILE = "etf_daily.csv";
export const relativeRankRollingPeriods = ["7d", "30d", "90d", "365d"] as const;
export const relativeRankPeriods = ["daily", "wtd", "qtd", "ytd", ...relativeRankRollingPeriods] as const;
export type RelativeRankPeriod = typeof relativeRankPeriods[number];
export interface RelativeRankChange {
  currentDate: string;
  baselineDate: string;
  currentRank: number | null;
  previousRank: number | null;
  change: number | null;
  comparableChange?: number;
  status: "available" | "missing_current" | "missing_baseline" | "missing_both";
}
export type RelativeRankChanges = Record<RelativeRankPeriod, Record<string, RelativeRankChange>>;

export function relativeRankBaselines(date: string): Record<RelativeRankPeriod, string> {
  const current = new Date(iso(date) + "T00:00:00Z");
  const label = (d: Date) => d.toISOString().slice(0, 10);
  const before = (d: Date, days = 1) => {
    d.setUTCDate(d.getUTCDate() - days);
    return label(d);
  };
  return {
    daily: before(new Date(current)),
    wtd: before(new Date(current), ((current.getUTCDay() + 6) % 7) + 1),
    qtd: before(new Date(Date.UTC(current.getUTCFullYear(), Math.floor(current.getUTCMonth() / 3) * 3, 1))),
    ytd: before(new Date(Date.UTC(current.getUTCFullYear(), 0, 1))),
    "7d": before(new Date(current), 7),
    "30d": before(new Date(current), 30),
    "90d": before(new Date(current), 90),
    "365d": before(new Date(current), 365),
  };
}

export function readRelativeRankChanges(t: Tables, date: string): RelativeRankChanges | null {
  const rows = t[RELATIVE_RANK_FILE];
  if (!rows) return null;
  const assets = t["relative_value_comparison.csv"];
  const fields = ["Asset", "Timeframe", "Current Date", "Baseline Date", "Current Rank", "Previous Rank", "Change", "Status"];
  const baselines = relativeRankBaselines(date);
  const invalid = (reason: string): never => { throw new Error(`${RELATIVE_RANK_FILE}: ${reason}`); };
  // Accept the two earlier release formats without substituting calendar ranks for
  // rolling windows. A partially populated new format remains an error.
  const periods = rows.some(row => ["30d", "90d", "365d"].includes(row.Timeframe))
    ? relativeRankPeriods : relativeRankPeriods.filter(period =>
      ["daily", "wtd", "qtd", "ytd"].includes(period) ||
      (period === "7d" && rows.some(row => row.Timeframe === "7d")));
  if (rows.length !== assets.length * periods.length) invalid(`expected ${periods.length} comparisons per asset`);
  const result = Object.fromEntries(relativeRankPeriods.map((period) => [period, Object.create(null)])) as RelativeRankChanges;
  for (const row of rows) {
    if (Object.keys(row).length !== fields.length || fields.some((field) => !(field in row))) invalid("invalid columns");
    const period = row.Timeframe as RelativeRankPeriod;
    const asset = assets.find((r) => r.Asset === row.Asset);
    if (!asset) return invalid("unknown asset");
    if (!relativeRankPeriods.includes(period) || Object.hasOwn(result[period], row.Asset)) invalid("invalid or duplicate asset/timeframe");
    if (row["Current Date"] !== date || row["Baseline Date"] !== baselines[period]) invalid("comparison dates do not match the report");
    const rank = (field: string) => {
      const value = num(row[field]);
      if (row[field].trim() && value === null) invalid(`invalid ${field}`);
      if (value !== null && (!Number.isInteger(value) || value < 1 || value > assets.length)) invalid(`invalid ${field}`);
      return value;
    };
    const currentRank = rank("Current Rank"), previousRank = rank("Previous Rank");
    const cap = num(asset["Market Cap (USD)"]);
    const expectedRank = cap === null || cap <= 0 ? null : 1 + assets.filter((r) => (num(r["Market Cap (USD)"]) ?? -Infinity) > cap).length;
    if (currentRank !== expectedRank) invalid("current rank disagrees with valuation table");
    const status = currentRank === null && previousRank === null ? "missing_both"
      : currentRank === null ? "missing_current" : previousRank === null ? "missing_baseline" : "available";
    const change = num(row.Change);
    if (row.Status !== status || (row.Change.trim() && change === null)
      || change !== (status === "available" ? previousRank! - currentRank! : null)) invalid("invalid availability or rank change");
    result[period][row.Asset] = { currentDate: date, baselineDate: baselines[period], currentRank, previousRank, change, status };
  }
  // Keep the published absolute ranks intact. Compare the same assets on both dates.
  for (const period of periods) {
    const entries = Object.values(result[period]);
    const shared = entries.filter((r) => r.status === "available");
    if (!entries.some((r) => r.status === "missing_current" || r.status === "missing_baseline")) continue;
    for (const row of shared) {
      const current = shared.filter((r) => r.currentRank! < row.currentRank!).length;
      const prior = shared.filter((r) => r.previousRank! < row.previousRank!).length;
      row.comparableChange = prior - current;
    }
  }
  return result;
}
// Older releases remain readable; new pipeline runs export correlations, rank changes, and ETF tables.
export function releaseInputFiles(release: ReleaseManifest): string[] {
  return [
    ...inputFiles,
    ...[CORRELATION_FILE, RELATIVE_RANK_FILE, ETF_TOTALS_FILE, ETF_DAILY_FILE].filter(
      (file) => release.files[file],
    ),
  ];
}
export const correlationGroups = [
  { category: "Bitcoin", title: "Bitcoin", tickers: ["BTC"] },
  { category: "Equity Market Indexes", title: "Broad equity markets", tickers: ["SPY", "QQQ", "IWM", "VXUS"] },
  { category: "Sectors", title: "Sectors", tickers: ["XLK", "XLF", "XLE", "XLRE"] },
  { category: "Macro Asset Classes", title: "Macro", tickers: ["DX-Y.NYB", "GLD", "AGG", "^SPGSCI"] },
  { category: "Bitcoin Industry Performance", title: "Bitcoin industry", tickers: ["MSTR", "XYZ", "COIN", "WGMI"] },
];
export const correlationLabel = (ticker: string) =>
  ({ "DX-Y.NYB": "DXY", "^SPGSCI": "GSCI" }[ticker] ?? ticker);
export const correlationName = (row: Row) =>
  ({ "SPY": "S&P 500", "IWM": "Russell 2000", "VXUS": "International Stocks", "^SPGSCI": "S&P Commodity Index" }[row.Ticker]
    ?? row.Asset.replace(/ - \[[^\]]+\]$/, "").replace(/ Sector ETF$/, "").replace(/ ETF$/, ""));

export function readCorrelationMatrix(t: Tables, date: string): CorrelationMatrices | null {
  const rows = t[CORRELATION_FILE];
  if (!rows) return null;
  const assets = correlationGroups.flatMap((group) => group.tickers).length;
  if (rows.length !== assets * correlationPeriods.length || rows.some((r) => !correlationPeriods.includes(Number(r["Window Days"]))))
    throw new Error(`${CORRELATION_FILE}: expected ${assets} assets for each 30/90/365-day window`);
  return Object.fromEntries(correlationPeriods.map((period) => [period,
    readCorrelationWindow(rows.filter((r) => Number(r["Window Days"]) === period), date, period, t["performance_table.csv"]),
  ]));
}
function readCorrelationWindow(rows: Row[], date: string, period: number, performanceRows?: Row[]): Row[] {
  const tickers = correlationGroups.flatMap((group) => group.tickers);
  const fields = ["Report Date", "Window Days", "Category", "Asset", "Ticker", ...tickers];
  const invalid = (reason: string): never => { throw new Error(`${CORRELATION_FILE}: ${reason}`); };
  if (rows.length !== tickers.length || new Set(rows.map((r) => r.Ticker)).size !== tickers.length)
    invalid("expected one row per asset");
  for (const row of rows) {
    if (Object.keys(row).length !== fields.length || fields.some((key) => !(key in row)))
      invalid("invalid matrix columns");
    const group = correlationGroups.find((g) => g.tickers.includes(row.Ticker));
    if (!group || group.category !== row.Category || !row.Asset?.trim()) invalid("invalid asset group");
    if (row["Report Date"] !== date || num(row["Window Days"]) !== period) invalid(`expected report-date ${period}-day window`);
    for (const ticker of tickers) {
      const value = num(row[ticker]);
      if (row[ticker].trim() && value === null) invalid("invalid correlation number");
      if (value !== null && Math.abs(value) > 1) invalid("correlation outside [-1, 1]");
      if (ticker === row.Ticker && value !== null && Math.abs(value - 1) > 1e-8) invalid("invalid diagonal");
    }
  }
  const ordered = tickers.map((ticker) => rows.find((r) => r.Ticker === ticker)!);
  for (const row of ordered) {
    for (const other of ordered) {
      const a = num(row[other.Ticker]), b = num(other[row.Ticker]);
      if ((a === null) !== (b === null) || (a !== null && b !== null && Math.abs(a - b) > 1e-8))
        invalid("matrix must be symmetric");
    }
    const performance = performanceRows?.find((r) => r.Asset === row.Asset);
    if (period === 90 && performance && "90 Day BTC Correlation" in performance) {
      const a = num(row.BTC), b = num(performance["90 Day BTC Correlation"]);
      if ((a === null) !== (b === null) || (a !== null && b !== null && Math.abs(a - b) > 1e-6))
        invalid("Bitcoin correlation differs from performance table");
    }
  }
  return ordered;
}
export const num = (value: unknown): number | null => {
  if (value == null || String(value).trim() === "") return null;
  const n = Number(value);
  return Number.isFinite(n) ? n : null;
};
export function parseCSV(text: string, name: string): Row[] {
  const parsed = Papa.parse<Row>(text, {
    header: true,
    skipEmptyLines: "greedy",
    dynamicTyping: false,
  });
  if (
    parsed.errors.length ||
    (parsed.meta as Papa.ParseMeta & { renamedHeaders?: unknown })
      .renamedHeaders ||
    !parsed.data.length
  )
    throw new Error(`${name}: malformed, duplicate-header or empty CSV`);
  return parsed.data;
}
const fields: Record<string, { required: string[]; numeric: string[] }> = {
  "summary_table.csv": {
    required: ["Metric", "Value", "Label"],
    numeric: ["Value"],
  },
  "summary_history.csv": {
    required: ["date", "Metric", "Value"],
    numeric: ["Value"],
  },
  "fundamentals_table.csv": {
    required: [
      "Section",
      "Metric",
      "Current Value",
      "7 Days Ago",
      "7 Day Change (%)",
      "52W Low",
      "52W High",
    ],
    numeric: ["7 Day Change (%)"],
  },
  "performance_table.csv": {
    required: [
      "Category",
      "Asset",
      "Price",
      "7 Day Return (%)",
      "MTD Return (%)",
      "YTD Return (%)",
      "90 Day Return (%)",
    ],
    numeric: [
      "Price",
      "7 Day Return (%)",
      "30 Day Return (%)",
      "365 Day Return (%)",
      "2 Year Return (%)",
      "4 Year Return (%)",
      "WTD Return (%)",
      "MTD Return (%)",
      "YTD Return (%)",
      "90 Day Return (%)",
    ],
  },
  "monthly_heatmap_data.csv": {
    required: [
      "Year",
      "Jan",
      "Feb",
      "Mar",
      "Apr",
      "May",
      "Jun",
      "Jul",
      "Aug",
      "Sep",
      "Oct",
      "Nov",
      "Dec",
      "Yearly",
    ],
    numeric: [
      "Jan",
      "Feb",
      "Mar",
      "Apr",
      "May",
      "Jun",
      "Jul",
      "Aug",
      "Sep",
      "Oct",
      "Nov",
      "Dec",
      "Yearly",
    ],
  },
  "relative_value_comparison.csv": {
    required: [
      "Asset",
      "Market Cap (USD)",
      "BTC Price at Market Cap",
      "Move Needed (%)",
    ],
    numeric: ["Market Cap (USD)", "BTC Price at Market Cap", "Move Needed (%)"],
  },
  "roi_table.csv": {
    required: ["Time Frame", "ROI (%)", "Start Price"],
    numeric: ["ROI (%)", "Start Price"],
  },
  "onchain_price_models.csv": {
    required: [
      "date",
      "BTC Price",
      "Realized Price",
      "STH Realized Price",
      "3x Realized Price",
      "3-month MA",
      "200-day MA",
      "1-year MA",
      "200-week MA",
    ],
    numeric: [
      "BTC Price",
      "Realized Price",
      "STH Realized Price",
      "3x Realized Price",
      "3-month MA",
      "200-day MA",
      "1-year MA",
      "200-week MA",
    ],
  },
  "price_outlook.csv": {
    required: ["label", "price", "type", "color", "outlook_year"],
    numeric: ["price", "outlook_year"],
  },
  "bitcoin_candles.csv": {
    required: [
      "interval",
      "period_start",
      "period_end",
      "observation_date",
      "complete",
      "Open",
      "High",
      "Low",
      "Close",
    ],
    numeric: ["Open", "High", "Low", "Close"],
  },
};
export function validateTables(t: Tables) {
  for (const name of inputFiles.map((n) => n.replace(".gz", ""))) {
    const rows = t[name];
    if (!rows?.length) throw new Error(`Missing table ${name}`);
    const specification = fields[name] ?? {
      required: [name.startsWith("mtd") ? "day" : "day_of_year"],
      numeric: Object.keys(rows[0]),
    };
    for (const key of specification.required)
      if (!(key in rows[0])) throw new Error(`${name}: missing field ${key}`);
    for (const [i, row] of rows.entries())
      for (const key of specification.numeric)
        if (row[key]?.trim() && num(row[key]) === null)
          throw new Error(`${name}: invalid number in ${key}, row ${i + 2}`);
  }
}
export function iso(value: string): string {
  if (!/^\d{4}-\d{2}-\d{2}(?:[ T].*)?$/.test(value))
    throw new Error(`Invalid date ${value}`);
  const label = value.slice(0, 10);
  const d = new Date(label + "T00:00:00Z");
  if (!Number.isFinite(+d) || d.toISOString().slice(0, 10) !== label)
    throw new Error(`Invalid date ${value}`);
  return label;
}
const needed = (value: unknown, label: string): number => {
  const n = num(value);
  if (n === null) throw new Error(`Missing numeric ${label}`);
  return n;
};
const series = (
  id: string,
  name: string,
  values: (number | null)[],
  color: string,
  role = "normal",
): Series => ({
  id,
  name,
  values,
  color,
  role,
  axis: "right",
  lineWidth: role === "highlight" ? 3 : 2,
  lineStyle: "solid",
  opacity: 1,
  start: 0,
});
function baseChart(id: string, title: string, date: string): ChartPayload {
  return {
    schemaVersion: 2,
    id,
    title,
    description: "",
    category: "Market Dashboard",
    source: "Data Source: BRK",
    reportDate: date,
    coverage: date,
    axisKind: "time",
    axes: {
      right: { unit: "USD", label: "Bitcoin Price (USD)", mode: "linear" },
    },
    defaultRange: "ALL",
    x: [],
    series: [],
    events: [],
    unavailable: [],
    readingPoint: date,
    note: "Daily observations.",
    family: "timeseries",
  };
}
function futureCalendar(
  start: string,
  end: string,
  interval = "daily",
): string[] {
  const result: string[] = [],
    d = new Date(start + "T00:00:00Z");
  for (;;) {
    if (interval === "monthly") d.setUTCMonth(d.getUTCMonth() + 1, 1);
    else d.setUTCDate(d.getUTCDate() + (interval === "weekly" ? 7 : 1));
    const label = d.toISOString().slice(0, 10);
    if (label > end) return result;
    result.push(label);
  }
}
function yearOffset(date: string, years: number): string {
  const result = new Date(date + "T00:00:00Z"), month = result.getUTCMonth();
  result.setUTCFullYear(result.getUTCFullYear() + years);
  if (result.getUTCMonth() !== month) result.setUTCDate(0);
  return result.toISOString().slice(0, 10);
}
export function pricePayload(
  t: Tables,
  date: string,
  colors: Record<string, string>,
  events: { name: string; dates: string[] }[],
): ChartPayload {
  if (iso(t["onchain_price_models.csv"].at(-1)!.date) !== date)
    throw new Error("Price history cutoff differs from the report date");
  const rows = t["onchain_price_models.csv"].filter((r) => iso(r.date) <= date);
  const x = rows.map((r) => iso(r.date));
  if (
    x.at(-1) !== date ||
    new Set(x).size !== x.length ||
    x.some((d, i) => i > 0 && d <= x[i - 1])
  )
    throw new Error(
      "Price history must be unique, ordered and reach the report date",
    );
  const mapping = [
    ["price_close", "BTC Price", "Bitcoin Price"],
    ["realized_price", "Realized Price", "Realized Price"],
    ["sth_realized_price", "STH Realized Price", "STH Realized Price"],
    ["realizedcap_multiple_3", "3x Realized Price", "3× Realized Price"],
    ["90_day_ma_price_close", "3-month MA", "3-month MA"],
    ["200_day_ma_price_close", "200-day MA", "200-day MA"],
    ["365_day_ma_price_close", "1-year MA", "1-year MA"],
    ["200_week_ma_price_close", "200-week MA", "200-week MA"],
  ];
  const p = baseChart(
    "dashboard-price-outlook",
    `Secret Satoshis ${date.slice(0, 4)} Price Outlook`,
    date,
  );
  p.series = mapping.map(([id, key, name]) =>
    series(
      id,
      name,
      rows.map((r) => num(r[key])),
      colors[id],
      id === "price_close" ? "highlight" : "normal",
    ),
  );
  if (p.series.find((s) => s.id === "price_close")!.values.at(-1) === null)
    throw new Error("Bitcoin price must reach the report date");
  p.unavailable = p.series
    .filter((s) => s.values.at(-1) === null)
    .map((s) => s.name);
  p.series.sort((a, b) =>
    a.id === "price_close"
      ? -1
      : b.id === "price_close"
        ? 1
        : (b.values.at(-1) ?? -Infinity) - (a.values.at(-1) ?? -Infinity),
  );
  // The shared renderer sorts the legend at the displayed date, keeping Bitcoin first.
  p.events = [
    ...events.flatMap((e) => e.dates.map((d) => ({ date: d, name: e.name }))),
    { date: date.slice(0, 4) + "-01-01", name: date.slice(0, 4) + " Start" },
  ]
    .filter((e) => e.date >= x[0] && e.date <= date)
    .sort((a, b) => a.date.localeCompare(b.date));
  const end = yearOffset(date, 1);
  p.x = [...x, ...futureCalendar(date, end)];
  p.rangeAnchorDate = date;
  p.rangeEndDate = end;
  p.coverage = `${x[0]}/${date}`;
  // Two years of observations plus a year of empty space for level labels.
  p.defaultRange = "2Y";
  p.ranges = ["YTD", "1Y", "2Y", "4Y", "10Y", "ALL"];
  p.defaultPresentation = "candles";
  p.defaultInterval = "weekly";
  p.referenceLines = t["price_outlook.csv"]
    // Earlier releases have no date column; retain their three annual case lines.
    .filter((r) => r.type === "case" || r.start_date?.trim())
    .map((r) => ({
      name: r.type === "case" ? r.label : r.label.replace(/^(?:Support|Resistance)\s+\$[\d,.]+\s*[-–—]\s*/i, ""),
      price: needed(r.price, "outlook level price"),
      color: r.color,
      ...(r.type === "case"
        ? { labelAlign: "right" as const }
        : {
            type: r.type,
            startDate: iso(r.start_date),
            lineStyle: "solid" as const,
            labelAlign: "right" as const,
          }),
    }))
    .sort((a, b) => a.price - b.price);
  p.candleViews = {};
  const byDate = new Map(x.map((d, i) => [d, i]));
  for (const interval of ["daily", "weekly", "monthly"]) {
    const source = t["bitcoin_candles.csv"].filter(
      (r) =>
        r.interval === interval &&
        iso(r.period_start) >= x[0] &&
        iso(r.observation_date) <= date,
    );
    const candles = source.map((r) => ({
      time: iso(r.period_start),
      periodEnd: iso(r.period_end),
      observationDate: iso(r.observation_date),
      complete: r.complete.toLowerCase() === "true",
      open: needed(r.Open, "open"),
      high: needed(r.High, "high"),
      low: needed(r.Low, "low"),
      close: needed(r.Close, "close"),
    }));
    if (!candles.length || candles.at(-1)!.observationDate !== date)
      throw new Error(`${interval} candles must reach ${date}`);
    if (
      source.some(
        (r) => !["true", "false"].includes(r.complete.toLowerCase()),
      ) ||
      candles.some(
        (c, i) =>
          !byDate.has(c.observationDate) ||
          c.time > c.observationDate ||
          c.observationDate > c.periodEnd ||
          c.complete !== c.periodEnd <= date ||
          (i > 0 && c.time <= candles[i - 1].time) ||
          c.high < Math.max(c.open, c.close, c.low) ||
          c.low > Math.min(c.open, c.close, c.high),
      )
    )
      throw new Error(`Invalid ${interval} candles`);
    if (
      interval === "daily" &&
      candles.some(
        (c) =>
          Math.abs(
            c.close -
              needed(
                rows[byDate.get(c.observationDate)!]["BTC Price"],
                "daily price",
              ),
          ) > 0.001,
      )
    )
      throw new Error("Candle and model prices disagree");
    const dates = candles.map((c) => c.time);
    const viewEvents = p.events.flatMap((e) => {
      const c = candles.find(
        (c) => c.time <= e.date && c.observationDate >= e.date,
      );
      return c ? [{ ...e, date: c.time, originalDate: e.date }] : [];
    });
    if (interval === "daily") {
      // The shared renderer reconstructs daily series from top-level `series` + `offset`
      // and daily candles from `ohlc` + `x`, avoiding 2x payload duplication.
      p.candleViews[interval] = {
        x: [...dates, ...futureCalendar(dates.at(-1)!, end, interval)],
        events: viewEvents,
        readingPoint: dates.at(-1)!,
        interval,
        offset: x.indexOf(dates[0]),
        ohlc: candles.map((c) => [c.open, c.high, c.low, c.close]),
      };
    } else {
      p.candleViews[interval] = {
        x: [...dates, ...futureCalendar(dates.at(-1)!, end, interval)],
        candles,
        series: p.series.map((s) => ({
          ...s,
          values: candles.map(
            (c) => s.values[byDate.get(c.observationDate)!] ?? null,
          ),
        })),
        events: viewEvents,
        readingPoint: dates.at(-1)!,
        interval,
      };
    }
  }
  return p;
}
// Outlier years included in Average/Median calculations but hidden by default on initial chart load
// so their scale does not flatten every other year until toggled on in the legend.
export const DEFAULT_HIDDEN_SEASONAL_YEARS = ["2017"];
export function seasonalPayload(
  rows: Row[],
  date: string,
  period: "mtd" | "ytd",
): ChartPayload {
  const key = period === "mtd" ? "day" : "day_of_year",
    year = date.slice(0, 4);
  const years = Object.keys(rows[0])
    .filter((k) => /^\d{4}$/.test(k))
    .sort();
  if (years.at(-1) !== year)
    throw new Error(`${period} paths do not match the report year`);
  const p = baseChart(
    `dashboard-seasonal-${period}`,
    `Bitcoin ${period === "mtd" ? new Date(date + "T00:00:00Z").toLocaleDateString("en-US", { month: "long", timeZone: "UTC" }) : year} ${period.toUpperCase()} Returns Comparison`,
    date,
  );
  p.family = "seasonal";
  p.axisKind = "days";
  p.x = rows.map((r) => needed(r[key], key));
  if (
    p.x[0] !== 0 ||
    p.x.some((x, i) => i > 0 && Number(x) !== Number(p.x[i - 1]) + 1)
  )
    throw new Error("Seasonal calendar must start at zero and be contiguous");
  const last = rows.findLastIndex((r) => num(r[year]) !== null);
  const d = new Date(date + "T00:00:00Z");
  const ordinal =
    Math.floor((+d - Date.UTC(d.getUTCFullYear(), 0, 1)) / 86400000) + 1;
  const leap =
    d.getUTCFullYear() % 4 === 0 &&
    (d.getUTCFullYear() % 100 !== 0 || d.getUTCFullYear() % 400 === 0);
  const expected =
    period === "mtd"
      ? d.getUTCDate()
      : ordinal - (leap && d.getUTCMonth() >= 2 ? 1 : 0);
  // February 29 has no observation on the shared 365-day calendar.
  const position =
    period === "ytd" && leap && d.getUTCMonth() === 1 && d.getUTCDate() === 29
      ? 59
      : expected;
  if (last !== position)
    throw new Error(`${period} current path must end at the report cutoff`);
  const past = years.filter((y) => y !== year);
  const hiddenByDefault = DEFAULT_HIDDEN_SEASONAL_YEARS.filter((y) =>
    past.includes(y),
  );
  if (hiddenByDefault.length) {
    p.defaultHiddenSeries = hiddenByDefault;
  }
  p.series = years.map((y, i) =>
    series(
      y,
      y,
      rows.map((r) => num(r[y])),
      y === year
        ? "#F7931A"
        : `hsl(214, ${Math.round(44 + (i / Math.max(1, past.length - 1)) * 28)}%, ${Math.round(34 + (i / Math.max(1, past.length - 1)) * 40)}%)`,
      y === year ? "highlight" : "historical",
    ),
  );
  const values = rows.map((r) =>
    past
      .map((y) => num(r[y]))
      .filter((n): n is number => n !== null)
      .sort((a, b) => a - b),
  );
  p.series.push(
    series(
      "median",
      "Median",
      values.map((v) =>
        v.length
          ? v.length % 2
            ? v[Math.floor(v.length / 2)]
            : (v[v.length / 2 - 1] + v[v.length / 2]) / 2
          : null,
      ),
      "#e4e4ef",
      "median",
    ),
    series(
      "mean",
      "Average",
      values.map((v) =>
        v.length ? v.reduce((a, b) => a + b, 0) / v.length : null,
      ),
      "#00FF88",
      "mean",
    ),
  );
  p.series.find((s) => s.id === "median")!.lineStyle = "dashed";
  // Let the renderer pin the current year/Median/Average, then rank history by value.
  p.readingPoint = position;
  p.xAxisLabel = period === "mtd" ? "Day of Month" : "Day of Year";
  p.axes.right.label =
    period === "mtd"
      ? "Indexed to Month Start ($)"
      : "Indexed to Year Start ($)";
  p.note =
    `Historical paths are rebased comparisons. Average and Median include all prior years (${DEFAULT_HIDDEN_SEASONAL_YEARS.join(", ")} hidden by default on the chart; toggle in legend) and exclude the current year. YTD removes February 29.`;
  p.coverage = `2014/${date}`;
  return p;
}
export function readEtfSummary(t: Tables, supply: number | null, sessions: string[] = []): EtfSummary | null {
  const totalsRows = t[ETF_TOTALS_FILE];
  const dailyRows = t[ETF_DAILY_FILE];
  if (!totalsRows?.length || !dailyRows?.length) return null;

  const totals = totalsRows
    .map((r) => ({
      date: iso(r.date),
      quality: r.flow_status || "unclassified",
      totalBtc: num(r.total_btc),
      flowBtc: num(r.total_flow_btc),
      flowUsd: num(r.total_flow_usd),
      aumUsd: num(r.total_net_assets_usd),
      funds: num(r.funds),
      cumFlowUsd: num(r.cumulative_flow_usd),
      entryPrice: num(r.flow_weighted_entry_price),
    }))
    .filter((r): r is typeof r & { totalBtc: number } => r.totalBtc !== null)
    .sort((a, b) => a.date.localeCompare(b.date));
  if (!totals.length) return null;

  const latest = totals.at(-1)!;
  const expectedSession = sessions.at(-1) ?? null;
  const delayed = expectedSession !== null && latest.date !== expectedSession;
  const asOfMs = Date.parse(latest.date + "T00:00:00Z");
  const cutoffIso = (days: number) =>
    new Date(asOfMs - days * 86400000).toISOString().slice(0, 10);
  const observed = new Set(totals.map((r) => r.date));
  if (observed.size !== totals.length) throw new Error("Duplicate ETF session");
  const quality = (days: number) => {
    const start = cutoffIso(days);
    if (sessions.some((d) => d > start && d <= latest.date && !observed.has(d))) return "incomplete";
    const values = totals.filter((r) => r.date > start);
    if (values.some((r) => r.flowUsd === null || r.flowBtc === null)) return "incomplete";
    for (const level of ["incomplete", "provisional", "estimated"])
      if (values.some((r) => r.quality === level)) return level;
    return values.every((r) => r.quality === "complete") ? "complete" : "unclassified";
  };
  const sumWindow = (days: number, pick: (r: typeof latest) => number | null) => {
    if (quality(days) === "incomplete") return null;
    const start = cutoffIso(days);
    const values = totals
      .filter((r) => r.date > start && r.date <= latest.date)
      .map(pick);
    if (!values.length || values.includes(null)) return null;
    return values.reduce<number>((a, b) => a + (b ?? 0), 0);
  };

  const start7d = cutoffIso(7);
  const flow7dByFund = new Map<string, number>();
  const dailyFeedFunds = new Set<string>();
  const sources = new Map<string, Set<string>>();
  const reported = new Map<string, Set<string>>();
  const expected7d = sessions.filter((d) => d > start7d && d <= latest.date);
  const incompleteFunds = new Set<string>();
  for (const r of dailyRows) {
    const d = iso(r.date);
    if (d <= start7d || d > latest.date) continue;
    const dates = reported.get(r.fund) ?? new Set<string>();
    if (dates.has(d)) throw new Error("Duplicate ETF fund/session");
    reported.set(r.fund, dates.add(d));
    const labels = sources.get(r.fund) ?? new Set<string>();
    const provisional = r.flow_source
      ? r.flow_source === "provisional"
      : ["provisional", "daily flows", "exact + daily flows"].includes(r.btc_source);
    if (provisional && (!r.flow_basis || /TFTC/i.test(r.flow_basis))) dailyFeedFunds.add(r.fund);
    const label = r.flow_basis || (r.flow_source === "holdings" ? "Holdings estimate"
      : r.flow_source === "shares" ? "Shares" : r.flow_source || "Calculated");
    sources.set(r.fund, labels.add(label));
    const f = num(r.flow_usd);
    if (f === null || r.flow_source === "unavailable" || (!r.flow_source && ["carried forward", "exact + unknown flow"].includes(r.btc_source)))
      incompleteFunds.add(r.fund);
    if (f !== null) flow7dByFund.set(r.fund, (flow7dByFund.get(r.fund) ?? 0) + f);
  }

  const latestFunds: EtfFundRow[] = dailyRows
    .filter((r) => iso(r.date) === latest.date)
    .map((r) => {
      const btcHeld = num(r.btc_held);
      if (btcHeld === null) return null;
      if (expected7d.some((d) => !reported.get(r.fund)?.has(d))) incompleteFunds.add(r.fund);
      const unavailable = r.flow_source === "unavailable" || (!r.flow_source && r.btc_source === "carried forward");
      return {
        fund: r.fund,
        btcHeld,
        netAssetsUsd: num(r.net_assets_usd),
        marketSharePct: num(r.market_share_pct),
        flowBtc: unavailable ? null : num(r.flow_btc),
        flowUsd: unavailable ? null : num(r.flow_usd),
        flow7dUsd: !incompleteFunds.has(r.fund) && flow7dByFund.has(r.fund) ? flow7dByFund.get(r.fund)! : null,
        btcSource: r.btc_source || "",
        usesDailyFeed7d: dailyFeedFunds.has(r.fund),
        flowSource7d: dailyFeedFunds.has(r.fund) ? "Includes TFTC" : [...(sources.get(r.fund) ?? [])].join(", "),
      };
    })
    .filter((r): r is EtfFundRow => r !== null)
    .sort((a, b) => b.btcHeld - a.btcHeld);

  const asOfLabel = new Date(asOfMs).toLocaleDateString("en-US", {
    month: "short",
    day: "numeric",
    year: "numeric",
    timeZone: "UTC",
  });

  return {
    asOf: latest.date,
    asOfLabel,
    expectedSession,
    delayed,
    quality1d: quality(1),
    quality7d: quality(7),
    quality30d: quality(30),
    fundCount: latest.funds ?? latestFunds.length,
    totalBtc: latest.totalBtc,
    supplySharePct:
      supply !== null && supply > 0 ? (latest.totalBtc / supply) * 100 : null,
    totalAumUsd: latest.aumUsd,
    latestFlowBtc: latest.flowBtc,
    latestFlowUsd: latest.flowUsd,
    flow7dBtc: sumWindow(7, (r) => r.flowBtc),
    flow7dUsd: sumWindow(7, (r) => r.flowUsd),
    flow30dBtc: sumWindow(30, (r) => r.flowBtc),
    flow30dUsd: sumWindow(30, (r) => r.flowUsd),
    cumulativeFlowUsd: latest.cumFlowUsd,
    entryPrice: latest.entryPrice,
    funds: latestFunds,
  };
}

function computeNupl7d(modelRows: Row[]): number | null {
  const recent = modelRows.slice(-7).map((r) => {
    const price = num(r["BTC Price"]);
    const realized = num(r["Realized Price"]);
    if (price === null || realized === null || price <= 0) return null;
    return (price - realized) / price;
  });
  if (recent.length < 7 || recent.some((v) => v === null)) return null;
  return (recent as number[]).reduce((a, b) => a + b, 0) / recent.length;
}

function formatCompactFlowUsd(value: number): string {
  const abs = Math.abs(value);
  const sign = value > 0 ? "+" : value < 0 ? "-" : "";
  if (abs >= 1e9) return `${sign}$${(abs / 1e9).toFixed(2)}B`;
  if (abs >= 1e6) return `${sign}$${(abs / 1e6).toFixed(1)}M`;
  return `${sign}$${Math.round(abs).toLocaleString("en-US")}`;
}

export function buildRegimeSummary(params: {
  dateLabel: string;
  modelRows: Row[];
  supplyInProfit: number | null;
  sentiment: string;
  nupl7d: number | null;
  valuation: string;
  etf: EtfSummary | null;
}): string[] {
  const { dateLabel, modelRows, supplyInProfit, sentiment, nupl7d, valuation, etf } = params;
  const latest = modelRows.at(-1);
  const price = num(latest?.["BTC Price"]);
  const ma200 = num(latest?.["200-day MA"]);
  const powerLaw = num(latest?.["Power Law Price"]);
  const allPrices = modelRows.slice(0, -1)
    .map((r) => num(r["BTC Price"]))
    .filter((v): v is number => v !== null && v > 0);
  const ath = allPrices.length ? Math.max(...allPrices) : null;

  const usd = (n: number) => `$${Math.round(n).toLocaleString("en-US")}`;
  const sentences: string[] = [];

  if (price !== null) {
    const parts = [`Bitcoin closed at ${usd(price)} on ${dateLabel}`];
    if (ma200 !== null && ma200 > 0) {
      const maDiffPct = ((price - ma200) / ma200) * 100;
      const dir = maDiffPct >= 0 ? "above" : "below";
      parts.push(`trading ${Math.abs(maDiffPct).toFixed(1)}% ${dir} its 200-day moving average (${usd(ma200)})`);
    }
    if (ath !== null && ath > 0) {
      const ddPct = ((price - ath) / ath) * 100;
      parts.push(
        price > ath
          ? `at a new daily closing all-time high`
          : price === ath ? "matching its previous closing high"
          : `${Math.abs(ddPct) < 0.1 ? "less than 0.1" : Math.abs(ddPct).toFixed(1)}% below its ${usd(ath)} closing ATH`,
      );
    }
    sentences.push(
      parts.length === 1
        ? `${parts[0]}.`
        : parts.length === 2
          ? `${parts[0]}, ${parts[1]}.`
          : `${parts[0]}, ${parts[1]} and ${parts[2]}.`,
    );
  }

  const nuplDetail =
    nupl7d !== null ? ` (7-day NUPL ${nupl7d.toFixed(2)}` : "";
  const profitDetail =
    supplyInProfit !== null
      ? nuplDetail
        ? `, ${supplyInProfit.toFixed(1)}% of supply in profit)`
        : ` (${supplyInProfit.toFixed(1)}% of supply in profit)`
      : nuplDetail
        ? ")"
        : "";
  const plMultiple =
    price !== null && powerLaw !== null && powerLaw > 0
      ? ` (${(price / powerLaw).toFixed(2)}× fair value)`
      : "";
  let second = `On-chain sentiment reads ${sentiment}${nuplDetail}${profitDetail} with Power Law valuation ${valuation}${plMultiple}`;
  if (etf?.delayed) {
    second += `. ETF data is delayed through ${etf.asOfLabel} (expected ${etf.expectedSession})`;
  } else if (etf && etf.flow7dUsd !== null) {
    second += `, while US spot ETFs saw ${formatCompactFlowUsd(etf.flow7dUsd)} in 7-day net flows through ${etf.asOfLabel} (${etf.quality7d}, ${(etf.totalBtc / 1e6).toFixed(2)}M BTC held)`;
  }
  sentences.push(`${second}.`);
  return sentences;
}
export function outlookCases(levels: Row[], date: string): Row[] {
  const year = date.slice(0, 4);
  if (levels.some((r) => r.outlook_year !== year))
    throw new Error("Outlook year differs from report year");
  for (const row of levels) {
    if (!["case", "support", "resistance"].includes(row.type))
      throw new Error("Unknown outlook level type");
    if (needed(row.price, "outlook price") <= 0)
      throw new Error("Outlook prices must be positive");
    if (("start_date" in row || "outlook_status" in row) && row.type !== "case") {
      const start = row.start_date;
      if (!/^\d{4}-\d{2}-\d{2}$/.test(start) ||
          !Number.isFinite(Date.parse(start)) ||
          new Date(start).toISOString().slice(0, 10) !== start || start > date)
        throw new Error(`Invalid outlook start date for ${row.label}`);
    }
  }
  const cases = levels
    .filter((r) => r.type === "case")
    .sort((a, b) => needed(a.price, "price") - needed(b.price, "price"));
  const status = levels[0]?.outlook_status ?? "approved";
  if (levels.some((row) => (row.outlook_status ?? "approved") !== status))
    throw new Error("Inconsistent outlook status");
  if (status === "pending") {
    if (cases.length || !["support", "resistance"].every((kind) => levels.some((row) => row.type === kind)))
      throw new Error("Pending outlook requires only dated technical levels");
  } else if (
    status !== "approved" ||
    cases.length !== 3 ||
    cases.some((row, i) => row.label !== ["Bear Case", "Base Case", "Bull Case"][i]) ||
    new Set(cases.map((row) => Number(row.price))).size !== 3
  ) {
    throw new Error("Three ordered Bear, Base and Bull cases are required");
  }
  return cases;
}

export function createDashboard(
  t: Tables,
  release: ReleaseManifest,
  colors: Record<string, string>,
  events: { name: string; dates: string[] }[],
): DashboardData {
  validateTables(t);
  const date = iso(release.report_date),
    year = date.slice(0, 4),
    d = new Date(date + "T00:00:00Z");
  if (release.schema_version !== 1 || release.release_id !== date)
    throw new Error("Invalid release manifest");
  const cases = outlookCases(t["price_outlook.csv"], date);
  const definitions = [
    ["Bitcoin Price USD", "Bitcoin Price", "usd", "BTC daily close in USD."],
    [
      "Bitcoin Market Cap",
      "Bitcoin Market Cap",
      "trillion",
      "Bitcoin market capitalization in USD.",
    ],
    [
      "Sats Per Dollar",
      "Sats Per Dollar",
      "number",
      "Satoshis one US dollar buys.",
    ],
    [
      "Bitcoin Supply",
      "Bitcoin Supply",
      "number",
      "Circulating Bitcoin supply.",
    ],
    [
      "Bitcoin Miner Revenue",
      "Bitcoin Miner Revenue",
      "million",
      "Miner revenue for the report day, USD.",
    ],
    [
      "Bitcoin Transaction Volume",
      "Bitcoin Transaction Volume",
      "billion",
      "On-chain transfer volume for the report day, USD.",
    ],
  ];
  const metrics = definitions.map(([name, title, format, description]) => {
    const history = t["summary_history.csv"]
      .filter((r) => r.Metric === name)
      .map((r) => ({ date: iso(r.date), value: num(r.Value) }))
      .sort((a, b) => a.date.localeCompare(b.date));
    if (
      history.length !== 31 ||
      history.some(
        (r, i) =>
          r.date !==
          new Date(+d - (30 - i) * 86400000).toISOString().slice(0, 10),
      )
    )
      throw new Error(
        `${name}: history must contain 31 unique dates through ${date}`,
      );
    const prior = new Date(+d - 30 * 86400000).toISOString().slice(0, 10),
      value = history.at(-1)!.value,
      start = history.find((r) => r.date === prior)?.value;
    const snapshot = t["summary_table.csv"].find((r) => r.Metric === name);
    const snapshotValue = num(snapshot?.Value);
    if (
      !snapshot ||
      (value === null) !== (snapshotValue === null) ||
      (value !== null &&
        snapshotValue !== null &&
        Math.abs(value - snapshotValue) >
          Math.max(1e-5, Math.abs(value) * 1e-8))
    )
      throw new Error(`${name}: snapshot disagreement`);
    return {
      name,
      title,
      format,
      description,
      history,
      value,
      change:
        value !== null && start != null && start !== 0
          ? (value - start) / start
          : null,
      downIsGood: name === "Sats Per Dollar",
    };
  });
  const summary = (name: string) =>
    t["summary_table.csv"].find((r) => r.Metric === name);
  const performance = [
    [
      "performance-indexes",
      "Stock Market Index Performance",
      "Equity Market Indexes",
    ],
    ["performance-sectors", "Sector Performance", "Sectors"],
    [
      "performance-macro",
      "Macro Asset Class Performance",
      "Macro Asset Classes",
    ],
    [
      "performance-bitcoin",
      "Bitcoin Industry Performance",
      "Bitcoin Industry Performance",
    ],
  ].map(([id, title, category]) => ({
    id,
    title,
    rows: t["performance_table.csv"]
      .filter((r) => r.Category === category || r.Asset === "Bitcoin - [BTC]")
      .sort((a, b) =>
        a.Asset === "Bitcoin - [BTC]"
          ? -1
          : b.Asset === "Bitcoin - [BTC]"
            ? 1
            : (num(b["7 Day Return (%)"]) ?? -Infinity) -
              (num(a["7 Day Return (%)"]) ?? -Infinity),
      ),
  }));
  const heat = t["monthly_heatmap_data.csv"];
  const btcCap = num(
    t["relative_value_comparison.csv"].find((r) => r.Asset === "Bitcoin")?.[
      "Market Cap (USD)"
    ],
  );
  const modelRows = t["onchain_price_models.csv"].filter((r) => iso(r.date) <= date);
  const nupl7d = computeNupl7d(modelRows);
  const supplyValue = num(summary("Bitcoin Supply")?.Value);
  const sessions = release.etf_sessions?.map(iso);
  if (sessions?.some((d, i) => d > date || (i > 0 && d <= sessions[i - 1]))) throw new Error("Invalid ETF session calendar");
  const etf = readEtfSummary(t, supplyValue, sessions);
  if (etf && etf.asOf > date) throw new Error("ETF data is newer than the report");
  const dateLabel = d.toLocaleDateString("en-US", {
    month: "short",
    day: "numeric",
    year: "numeric",
    timeZone: "UTC",
  });
  const supplyInProfit = num(summary("Bitcoin Supply in Profit (%)")?.Value);
  const sentimentLabel = summary("Bitcoin Market Sentiment")?.Label || "Unavailable";
  const valuationLabel = summary("Bitcoin Valuation")?.Label || "Unavailable";
  const regimeSummary = buildRegimeSummary({
    dateLabel,
    modelRows,
    supplyInProfit,
    sentiment: sentimentLabel,
    nupl7d,
    valuation: valuationLabel,
    etf,
  });
  return {
    revision: release.revision,
    reportDate: date,
    year,
    month: d.toLocaleDateString("en-US", { month: "long", timeZone: "UTC" }),
    dateLabel,
    regimeSummary,
    metrics,
    sentiment: {
      supplyInProfit,
      sentiment: sentimentLabel,
      nupl7d,
      valuation: valuationLabel,
    },
    etf,
    performance,
    correlations: readCorrelationMatrix(t, date),
    heatmap: {
      reference: ["Average", "Median", "4-Year Average"]
        .map((y) => heat.find((r) => r.Year === y)!)
        .filter(Boolean),
      years: heat
        .filter((r) => /^\d{4}$/.test(r.Year))
        .sort((a, b) => Number(b.Year) - Number(a.Year)),
    },
    relative: t["relative_value_comparison.csv"]
      .map<
        Row & { btcShare: string }
      >((r) => ({ ...r, btcShare: r.Asset === "Bitcoin" || btcCap === null || !num(r["Market Cap (USD)"]) ? "" : String((btcCap / needed(r["Market Cap (USD)"], "cap")) * 100) }))
      .sort(
        (a, b) =>
          (num(b["Market Cap (USD)"]) ?? -Infinity) -
          (num(a["Market Cap (USD)"]) ?? -Infinity),
      ),
    relativeRankChanges: readRelativeRankChanges(t, date),
    fundamentals: t["fundamentals_table.csv"]
      .slice()
      .sort((a, b) => a.Section.localeCompare(b.Section)),
    roi: t["roi_table.csv"],
    cases,
    charts: [
      pricePayload(t, date, colors, events),
      seasonalPayload(t["mtd_price_paths.csv"], date, "mtd"),
      seasonalPayload(t["ytd_price_paths.csv"], date, "ytd"),
    ],
  };
}
