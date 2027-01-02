import { test, after } from "node:test";
import assert from "node:assert/strict";
import {
  mkdtempSync,
  readFileSync,
  writeFileSync,
  rmSync,
  cpSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { resolve } from "node:path";
import { execFileSync } from "node:child_process";
import { loadVerified, prepareData, hash, root } from "../scripts/prepare-data";
import {
  createDashboard,
  buildRegimeSummary,
  readEtfSummary,
  outlookCases,
  seasonalPayload,
  parseCSV,
  num,
  iso,
  validateTables,
  type Row,
  CORRELATION_FILE,
  RELATIVE_RANK_FILE,
} from "../src/data";
import { renderDashboard, format, escape } from "../src/render";

const directory = mkdtempSync(resolve(tmpdir(), "ss-dashboard-reference-"));
execFileSync("tar", [
  "-xzf",
  resolve(root, "tests/fixtures/release-2026-09-29.tar.gz"),
  "-C",
  directory,
]);
after(() => rmSync(directory, { recursive: true, force: true }));
const { tables, release } = loadVerified(directory);
const colors = JSON.parse(
  readFileSync(resolve(root, "components/chart-colors.json"), "utf8"),
);
const events = JSON.parse(
  readFileSync(resolve(root, "components/chart-events.json"), "utf8"),
);
const reference = JSON.parse(
  readFileSync(
    resolve(root, "tests/fixtures/reference-2026-09-29.json"),
    "utf8",
  ),
);
const data = () =>
  createDashboard(structuredClone(tables), release, colors, events);

test("dashboard legends use the shared value sorter rather than fixed series lists", () => {
  for (const chart of data().charts) assert.equal(chart.seriesOrder, undefined, chart.id);
});

test("the published dashboard loads one shared Google Analytics tag", () => {
  const html = readFileSync(resolve(root, "build/index.html"), "utf8");
  assert.equal(html.split('src="/analytics.js?v=1"').length - 1, 1);
  assert.ok(readFileSync(resolve(root, "build/analytics.js"), "utf8").includes("https://secretsatoshis.com/js/analytics.js?v=1"));
});

test("the published agent map matches its dashboard release and links to built chart data", () => {
  const map = readFileSync(resolve(root, "build/llms.txt"), "utf8");
  const display = JSON.parse(readFileSync(resolve(root, "build/data/dashboard.json"), "utf8"));
  const manifest = JSON.parse(readFileSync(resolve(root, "build/data/manifest.json"), "utf8"));
  assert.ok(map.includes(`Data through ${display.reportDate}.`));
  assert.ok(map.includes(manifest.release_generated_at));
  assert.equal(display.reportDate, manifest.report_date);
  for (const metric of display.metrics) assert.ok(map.includes(metric.description));
  const links = [...map.matchAll(/https:\/\/dashboard\.secretsatoshis\.com\/data\/charts\/([^\s)]+\.json)/g)];
  assert.equal(links.length, display.charts.length);
  assert.equal(new Set(links.map((match) => match[1])).size, links.length);
  for (const [, filename] of links) {
    const chart = JSON.parse(readFileSync(resolve(root, "build/data/charts", filename), "utf8"));
    assert.equal(chart.reportDate, manifest.report_date);
  }
});

test("rank comparison inputs are optional and manifest hash checked", () => {
  assert.equal(data().relativeRankChanges, null);
  const copy = mkdtempSync(resolve(tmpdir(), "ss-rank-release-"));
  try {
    cpSync(directory, copy, { recursive: true });
    const csv = "Asset,Timeframe,Current Date,Baseline Date,Current Rank,Previous Rank,Change,Status\nBitcoin,wtd,2026-09-29,2026-09-27,11,12,1,available\n";
    const manifest = structuredClone(release);
    manifest.files[RELATIVE_RANK_FILE] = { sha256: hash(csv), size_bytes: Buffer.byteLength(csv) };
    writeFileSync(resolve(copy, RELATIVE_RANK_FILE), csv);
    writeFileSync(resolve(copy, "release_manifest.json"), JSON.stringify(manifest));
    assert.equal(loadVerified(copy).tables[RELATIVE_RANK_FILE][0].Asset, "Bitcoin");
    writeFileSync(resolve(copy, RELATIVE_RANK_FILE), csv.replace(",12,1,", ",13,2,"));
    assert.throws(() => loadVerified(copy), /manifest hash\/size mismatch/);
  } finally {
    rmSync(copy, { recursive: true, force: true });
  }
});

test("the new matrix is loaded only from its release manifest and hash checked", () => {
  const copy = mkdtempSync(resolve(tmpdir(), "ss-correlation-release-"));
  try {
    cpSync(directory, copy, { recursive: true });
    const csv = "Ticker,BTC\nBTC,1\n";
    const manifest = structuredClone(release);
    manifest.files[CORRELATION_FILE] = { sha256: hash(csv), size_bytes: Buffer.byteLength(csv) };
    writeFileSync(resolve(copy, CORRELATION_FILE), csv);
    writeFileSync(resolve(copy, "release_manifest.json"), JSON.stringify(manifest));
    assert.equal(loadVerified(copy).tables[CORRELATION_FILE][0].Ticker, "BTC");
    writeFileSync(resolve(copy, CORRELATION_FILE), "Ticker,BTC\nBTC,0\n");
    assert.throws(() => loadVerified(copy), /manifest hash\/size mismatch/);
  } finally {
    rmSync(copy, { recursive: true, force: true });
  }
});

test("frozen release: all eight price series, ranges, events and candle payloads agree with the reference", () => {
  const p = data().charts[0];
  for (const key of [
    "x",
    "events",
    "axes",
    "referenceLines",
    "defaultInterval",
    "defaultPresentation",
    "defaultRange",
    "ranges",
    "readingPoint",
    "rangeAnchorDate",
    "rangeEndDate",
  ] as const) {
    const expected =
      key === "referenceLines"
        ? reference.price.referenceLines.map((line: Record<string, unknown>) => ({
            ...line,
            labelAlign: "right",
          }))
        : reference.price[key];
    assert.deepEqual(p[key], expected, key);
  }
  for (const s of p.series) {
    const expected = reference.price.series.find(
      (e: { id: string }) => e.id === s.id,
    );
    assert.equal(hash(JSON.stringify(s.values)), expected.valuesHash, s.id);
    assert.equal(s.values.length, expected.valuesLength);
  }
  // Daily view omits redundant series/candles (reconstructed by renderer.js from offset + ohlc).
  assert.equal(p.candleViews!.daily.series, undefined);
  assert.equal(p.candleViews!.daily.candles, undefined);
  // Key order is part of the frozen payload fingerprint.
  for (const [interval, view] of Object.entries(p.candleViews!)) {
    const reconstructedCandles =
      view.candles ??
      view.ohlc!.map(([open, high, low, close], i) => ({
        time: view.x[i],
        periodEnd: view.x[i],
        observationDate: view.x[i],
        complete: true,
        open,
        high,
        low,
        close,
      }));
    const reconstructedSeries =
      view.series ??
      p.series.map((s) => ({
        ...s,
        start: 0,
        values: Array.from(
          { length: reconstructedCandles.length },
          (_, i) => s.values[view.offset! + i - s.start] ?? null,
        ),
      }));
    const ordered = {
      x: view.x,
      series: reconstructedSeries.map((s) => ({
        id: s.id,
        name: s.name,
        axis: s.axis,
        role: s.role,
        color: reference.price.series.find((e: { id: string }) => e.id === s.id)
          .color,
        lineWidth: s.lineWidth,
        lineStyle: s.lineStyle,
        opacity: s.opacity,
        start: s.start,
        values: s.values,
      })),
      candles: reconstructedCandles,
      events: view.events,
      readingPoint: view.readingPoint,
      interval: view.interval,
      ...(view.offset !== undefined
        ? { offset: view.offset, ohlc: view.ohlc }
        : {}),
    };
    assert.equal(
      hash(JSON.stringify(ordered)),
      reference.price.candleViews[interval].hash,
      interval,
    );
  }
});

test("price view anchors history to the data date and reserves a year without future observations", () => {
  const p = data().charts[0];
  assert.equal(p.defaultRange, "2Y");
  assert.equal(p.rangeAnchorDate, "2026-09-29");
  assert.equal(p.rangeEndDate, "2027-09-29");
  assert.equal(p.x.at(-1), p.rangeEndDate);
  for (const s of p.series)
    assert.ok(p.x[s.start + s.values.length - 1] <= p.reportDate);
  for (const [interval, view] of Object.entries(p.candleViews!)) {
    assert.ok(view.x.at(-1)! > p.reportDate);
    assert.ok(view.x.at(-1)! <= p.rangeEndDate!);
    if (interval === "daily") {
      assert.equal(view.x[view.ohlc!.length - 1], p.reportDate);
    } else {
      assert.equal(view.candles!.at(-1)!.observationDate, p.reportDate);
      assert.ok(view.series!.every(s => s.values.length === view.candles!.length));
    }
  }
});

test("January targets require the new year, distinct ordered prices and a single status", () => {
  const date = "2027-01-01";
  const levels = ["Bear Case", "Base Case", "Bull Case"].map((label, i) => ({
    label, type: "case", price: ["50000", "80000", "120000"][i],
    outlook_year: "2027", outlook_status: "approved",
  }));
  assert.deepEqual(outlookCases(levels, date), levels);
  for (const change of [
    { outlook_year: "2026" }, { price: "80000" }, { price: "90000" },
    { label: "Base Case" }, { outlook_status: "pending" }, { price: "0" },
  ]) {
    assert.throws(() => outlookCases([{ ...levels[0], ...change }, ...levels.slice(1)], date));
  }
  assert.throws(() => outlookCases(levels.slice(1), date));
  assert.throws(() => outlookCases(levels.map((row) => ({ ...row, outlook_status: "pending" })), date));
  const pending = ["support", "resistance"].map((type, i) => ({
    type, price: i ? "86130" : "46228.97", outlook_status: "pending", outlook_year: "2027",
    start_date: i ? "2025-03-25" : "2026-11-30",
  }));
  assert.deepEqual(outlookCases(pending, date), []);
  assert.throws(() => outlookCases(pending.map((row) => ({ ...row, outlook_status: "" })), date));
});

test("pending outlook retains market data and technical lines without annual cards or article CTA", () => {
  const copy = structuredClone(tables);
  copy["price_outlook.csv"] = ["support", "resistance"].map((type, i) => ({
    type, label: type, price: i ? "100000" : "80600", outlook_status: "pending", outlook_year: "2026",
    start_date: i ? "2024-12-05" : "2025-11-21", color: "#9ca3af",
  }));
  const dashboard = createDashboard(copy, release, colors, events);
  assert.deepEqual(dashboard.metrics, data().metrics);
  assert.deepEqual(dashboard.cases, []);
  assert.equal(dashboard.charts[0].referenceLines!.length, 2);
  assert.match(renderDashboard(dashboard), /price targets are pending/);
  assert.doesNotMatch(renderDashboard(dashboard), /class="case-grid"|Bitcoin Outlook on Substack/);
  assert.doesNotMatch(renderDashboard(data()), /Bitcoin Outlook on Substack/);
});

test("dated technical levels retain their event dates and chart style without changing annual cases", () => {
  const copy = structuredClone(tables);
  const dates: Record<string, string> = {
    "126219": "2025-10-06", "108287": "2024-12-17", "100000": "2024-12-05",
    "80600": "2025-11-21", "73757": "2024-03-14", "60132": "2026-06-30",
  };
  for (const row of copy["price_outlook.csv"])
    row.start_date = row.type === "case" ? "" : dates[row.price];
  const lines = createDashboard(copy, release, colors, events).charts[0].referenceLines!;
  assert.deepEqual(lines.filter((line) => !line.type), data().charts[0].referenceLines);
  const technical = lines.filter((line) => line.type);
  assert.equal(technical.length, copy["price_outlook.csv"].filter((row) => row.type !== "case").length);
  for (const line of technical) {
    assert.equal(line.startDate, dates[String(line.price)]);
    assert.equal(line.lineStyle, "solid");
    assert.equal(line.labelAlign, "right");
    assert.ok(!line.name.startsWith("Resistance $") && !line.name.startsWith("Support $"));
  }
  const support = copy["price_outlook.csv"].find((row) => row.type === "support")!;
  for (const value of ["", "2026-02-30", "2026-12-01", "2026-6-30"]) {
    support.start_date = value;
    assert.throws(() => createDashboard(copy, release, colors, events), /Invalid outlook start date/);
  }
});
test("every seasonal observation, average and median includes 2017 while hiding 2017 by default on the chart", () => {
  for (const p of data().charts.slice(1)) {
    const period = p.id.endsWith("mtd") ? "mtd" : "ytd",
      sourceRows = tables[period + "_price_paths.csv"],
      expected = reference.seasonal[period + "_price_paths.csv"],
      pastYears = Object.keys(sourceRows[0]).filter((k) => /^\d{4}$/.test(k) && k !== "2026").sort();
    for (const s of p.series) {
      if (s.id === "mean" || s.id === "median") {
        const computed = sourceRows.map((row) => {
          const vals = pastYears
            .map((y) => num(row[y]))
            .filter((n): n is number => n !== null)
            .sort((a, b) => a - b);
          if (!vals.length) return null;
          if (s.id === "mean") return vals.reduce((a, b) => a + b, 0) / vals.length;
          return vals.length % 2
            ? vals[Math.floor(vals.length / 2)]
            : (vals[vals.length / 2 - 1] + vals[vals.length / 2]) / 2;
        });
        assert.deepEqual(s.values, computed, `${period} ${s.id} includes 2017`);
      } else if (s.id === "2017") {
        assert.deepEqual(
          s.values,
          sourceRows.map((r: Row) => num(r["2017"])),
          `${period} 2017`,
        );
      } else {
        assert.deepEqual(
          s.values,
          expected.map((r: Row) => r[s.id]),
          s.id,
        );
      }
    }
    assert.equal(p.x[0], 0);
    assert.equal(
      p.series.some((s) => s.id === "2017"),
      true,
    );
    assert.deepEqual(p.defaultHiddenSeries, ["2017"]);
  }
});
test("all snapshot values and exact 30-calendar-day comparisons agree with the release", () => {
  for (const m of data().metrics) {
    const current = tables["summary_history.csv"].find(
        (r) => r.Metric === m.name && r.date.startsWith("2026-09-29"),
      )!,
      prior = tables["summary_history.csv"].find(
        (r) => r.Metric === m.name && r.date.startsWith("2026-08-30"),
      )!;
    assert.equal(m.value, Number(current.Value));
    assert.equal(
      m.change,
      (Number(current.Value) - Number(prior.Value)) / Number(prior.Value),
    );
    assert.ok(
      reference.snapshot.includes(
        format(
          m.value,
          m.format,
          ["million", "billion", "trillion"].includes(m.format) ? 2 : 0,
        ),
      ),
    );
  }
});
test("CSV parsing preserves nulls, percentages and text; malformed records are rejected", () => {
  assert.equal(num(""), null);
  assert.equal(num("  "), null);
  assert.equal(num(null), null);
  assert.equal(num("0"), 0);
  assert.equal(num("-3.00"), -3);
  assert.deepEqual(
    parseCSV('Asset,Value\n"Gold, spot",\nBTC,1.5\n', "test.csv"),
    [
      { Asset: "Gold, spot", Value: "" },
      { Asset: "BTC", Value: "1.5" },
    ],
  );
  assert.throws(() => parseCSV("A,B\n1,2,3", "test.csv"), /malformed/);
  assert.throws(() => parseCSV("A,A\n1,2", "test.csv"), /duplicate/);
  const broken = structuredClone(tables);
  broken["performance_table.csv"][0].Price = "bad";
  assert.throws(() => validateTables(broken), /invalid number/);
  delete broken["roi_table.csv"];
  assert.throws(() => validateTables(broken));
});
test("seasonal calendars use release cutoffs across month/year boundaries and leap days", () => {
  for (const [date, position] of [
    ["2024-02-28", 59],
    ["2024-02-29", 59],
    ["2024-03-01", 60],
    ["2024-12-31", 365],
    ["2025-01-01", 1],
    ["2025-12-31", 365],
  ] as const) {
    const year = date.slice(0, 4),
      rows = Array.from({ length: 366 }, (_, day) => ({
        day_of_year: String(day),
        "2017": "999999",
        "2020": "100",
        "2021": "120",
        [year]: day <= position ? "500" : "",
      }));
    const p = seasonalPayload(rows, date, "ytd");
    assert.equal(p.readingPoint, position);
    assert.deepEqual(p.defaultHiddenSeries, ["2017"]);
    assert.ok(
      Math.abs(
        p.series.find((s) => s.id === "mean")!.values[0]! -
          (999999 + 100 + 120) / 3,
      ) < 1e-6,
    );
    assert.equal(p.series.find((s) => s.id === "median")!.values[0], 120);
  }
  for (const date of ["2024-02-29", "2025-01-01", "2025-04-30", "2025-12-31"]) {
    const day = Number(date.slice(8)),
      rows = Array.from({ length: day + 1 }, (_, i) => ({
        day: String(i),
        "2020": "100",
        [date.slice(0, 4)]: i <= day ? "200" : "",
      }));
    assert.equal(seasonalPayload(rows, date, "mtd").readingPoint, day);
  }
  assert.throws(() => iso("2025-02-29"), /Invalid date/);
});
test("inconsistent cutoffs, calendar gaps and invalid candles fail preparation", () => {
  const broken = structuredClone(tables);
  broken["summary_history.csv"][0].date = "2000-01-01";
  assert.throws(
    () => createDashboard(broken, release, colors, events),
    /31 unique dates/,
  );
  const candle = structuredClone(tables);
  candle["bitcoin_candles.csv"].at(-1)!.complete = "perhaps";
  assert.throws(
    () => createDashboard(candle, release, colors, events),
    /Invalid monthly candles/,
  );
  const chart = structuredClone(tables);
  chart["onchain_price_models.csv"].at(-1)!.date = "2026-09-30";
  assert.throws(
    () => createDashboard(chart, release, colors, events),
    /cutoff/,
  );
  const missing = structuredClone(tables);
  missing["mtd_price_paths.csv"].at(-2)!["2026"] = "";
  assert.throws(
    () => createDashboard(missing, release, colors, events),
    /cutoff/,
  );
});
test("hash mismatch, missing files and malformed CSVs preserve the previous generated site and build", () => {
  const before = readFileSync(resolve(root, "build/index.html")),
    generated = readFileSync(resolve(root, ".generated/index.html"));
  const broken = mkdtempSync(resolve(tmpdir(), "ss-dashboard-broken-"));
  cpSync(directory, broken, { recursive: true });
  try {
    writeFileSync(resolve(broken, "summary_table.csv"), "changed");
    assert.throws(() => prepareData(broken), /hash\/size mismatch/);
    // Even a matching manifest cannot make syntactically broken CSV acceptable.
    const malformed = 'Metric,Value,Label\n"broken';
    writeFileSync(resolve(broken, "summary_table.csv"), malformed);
    const badManifest = structuredClone(release);
    badManifest.files["summary_table.csv"] = {
      sha256: hash(malformed),
      size_bytes: Buffer.byteLength(malformed),
    };
    writeFileSync(
      resolve(broken, "release_manifest.json"),
      JSON.stringify(badManifest),
    );
    assert.throws(() => prepareData(broken), /malformed/);
    rmSync(resolve(broken, "roi_table.csv"));
    assert.throws(() => loadVerified(broken));
    assert.deepEqual(readFileSync(resolve(root, "build/index.html")), before);
    assert.deepEqual(
      readFileSync(resolve(root, ".generated/index.html")),
      generated,
    );
  } finally {
    rmSync(broken, { recursive: true, force: true });
  }
});
test("missing optional metric observations render as unavailable without inventing zero", () => {
  const missing = structuredClone(tables),
    name = "Bitcoin Miner Revenue";
  missing["summary_table.csv"].find((r) => r.Metric === name)!.Value = "";
  missing["summary_history.csv"].find(
    (r) => r.Metric === name && iso(r.date) === release.report_date,
  )!.Value = "";
  const d = createDashboard(missing, release, colors, events);
  assert.equal(d.metrics.find((m) => m.name === name)!.value, null);
  assert.equal(d.metrics.find((m) => m.name === name)!.change, null);
  assert.ok(renderDashboard(d).includes("Unavailable"));
});
test("semantic HTML includes every section, all rows, null labels, and escaped data", () => {
  const d = data(),
    html = renderDashboard(d);
  assert.equal((html.match(/data-chart-frame=/g) || []).length, 3);
  for (const row of [...d.fundamentals, ...d.roi])
    assert.ok(html.includes(escape(row.Metric || row["Time Frame"])));
  d.roi[0]["ROI (%)"] = "";
  assert.ok(renderDashboard(d).includes("Unavailable"));
  assert.equal(escape('<script>"&'), "&lt;script&gt;&quot;&amp;");
  assert.equal(format(null), "Unavailable");
  assert.equal(format(1.23, "percent", 2), "1.23%");
  assert.ok(html.includes("2026 (YTD)"));
  d.reportDate = "2026-12-31";
  assert.ok(!renderDashboard(d).includes("2026 (YTD)"));
});
test("D2.2/D2.4 upgrades: NUPL label, regime summary, Dataset JSON-LD, lazy seasonal iframes, CTAs, and optional ETF section", () => {
  const d = data();
  assert.equal(d.etf, null);
  assert.equal(d.regimeSummary.length, 2);
  assert.equal(typeof d.sentiment.nupl7d, "number");
  const html = renderDashboard(d);
  assert.ok(html.includes("On-Chain Sentiment (NUPL)"));
  assert.ok(!html.includes("Fear &amp; Greed"));
  assert.ok(html.includes(`7d avg NUPL: ${d.sentiment.nupl7d!.toFixed(2)}`));
  assert.ok(html.includes('class="regime-banner"'));
  assert.ok(html.includes('id="staleness-banner"'));
  assert.ok(html.includes('"@type":"Dataset"'));
  assert.ok(html.includes(`"dateModified":"${d.reportDate}"`));
  assert.ok(html.includes('src="/shared-chart/frame.html"') && html.includes('loading="eager"'));
  assert.ok(html.includes('src="/shared-chart/seasonal-mtd.html"') && html.includes('loading="lazy"'));
  assert.ok(html.includes("https://agent21.secretsatoshis.com/"));
  assert.ok(!html.includes('id="etf-flows"'));

  const withEtf = structuredClone(tables);
  withEtf["etf_totals_daily.csv"] = [
    {
      date: "2026-09-28", total_btc: "1200000", total_flow_btc: "1000", total_flow_usd: "80000000",
      total_net_assets_usd: "96000000000", funds: "2", cumulative_flow_btc: "600000",
      cumulative_flow_usd: "50000000000", flow_weighted_entry_price: "80000",
    },
    {
      date: "2026-09-29", total_btc: "1202000", total_flow_btc: "2000", total_flow_usd: "160000000",
      total_net_assets_usd: "97000000000", funds: "2", cumulative_flow_btc: "602000",
      cumulative_flow_usd: "50160000000", flow_weighted_entry_price: "80010",
    },
  ];
  withEtf["etf_daily.csv"] = [
    {
      fund: "IBIT", date: "2026-09-28", btc_held: "798500", btc_source: "provisional",
      flow_btc: "1000", flow_usd: "80000000",
    },
    {
      fund: "IBIT", date: "2026-09-29", btc_held: "800000", btc_source: "exact",
      net_assets_usd: "64000000000", flow_btc: "1500", flow_usd: "120000000", market_share_pct: "66.6",
    },
    {
      fund: "FBTC", date: "2026-09-29", btc_held: "402000", btc_source: "exact + daily flows",
      net_assets_usd: "33000000000", flow_btc: "500", flow_usd: "40000000", market_share_pct: "33.4",
    },
  ];
  const etfDash = createDashboard(withEtf, release, colors, events);
  assert.ok(etfDash.etf !== null);
  assert.equal(etfDash.etf!.totalBtc, 1_202_000);
  assert.equal(etfDash.etf!.flow7dUsd, 240_000_000);
  assert.equal(etfDash.etf!.funds[0].fund, "IBIT");
  const etfHtml = renderDashboard(etfDash);
  assert.ok(etfHtml.includes('id="etf-flows"'));
  assert.ok(etfHtml.includes("Spot Bitcoin ETF Flows"));
  assert.ok(etfHtml.includes("IBIT"));
  assert.ok(etfHtml.includes("+$240.0M"));
  assert.equal(etfDash.etf!.funds[0].btcSource, "exact");
  assert.equal(etfDash.etf!.funds[0].usesDailyFeed7d, true);
  assert.equal(etfDash.etf!.funds[1].usesDailyFeed7d, true);
  assert.ok(etfHtml.includes("Holdings source"));
  assert.ok(etfHtml.includes("7D flow source"));
  assert.ok(etfHtml.includes("Includes TFTC"));
  assert.ok(etfHtml.includes("etf_health.json"));
  withEtf["etf_daily.csv"][0].btc_source = "carried forward";
  const incomplete = createDashboard(withEtf, release, colors, events);
  assert.equal(incomplete.etf!.funds[0].flow7dUsd, null);
  withEtf["etf_totals_daily.csv"][1].total_flow_usd = "";
  assert.equal(createDashboard(withEtf, release, colors, events).etf!.flow7dUsd, null);
});

test("only a strictly higher close sets a record", () => {
  const describe = (...prices: number[]) => buildRegimeSummary({
    dateLabel: "Jan 1", modelRows: prices.map((price) => ({"BTC Price": String(price)})),
    supplyInProfit: null, sentiment: "", valuation: "", nupl7d: null, etf: null,
  })[0];
  assert.doesNotMatch(describe(100_000), /new daily/);
  assert.match(describe(100_000, 99_960), /less than 0.1% below/);
  assert.match(describe(100_000, 100_000), /matching/);
  assert.match(describe(100_000, 100_001), /new daily/);
});

test("ETF windows preserve source, flag staleness and never bridge absent sessions", () => {
  const sessions = ["2026-12-29", "2026-12-30", "2026-12-31"];
  const rows = sessions.map((date, i) => ({ date, total_btc:"1", total_flow_btc:"1", total_flow_usd:"2",
    flow_status: i ? "complete" : "provisional" }));
  const daily = sessions.map((date) => ({ date, fund:"BTCW", btc_held:"1", btc_source:"estimated from issuer flows",
    flow_source:"estimated", flow_basis:"WisdomTree reported flow", flow_usd:"2", flow_btc:"1" }));
  const t = { "etf_totals_daily.csv": rows, "etf_daily.csv": daily };
  const summary = readEtfSummary(t, null, sessions)!;
  assert.equal(summary.quality7d, "provisional");
  assert.equal(summary.funds[0].flowSource7d, "WisdomTree reported flow");
  assert.equal(summary.flow7dUsd, 6);
  assert.equal(readEtfSummary(t, null, [...sessions, "2027-01-04"])!.delayed, true);
  rows.splice(1, 1);
  assert.equal(readEtfSummary(t, null, sessions)!.flow7dUsd, null);
});
