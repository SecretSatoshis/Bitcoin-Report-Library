import { test } from "node:test";
import assert from "node:assert/strict";
import { chartLoader } from "../src/chart-loader";

test("chart loading retries failures, checks revision and rejects wrong dates before rendering", async (t) => {
  const payload = { id: "chart", schemaVersion: 2, reportDate: "2027-01-01", revision: "v2" };
  let calls = 0;
  t.mock.method(globalThis, "fetch", async () => ++calls === 1
    ? new Response("", {status: 503}) : Response.json(payload));
  const load = chartLoader();
  await assert.rejects(load("chart", "/", payload.reportDate), /503/);
  await assert.rejects(load("chart", "/", payload.reportDate, "v1"), /revision/);
  await assert.rejects(load("chart", "/", "2027-01-02"), /date/);
  assert.deepEqual(await load("chart", "/", payload.reportDate, "v2"), payload);
});

test("a stalled fetch times out and a retry gets a new request", async (t) => {
  const payload = { id: "chart", schemaVersion: 2, reportDate: "2027-01-01" };
  let calls = 0;
  t.mock.method(globalThis, "fetch", (_src: string, {signal}: {signal: AbortSignal}) => {
    if (++calls > 1) return Promise.resolve(Response.json(payload));
    return new Promise((_resolve, reject) => {
      const limit = setTimeout(() => reject(new Error("timeout missing")), 2000);
      signal.addEventListener("abort", () => {
        clearTimeout(limit);
        reject(signal.reason);
      });
    });
  });
  const load = chartLoader(10);
  const pending = load("chart", "/", payload.reportDate);
  assert.equal(pending, load("chart", "/", payload.reportDate));
  await assert.rejects(pending, { name: "TimeoutError" });
  assert.deepEqual(await load("chart", "/", payload.reportDate), payload);
  assert.equal(calls, 2);
});
