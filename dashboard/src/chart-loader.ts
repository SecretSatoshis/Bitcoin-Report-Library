import type { ChartPayload } from "./data";

// Deduplicate only in-flight requests. A failed request must never poison a retry.
export function chartLoader(timeout = 15_000) {
  const pending = new Map<string, Promise<ChartPayload>>();
  return function load(id: string, src: string, reportDate: string, revision?: string) {
    const key = JSON.stringify([id, src, reportDate, revision]);
    const current = pending.get(key);
    if (current) return current;
    const request = fetch(src, { cache: "no-cache", signal: AbortSignal.timeout(timeout) })
      .then(async (response) => {
        if (!response.ok) throw new Error("Chart data returned " + response.status);
        const payload: ChartPayload = await response.json();
        if (payload.schemaVersion !== 2 || payload.id !== id) throw new Error("Chart data mismatch");
        if (payload.reportDate !== reportDate) throw new Error("Report date mismatch");
        if (revision && payload.revision !== revision) throw new Error("Report revision mismatch");
        return payload;
      })
      .finally(() => pending.delete(key));
    pending.set(key, request);
    return request;
  };
}
