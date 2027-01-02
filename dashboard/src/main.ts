import type { ChartPayload } from "./data";
import { chartLoader } from "./chart-loader";
const toggle = document.querySelector<HTMLButtonElement>("#nav-toggle")!;
const nav = document.querySelector<HTMLElement>("#site-links")!;
function closeMenu() {
  nav.removeAttribute("data-open");
  toggle.setAttribute("aria-expanded", "false");
  toggle.setAttribute("aria-label", "Open menu");
}
toggle.addEventListener("click", () => {
  const open = !nav.hasAttribute("data-open");
  nav.toggleAttribute("data-open", open);
  toggle.setAttribute("aria-expanded", String(open));
  toggle.setAttribute("aria-label", open ? "Close menu" : "Open menu");
});
nav.addEventListener("click", closeMenu);
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    if (nav.hasAttribute("data-open")) {
      closeMenu();
      toggle.focus();
    }
    document.querySelectorAll(".help").forEach((el) => {
      el.removeAttribute("data-open");
      el.setAttribute("data-dismissed", "");
      el.querySelector("button")?.setAttribute("aria-expanded", "false");
    });
  }
});
document
  .querySelectorAll<HTMLButtonElement>(".help-button")
  .forEach((button, i) => {
    const container = button.parentElement!,
      description = container.querySelector<HTMLElement>(".help-text")!;
    description.id = `metric-help-${i}`;
    button.setAttribute("aria-describedby", description.id);
    button.addEventListener("focus", () =>
      container.removeAttribute("data-dismissed"),
    );
    container.addEventListener("mouseenter", () =>
      container.removeAttribute("data-dismissed"),
    );
    container.addEventListener("mouseleave", () =>
      container.removeAttribute("data-dismissed"),
    );
    button.addEventListener("click", () => {
      const open = !container.hasAttribute("data-open");
      container.toggleAttribute("data-open", open);
      container.toggleAttribute("data-dismissed", !open);
      button.setAttribute("aria-expanded", String(open));
    });
  });
const links = document.querySelectorAll<HTMLAnchorElement>(".section-nav a");
const rankToggles = [...document.querySelectorAll<HTMLButtonElement>("[data-rank-toggle]")];
const rankTooltip = document.querySelector<HTMLElement>("#relative-rank-tooltip");
let activeRankChip: HTMLButtonElement | null = null;
function hideRankTooltip() {
  if (rankTooltip) rankTooltip.hidden = true;
  activeRankChip?.removeAttribute("aria-describedby");
  activeRankChip = null;
}
function showRankTooltip(chip: HTMLButtonElement) {
  if (!rankTooltip) return;
  hideRankTooltip();
  activeRankChip = chip;
  rankTooltip.textContent = chip.dataset.rankDescription!;
  rankTooltip.hidden = false;
  chip.setAttribute("aria-describedby", rankTooltip.id);
  const rect = chip.getBoundingClientRect();
  rankTooltip.style.left = `${Math.max(8, Math.min(rect.left, innerWidth - rankTooltip.offsetWidth - 8))}px`;
  rankTooltip.style.top = `${Math.max(8, rect.bottom + rankTooltip.offsetHeight + 8 <= innerHeight
    ? rect.bottom + 8 : rect.top - rankTooltip.offsetHeight - 8)}px`;
}
function selectRankPeriod(button: HTMLButtonElement) {
  hideRankTooltip();
  const period = button.dataset.rankToggle;
  for (const toggle of rankToggles) {
    toggle.setAttribute("aria-pressed", String(toggle === button));
    toggle.tabIndex = toggle === button ? 0 : -1;
  }
  document.querySelectorAll<HTMLButtonElement>("[data-rank-period]").forEach((chip) => {
    chip.hidden = chip.dataset.rankPeriod !== period;
  });
  document.querySelectorAll<HTMLElement>("[data-rank-comparison]").forEach((label) => {
    label.hidden = label.dataset.rankComparison !== period;
  });
}
for (const [index, button] of rankToggles.entries()) {
  button.addEventListener("click", () => selectRankPeriod(button));
  button.addEventListener("keydown", (event) => {
    const next = event.key === "ArrowRight" ? (index + 1) % rankToggles.length
      : event.key === "ArrowLeft" ? (index + rankToggles.length - 1) % rankToggles.length
      : event.key === "Home" ? 0 : event.key === "End" ? rankToggles.length - 1 : null;
    if (next === null) return;
    event.preventDefault();
    selectRankPeriod(rankToggles[next]);
    rankToggles[next].focus();
  });
}
document.querySelectorAll<HTMLButtonElement>("[data-rank-period]").forEach((chip) => {
  chip.addEventListener("mouseenter", () => showRankTooltip(chip));
  chip.addEventListener("focus", () => showRankTooltip(chip));
  chip.addEventListener("click", () => showRankTooltip(chip));
  chip.addEventListener("mouseleave", () => { if (document.activeElement !== chip) hideRankTooltip(); });
  chip.addEventListener("blur", hideRankTooltip);
});
document.addEventListener("keydown", (event) => { if (event.key === "Escape") hideRankTooltip(); });
document.addEventListener("scroll", hideRankTooltip, true);
window.addEventListener("resize", hideRankTooltip);
const correlationTabs = [...document.querySelectorAll<HTMLButtonElement>("[data-correlation-period]")];
function selectCorrelationPeriod(button: HTMLButtonElement) {
  for (const tab of correlationTabs) {
    const selected = tab === button;
    tab.setAttribute("aria-selected", String(selected));
    tab.tabIndex = selected ? 0 : -1;
    document.getElementById(tab.getAttribute("aria-controls")!)!.hidden = !selected;
  }
  document.getElementById("correlation-matrix-title")!.textContent = `${button.dataset.correlationPeriod}-Day Correlation Matrix`;
}
for (const [index, tab] of correlationTabs.entries()) {
  tab.addEventListener("click", () => selectCorrelationPeriod(tab));
  tab.addEventListener("keydown", (event) => {
    const next = event.key === "ArrowRight" ? (index + 1) % correlationTabs.length
      : event.key === "ArrowLeft" ? (index + correlationTabs.length - 1) % correlationTabs.length
      : event.key === "Home" ? 0 : event.key === "End" ? correlationTabs.length - 1 : null;
    if (next === null) return;
    event.preventDefault();
    selectCorrelationPeriod(correlationTabs[next]);
    correlationTabs[next].focus();
  });
}
const sections = new IntersectionObserver(
  (entries) => {
    for (const entry of entries)
      if (entry.isIntersecting)
        links.forEach((link) => {
          if (link.hash === "#" + entry.target.id)
            link.setAttribute("aria-current", "location");
          else link.removeAttribute("aria-current");
        });
  },
  { rootMargin: "-140px 0px -55% 0px" },
);
document
  .querySelectorAll(".dashboard-section")
  .forEach((section) => sections.observe(section));
const loadPayload = chartLoader();
const release = document.querySelector<HTMLElement>("[data-dashboard-date]")!.dataset;
const frames = [
  ...document.querySelectorAll<HTMLIFrameElement>("[data-chart-frame]"),
];
const timers = new Map<string, ReturnType<typeof setTimeout>>();
function clearDeadline(id: string) {
  clearTimeout(timers.get(id));
  timers.delete(id);
}
function fail(id: string, message: string) {
  clearDeadline(id);
  const error = document.querySelector<HTMLElement>(
    `[data-chart-error="${id}"]`,
  )!;
  error.hidden = false;
  error.textContent = `Chart unavailable: ${message}`;
  if (id === "dashboard-price-outlook")
    error.setAttribute("data-price-outlook-error", "");
  const frame = frames.find((item) => item.dataset.chartFrame === id);
  if (!frame) return;
  frame.dataset.chartReady = "failed";
  const retry = document.createElement("button");
  retry.textContent = "Retry chart";
  retry.onclick = () => {
    error.hidden = true;
    frame.dataset.chartReady = "loading";
    // Reload the iframe to reset the one-shot renderer bridge as well as the data.
    frame.src = frame.src;
    timers.set(id, setTimeout(() => fail(id, "Frame load timed out"), 30_000));
  };
  error.append(" ", retry);
}
async function initialize(frame: HTMLIFrameElement) {
  const id = frame.dataset.chartFrame!;
  let payload: ChartPayload;
  try {
    clearDeadline(id);
    payload = await loadPayload(id, frame.dataset.chartSrc!, release.dashboardDate!, release.revision);
  } catch (error) {
    fail(id, (error as Error).message);
    return;
  }
  frame.contentWindow?.postMessage(
    { type: "ss-chart-init", payload },
    location.origin,
  );
  if (!timers.has(id))
    timers.set(
      id,
      setTimeout(() => fail(id, "Renderer did not become ready"), 30000),
    );
}
window.addEventListener("message", (event) => {
  if (event.origin !== location.origin) return;
  const frame = frames.find((f) => f.contentWindow === event.source),
    message = event.data;
  if (!frame || message?.id !== frame.dataset.chartFrame) return;
  if (
    message.type === "ss-chart-size" &&
    Number.isFinite(message.height) &&
    message.height >= 300 &&
    message.height <= 4000
  )
    frame.style.height = `${message.height}px`;
  if (message.type === "ss-chart-ready") {
    if (
      message.reportDate !==
      document.querySelector<HTMLElement>("[data-dashboard-date]")!.dataset
        .dashboardDate
    )
      fail(message.id, "Report date mismatch");
    else {
      clearDeadline(message.id);
      document.querySelector<HTMLElement>(`[data-chart-error="${message.id}"]`)!.hidden = true;
      frame.dataset.chartReady = "true";
    }
  }
  if (message.type === "ss-chart-error") fail(message.id, message.message);
});
// Reveal a subtle staleness warning if the published report date is >48h behind now.
const heroEl = document.querySelector<HTMLElement>("[data-dashboard-date]");
const stalenessBanner = document.querySelector<HTMLElement>("#staleness-banner");
const stalenessText = document.querySelector<HTMLElement>("#staleness-text");
if (heroEl && stalenessBanner && stalenessText) {
  const reportDate = heroEl.dataset.dashboardDate;
  const dateLabel = heroEl.dataset.dashboardDateLabel || reportDate || "";
  if (reportDate) {
    const closeMs = Date.parse(`${reportDate}T23:59:59Z`);
    const ageMs = Date.now() - closeMs;
    if (Number.isFinite(ageMs) && ageMs > 48 * 3600 * 1000) {
      const days = Math.max(2, Math.floor(ageMs / 86400000));
      stalenessText.textContent = `Data notice: Published figures are through ${dateLabel} (${days} days old). Daily updates publish shortly after the UTC close.`;
      stalenessBanner.hidden = false;
    }
  }
}

function isFrameReady(frame: HTMLIFrameElement): boolean {
  try {
    const doc = frame.contentDocument;
    return (
      doc?.readyState === "complete" &&
      doc.URL !== "about:blank" &&
      doc.body?.dataset.chartId === frame.dataset.chartFrame
    );
  } catch {
    return false;
  }
}
// A lazy iframe may never be requested until it enters the viewport.
const waitingForFrame = new IntersectionObserver((entries) => {
  for (const entry of entries) {
    if (!entry.isIntersecting) continue;
    const frame = entry.target as HTMLIFrameElement;
    waitingForFrame.unobserve(frame);
    if (isFrameReady(frame)) continue;
    const id = frame.dataset.chartFrame!;
    if (!timers.has(id))
      timers.set(id, setTimeout(() => fail(id, "Frame load timed out"), 30_000));
  }
});
frames.forEach((frame) => {
  frame.addEventListener("load", () => {
    if (isFrameReady(frame)) initialize(frame);
  });
  if (isFrameReady(frame)) initialize(frame);
  else waitingForFrame.observe(frame);
});
