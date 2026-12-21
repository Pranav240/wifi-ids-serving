const { test, expect } = require("@playwright/test");
const { execFileSync } = require("node:child_process");
const fs = require("node:fs");
const path = require("node:path");

const EMPTY = "http://127.0.0.1:8091";
const read = (name) => JSON.parse(fs.readFileSync(path.join("results", name), "utf8"));
const LABEL = {
  win: "INT8 wins", "trade-off": "Trade-off: INT8 is faster but less accurate", "no difference": "No difference that matters",
  loss: "INT8 loses", inconclusive: "Inconclusive",
};

test("loads without errors", async ({ page }) => {
  const problems = [];
  page.on("console", (m) => m.type() === "error" && problems.push(m.text()));
  page.on("pageerror", (e) => problems.push(String(e)));
  page.on("response", (r) => r.status() >= 400 && !r.url().endsWith("/favicon.ico") && problems.push(`${r.status()} ${r.url()}`));
  await page.goto("/");
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("Normal or INT8 model?");
  await expect(page.getByTestId("outcome")).not.toHaveText("Loading…");
  expect(problems.filter((p) => !p.includes("favicon"))).toEqual([]);
});

test("says the traffic is replayed", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByText("replayed AWID3 packet windows")).toBeVisible();
  await expect(page.getByText("No live users")).toBeVisible();
});

test("shows the stream status", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByTestId("stream-status")).toHaveText(/^Finished: 3 replays, [\d,]+ windows answered$/);
});

for (const model of ["CNN", "LSTM", "Transformer"]) {
  test(`shows the recorded ${model} outcome and numbers`, async ({ page }) => {
    const r = read(`ab_${model}.json`);
    await page.goto("/");
    await page.getByRole("button", { name: model }).click();
    await expect(page.getByTestId("outcome")).toHaveText(LABEL[r.outcome]);
    const rows = page.getByTestId("summary").locator("tbody tr");
    await expect(rows).toHaveCount(2);
    await expect(rows.nth(0)).toContainText(`${r.champion.p50_ms.toFixed(2)} ms`);
    await expect(rows.nth(0)).toContainText(`${(r.champion.accuracy * 100).toFixed(2)}%`);
    await expect(rows.nth(1)).toContainText(`${r.challenger.p50_ms.toFixed(2)} ms`);
    await expect(rows.nth(1)).toContainText(`${(r.challenger.accuracy * 100).toFixed(2)}%`);
  });
}

test("draws the latency chart with a tooltip and a table", async ({ page }) => {
  const points = read("ab_CNN.json").latency_over_time;
  await page.goto("/");
  const svg = page.getByTestId("latency-chart").locator("svg");
  await expect(svg.locator("path.champion")).toHaveAttribute("d", new RegExp(`^M(?:[^L]+L){${points.length - 1}}[^L]+$`));
  await expect(svg.locator("path.challenger")).toHaveCount(1);
  await svg.hover({ position: { x: 300, y: 100 } });
  await expect(page.locator("#tip")).toHaveText(/^Part \d+: champion [\d.]+ ms, challenger [\d.]+ ms$/);
  await page.getByText("Show as table").click();
  await expect(page.locator("#points tbody tr")).toHaveCount(points.length);
  await expect(page.locator("#points tbody tr").first()).toContainText(points[0].champion.toFixed(3));
});

test("fits a phone screen", async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 800 });
  await page.goto("/");
  await expect(page.getByTestId("latency-chart").locator("svg")).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  const label = await page.getByTestId("latency-chart").locator("svg text").first().boundingBox();
  expect(label.height).toBeGreaterThan(11);          // readable, not scaled down with the chart
});

test("without results it says so, and shows a replay while it runs", async ({ page }) => {
  await page.goto(EMPTY);
  await expect(page.getByTestId("outcome")).toHaveText("No result yet");
  await expect(page.getByTestId("stream-status")).toHaveText("No replay has run yet");
  // a replay starts: three answers arrive in the database
  const python = process.env.PYTHON || (process.platform === "win32" ? ".venv\\Scripts\\python.exe" : "python");
  execFileSync(python, ["-c", `
import os, sqlite3, time
from src.stream import SCHEMA
db = sqlite3.connect(os.path.join("e2e", ".results", "live.db"))
db.execute(SCHEMA)
for i in range(3):
    db.execute("INSERT OR REPLACE INTO requests VALUES ('LSTM', ?, ?, 'champion', 1, 1, 'Normal', 200, ?)", [i, i, time.time()])
db.commit()`]);
  await expect(page.getByTestId("stream-status")).toHaveText(/^Running: LSTM, 3 of/, { timeout: 8000 });
});
