const { defineConfig, devices } = require("@playwright/test");

// Two servers: one with the committed results, one with an empty results folder.
// Neither needs AWID3, the broker or the models.
const python = process.env.PYTHON || (process.platform === "win32" ? ".venv\\Scripts\\python.exe" : "python");
const server = (port, results, db) => ({
  command: `${python} -m uvicorn src.dashboard:app --port ${port}`,
  url: `http://127.0.0.1:${port}/api/status`,
  reuseExistingServer: false,
  env: { RESULTS_DIR: results, STREAM_DB: db },
});

module.exports = defineConfig({
  testDir: "./e2e",
  workers: 1,
  retries: 0,
  reporter: [["list"], ["json", { outputFile: "e2e/.results/report.json" }]],
  use: { baseURL: "http://127.0.0.1:8090", trace: "retain-on-failure" },
  outputDir: "e2e/.results/output",
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"] } }],
  webServer: [server(8090, "results", "e2e/.results/none.db"), server(8091, "e2e/fixtures/no-results", "e2e/.results/live.db")],
});
