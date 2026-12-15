import { defineConfig, devices } from "@playwright/test";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

// Runs against the real server and the built app (`npm run build` first), with an empty data directory.
const PORT = 8790;
process.env.E2E_HOME ??= mkdtempSync(join(tmpdir(), "mpa-e2e-")); // workers re-read this file: keep one home

export default defineConfig({
  testDir: "e2e",
  workers: 1, // the tests share one server
  timeout: 120_000,
  expect: { timeout: 60_000 },
  forbidOnly: !!process.env.CI,
  reporter: process.env.CI ? [["list"], ["html", { open: "never" }]] : "list",
  use: { baseURL: `http://127.0.0.1:${PORT}`, trace: "retain-on-failure" },
  projects: [{ name: "chromium", use: devices["Desktop Chrome"] }],
  webServer: {
    command: `${process.env.MPA_PYTHON ?? "python"} -m mpa.cli serve --port ${PORT} --static web/dist`,
    cwd: "..",
    env: { MPA_HOME: process.env.E2E_HOME },
    url: `http://127.0.0.1:${PORT}/api/v1/system/health`,
    timeout: 60_000,
    stderr: process.env.E2E_SERVER_LOG ? "pipe" : "ignore",
  },
});
