import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig, devices } from "@playwright/test";

const frontend = fileURLToPath(new URL("../", import.meta.url));
const backend = fileURLToPath(new URL("../../Backend/", import.meta.url));
const frontendUrl = "http://127.0.0.1:4173";
const backendUrl = "http://127.0.0.1:8000";

export default defineConfig({
  testDir: ".",
  timeout: 180_000,
  expect: { timeout: 30_000 },
  forbidOnly: Boolean(process.env.CI),
  workers: 1,
  reporter: [["list"], ["html", { open: "never" }]],
  use: {
    ...devices["Desktop Chrome"],
    baseURL: frontendUrl,
    reducedMotion: "reduce",
    screenshot: "only-on-failure",
    trace: "retain-on-failure",
  },
  webServer: [
    {
      command: "python -m uvicorn app.main:app --host 127.0.0.1 --port 8000",
      cwd: backend,
      url: `${backendUrl}/health`,
      timeout: 120_000,
      env: {
        ENVIRONMENT: "test",
        DATABASE_URL: "",
        DB_DIR: join(tmpdir(), `getreport-browser-db-${process.pid}`),
        REDIS_URL: "",
        STORAGE_TYPE: "local",
        CORS_ORIGINS: frontendUrl,
        REQUIRE_AUTH: "false",
        REQUIRE_DURABLE_JOBS: "false",
        API_KEY: "",
        GEMINI_API_KEY: "",
        GOOGLE_API_KEY: "",
        OPENROUTER_API_KEY: "",
        OPENAI_API_KEY: "",
        TYPESAFE_API_KEY: "",
        PDF_ENGINE: "typst",
      },
    },
    {
      command: "npm run preview -- --host 127.0.0.1 --port 4173 --strictPort",
      cwd: frontend,
      url: frontendUrl,
      timeout: 60_000,
    },
  ],
});
