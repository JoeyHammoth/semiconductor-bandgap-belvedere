import { defineConfig, devices } from '@playwright/test';

const port = Number(process.env.PLAYWRIGHT_PORT ?? 4173);
const basePath = (process.env.BASE_PATH ?? '').replace(/\/+$/, '');
const baseURL = `http://localhost:${port}${basePath}/`;

export default defineConfig({
  testDir: './tests',
  fullyParallel: true,
  // Three browsers in parallel, each running a WASM scene and then an axe scan,
  // overrun the 30 s default on a busy machine. The work itself finishes in
  // 8-11 s alone; the margin is for contention, not for slower code.
  timeout: 60_000,
  forbidOnly: !!process.env.CI,
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI ? 'github' : 'list',
  use: {
    baseURL,
    trace: 'on-first-retry',
  },
  projects: [
    { name: 'chromium', use: { ...devices['Desktop Chrome'] } },
    { name: 'firefox', use: { ...devices['Desktop Firefox'] } },
    { name: 'webkit', use: { ...devices['Desktop Safari'] } },
  ],
  webServer: {
    command: `npm run build && npm run preview -- --port ${port}`,
    port,
    reuseExistingServer: !process.env.CI,
    timeout: 180_000,
  },
});
