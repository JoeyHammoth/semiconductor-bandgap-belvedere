#!/usr/bin/env node
// Measure the deployed landing page with a real network: TTFB, FCP, LCP.
//
// Usage (from web/):
//   node scripts/measure-deployed.mjs                       # 9 runs, no throttling
//   node scripts/measure-deployed.mjs --throttle slow-4g     # 9 runs, Slow-4G + 4x CPU
//   node scripts/measure-deployed.mjs --runs 5 --url http://localhost:4173/
//   node scripts/measure-deployed.mjs --out ../docs/measurements/deployed.json
//
// Every run gets a fresh browser context, so each one starts with a cold HTTP
// cache. This reports; it does not gate. The Lighthouse CI gate simulates its
// own network and stays the only pass/fail budget.
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname } from 'node:path';
import { format as formatJson } from 'prettier';
import { chromium } from 'playwright';

// Lighthouse's mobile profile: 1.6 Mbit/s down, 750 kbit/s up, 150 ms RTT, 4x CPU.
const slow4g = {
  latency: 150,
  downloadThroughput: (1.6 * 1024 * 1024) / 8,
  uploadThroughput: (750 * 1024) / 8,
  cpuRate: 4,
};

const args = process.argv.slice(2);
const flag = (name, fallback) => {
  const i = args.indexOf(`--${name}`);
  return i === -1 ? fallback : args[i + 1];
};
const url = flag('url', 'https://joeyhammoth.github.io/semiconductor-bandgap-belvedere/');
const runs = Number(flag('runs', 9));
const throttle = flag('throttle', 'none');
const out = flag('out', null);

const median = (values) => {
  const sorted = values.filter((v) => typeof v === 'number').sort((a, b) => a - b);
  if (sorted.length === 0) return null;
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
};
const round = (v) => (typeof v === 'number' ? Math.round(v) : null);

const browser = await chromium.launch({ channel: 'chrome' });
const results = [];

for (let i = 0; i < runs; i += 1) {
  const context = await browser.newContext({
    viewport: { width: 412, height: 915 },
    deviceScaleFactor: 2.625,
    isMobile: true,
    hasTouch: true,
  });
  const page = await context.newPage();
  const cdp = await context.newCDPSession(page);
  if (throttle === 'slow-4g') {
    await cdp.send('Network.enable');
    await cdp.send('Network.emulateNetworkConditions', { offline: false, ...slow4g });
    await cdp.send('Emulation.setCPUThrottlingRate', { rate: slow4g.cpuRate });
  }
  await page.addInitScript(() => {
    window.__lcp = [];
    new PerformanceObserver((list) => {
      for (const entry of list.getEntries()) {
        const element = entry.element;
        window.__lcp.push({
          startTime: entry.startTime,
          size: entry.size,
          element: element
            ? element.tagName +
              (element.className ? '.' + String(element.className).split(' ').join('.') : '')
            : null,
        });
      }
    }).observe({ type: 'largest-contentful-paint', buffered: true });
  });
  try {
    // A run that never reaches `load` should not hold the whole measurement
    // for a minute and a half; the default is 30 s.
    await page.goto(url, { waitUntil: 'load', timeout: 30_000 });
  } catch (error) {
    // One hung run should not throw away the others; record and continue.
    console.error(`run ${i + 1}: navigation failed: ${error.message}`);
    await context.close();
    continue;
  }
  await page.waitForTimeout(throttle === 'slow-4g' ? 3000 : 1500);
  const data = await page.evaluate(() => {
    const navigation = performance.getEntriesByType('navigation')[0];
    const fcp = performance.getEntriesByName('first-contentful-paint')[0];
    const resources = performance.getEntriesByType('resource').map((r) => ({
      name: r.name.split('/').pop(),
      encoded: r.encodedBodySize,
      decoded: r.decodedBodySize,
      start: r.startTime,
      end: r.responseEnd,
    }));
    return {
      ttfb: navigation ? navigation.responseStart : null,
      fcp: fcp ? fcp.startTime : null,
      lcp: window.__lcp.at(-1) ?? null,
      load: navigation ? navigation.loadEventEnd : null,
      resources,
    };
  });
  results.push(data);
  console.log(
    `run ${i + 1}: ttfb=${round(data.ttfb)} fcp=${round(data.fcp)} lcp=${round(data.lcp?.startTime)} load=${round(data.load)}`,
  );
  await context.close();
}

await browser.close();

if (results.length === 0) {
  console.error('measure-deployed: no run completed');
  process.exit(1);
}

const first = results[0];

const summary = {
  measuredAt: new Date().toISOString(),
  url,
  runs,
  throttle,
  completed: results.length,
  ttfb: round(median(results.map((r) => r.ttfb))),
  fcp: round(median(results.map((r) => r.fcp))),
  lcp: round(median(results.map((r) => r.lcp?.startTime))),
  load: round(median(results.map((r) => r.load))),
  lcpElements: [...new Set(results.map((r) => r.lcp?.element))],
  ttfbPerRun: results.map((r) => round(r.ttfb)),
  fcpPerRun: results.map((r) => round(r.fcp)),
  lcpPerRun: results.map((r) => round(r.lcp?.startTime)),
  wasmStart: round(
    median(results.map((r) => r.resources.find((res) => res.name?.endsWith('.wasm'))?.start)),
  ),
  wasm: first.resources.find((r) => r.name?.endsWith('.wasm')) ?? null,
  stylesheets: first.resources.filter((r) => r.name?.endsWith('.css')),
};

console.log(JSON.stringify(summary, null, 2));
if (out) {
  // Prettier's JSON style is what the repo checks, so a committed artifact
  // needs no follow-up `prettier --write`.
  const text = await formatJson(JSON.stringify(summary), { parser: 'json' });
  mkdirSync(dirname(out), { recursive: true });
  writeFileSync(out, text);
  console.log(`wrote ${out}`);
}
