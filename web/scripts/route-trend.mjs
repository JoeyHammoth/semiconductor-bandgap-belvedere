#!/usr/bin/env node
// Print every committed route measurement as one table, so a release can be
// compared with the last one instead of against memory.
//
// Usage (from web/):
//   npm run trend:routes
//   npm run trend:routes -- ../docs/measurements
//
// Reads `docs/measurements/routes-*/` and ignores any file that is not a
// route measurement (the per-run timing traces live there too).
import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';

const root = process.argv[2] ?? '../docs/measurements';

const routeOf = (url) => {
  const path = new URL(url).pathname.replace(/\/$/, '');
  const last = path.split('/').pop();
  // A landing-page URL ends in the Pages base, not in a route name.
  return last === 'semiconductor-bandgap-belvedere' || !last ? '/' : last;
};

const sets = [];
for (const entry of readdirSync(root, { withFileTypes: true })) {
  if (!entry.isDirectory() || !entry.name.startsWith('routes-')) continue;
  const directory = join(root, entry.name);
  for (const file of readdirSync(directory)) {
    if (!file.endsWith('.json')) continue;
    const artifact = JSON.parse(readFileSync(join(directory, file), 'utf8'));
    if (typeof artifact.fcp !== 'number' || !Array.isArray(artifact.fcpPerRun)) continue;
    sets.push({
      measuredAt: String(artifact.measuredAt ?? ''),
      throttle: artifact.throttle ?? 'none',
      route: routeOf(artifact.url),
      runs: artifact.completed ?? artifact.fcpPerRun.length,
      fcp: artifact.fcp,
      low: Math.min(...artifact.fcpPerRun),
      high: Math.max(...artifact.fcpPerRun),
      ttfb: artifact.ttfb,
    });
  }
}

if (sets.length === 0) {
  console.error(`trend:routes: no route measurements under ${root}`);
  process.exit(1);
}

const byOldestFirst = (a, b) =>
  a.measuredAt.localeCompare(b.measuredAt) || a.route.localeCompare(b.route);
sets.sort(byOldestFirst);

console.log('| Measured (UTC) | Route | Throttle | Runs | FCP median | FCP range | TTFB |');
console.log('| --- | --- | --- | --- | --- | --- | --- |');
for (const set of sets) {
  console.log(
    `| ${set.measuredAt.replace('T', ' ').replace(/\.\d+Z$/, '')} | \`${set.route}\` | ${set.throttle} | ${set.runs} | ${set.fcp} ms | ${set.low}–${set.high} ms | ${set.ttfb} ms |`,
  );
}

const byRoute = new Map();
for (const set of sets) {
  if (!byRoute.has(set.route)) byRoute.set(set.route, []);
  byRoute.get(set.route).push(set);
}

console.log('');
for (const [route, history] of [...byRoute].sort(([a], [b]) => a.localeCompare(b))) {
  if (history.length < 2) continue;
  const previous = history.at(-2);
  const latest = history.at(-1);
  const delta = latest.fcp - previous.fcp;
  const sign = delta > 0 ? '+' : '';
  console.log(
    `${route}: ${previous.fcp} ms (${previous.measuredAt.slice(0, 10)}) → ${latest.fcp} ms (${latest.measuredAt.slice(0, 10)}), ${sign}${delta} ms`,
  );
}
