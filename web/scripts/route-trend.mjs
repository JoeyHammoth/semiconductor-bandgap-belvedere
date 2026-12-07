#!/usr/bin/env node
// Print every committed route measurement as one table, so a release can be
// compared with the last one instead of against memory. With `--write`, the
// same table is regenerated into the marked block in CHANGELOG.md.
//
// Usage (from web/):
//   npm run trend:routes
//   npm run trend:routes -- ../docs/measurements
//   npm run trend:routes -- ../docs/measurements/routes-2026-12-07
//   npm run trend:routes -- --write
//
// Reads every `routes-*/` set under a measurements directory, or one set when
// given the set directory itself, and ignores any file that is not a route
// measurement (the per-run timing traces live there too).
import { readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { basename, join } from 'node:path';
import { format as formatMarkdown } from 'prettier';

const START = '<!-- route-trend:start -->';
const END = '<!-- route-trend:end -->';

const args = process.argv.slice(2);
const write = args.includes('--write');
const root = args.find((arg) => !arg.startsWith('--')) ?? '../docs/measurements';
const changelog = '../CHANGELOG.md';

const routeOf = (url) => {
  const path = new URL(url).pathname.replace(/\/$/, '');
  const last = path.split('/').pop();
  // A landing-page URL ends in the Pages base, not in a route name.
  return last === 'semiconductor-bandgap-belvedere' || !last ? '/' : last;
};

// A set directory can be given directly, which is how CI summarises the run it
// just measured without also listing every committed set.
const directories = basename(root).startsWith('routes-')
  ? [root]
  : readdirSync(root, { withFileTypes: true })
      .filter((entry) => entry.isDirectory() && entry.name.startsWith('routes-'))
      .map((entry) => join(root, entry.name));

if (directories.length === 0) {
  console.error(`trend:routes: no route measurement sets under ${root}`);
  process.exit(1);
}

const sets = [];
for (const directory of directories) {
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

const table = [
  '| Measured (UTC) | Route | Throttle | Runs | FCP median | FCP range | TTFB |',
  '| --- | --- | --- | --- | --- | --- | --- |',
];
for (const set of sets) {
  table.push(
    `| ${set.measuredAt.replace('T', ' ').replace(/\.\d+Z$/, '')} | \`${set.route}\` | ${set.throttle} | ${set.runs} | ${set.fcp} ms | ${set.low}–${set.high} ms | ${set.ttfb} ms |`,
  );
}

const byRoute = new Map();
for (const set of sets) {
  if (!byRoute.has(set.route)) byRoute.set(set.route, []);
  byRoute.get(set.route).push(set);
}

const deltas = [];
for (const [route, history] of [...byRoute].sort(([a], [b]) => a.localeCompare(b))) {
  if (history.length < 2) continue;
  const previous = history.at(-2);
  const latest = history.at(-1);
  const delta = latest.fcp - previous.fcp;
  const sign = delta > 0 ? '+' : '';
  deltas.push(
    `${route}: ${previous.fcp} ms (${previous.measuredAt.slice(0, 10)}) → ${latest.fcp} ms (${latest.measuredAt.slice(0, 10)}), ${sign}${delta} ms`,
  );
}

console.log(table.join('\n'));
if (deltas.length > 0) {
  console.log('');
  for (const line of deltas) console.log(line);
}

if (write) {
  const before = readFileSync(changelog, 'utf8');
  const start = before.indexOf(START);
  const end = before.indexOf(END, start + START.length);
  if (start === -1 || end === -1) {
    console.error(`trend:routes: ${changelog} has no ${START} … ${END} block`);
    process.exit(1);
  }
  const block = [
    START,
    '',
    ...table,
    ...(deltas.length > 0 ? ['', ...deltas.map((line) => `- ${line}`)] : []),
    '',
    END,
  ].join('\n');
  const next = before.slice(0, start) + block + before.slice(end + END.length);
  // Prettier pads markdown tables, and CI checks the changelog, so format the
  // result here instead of leaving a second command to run.
  writeFileSync(changelog, await formatMarkdown(next, { parser: 'markdown' }));
  console.log(`\nwrote the route table into ${changelog}`);
}
