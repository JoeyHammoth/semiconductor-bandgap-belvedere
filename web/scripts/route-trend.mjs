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
//   npm run trend:routes -- ../docs/measurements/routes-ci-2026-12-08-abc1234 \
//     --baseline ../previous --csv ../docs/measurements/routes-ci-2026-12-08-abc1234/route-series.csv
//
// Reads every `routes-*/` set under a measurements directory, or one set when
// given the set directory itself, and ignores any file that is not a route
// measurement (the per-run timing traces live there too).
//
// `--baseline <dir>` compares the latest set per route with the latest set in
// another directory — the `routes` workflow points it at the previous
// `route-medians-<sha>` artifact — and marks a route that rose by at least
// `REGRESSION_MIN_MS` and `REGRESSION_MIN_FRACTION`. It reports; it never
// changes the exit status. On a GitHub runner the same lines are emitted as
// workflow annotations.
//
// `--csv <path>` writes the whole series as CSV. `--csv -` prints only the
// CSV, which is useful when another tool reads it.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { basename, dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { format as formatMarkdown } from 'prettier';

const START = '<!-- route-trend:start -->';
const END = '<!-- route-trend:end -->';
const CHANGELOG = '../CHANGELOG.md';

/** A route must rise by both of these before the comparison calls it out. */
export const REGRESSION_MIN_MS = 150;
export const REGRESSION_MIN_FRACTION = 0.2;

export function routeOf(url) {
  const path = new URL(url).pathname.replace(/\/$/, '');
  const last = path.split('/').pop();
  // A landing-page URL ends in the Pages base, not in a route name.
  return last === 'semiconductor-bandgap-belvedere' || !last ? '/' : last;
}

// A set directory can be given directly, which is how CI summarises the run it
// just measured without also listing every committed set. An artifact zip can
// also lose its directory wrapper, so a directory that holds route JSONs is
// itself one set.
function directoriesFor(root) {
  if (basename(root).startsWith('routes-')) return [root];
  const entries = readdirSync(root, { withFileTypes: true });
  const sets = entries
    .filter((entry) => entry.isDirectory() && entry.name.startsWith('routes-'))
    .map((entry) => join(root, entry.name));
  if (sets.length > 0) return sets;
  return readdirSync(root).some((file) => file.endsWith('.json')) ? [root] : [];
}

export function readSets(root) {
  const sets = [];
  for (const directory of directoriesFor(root)) {
    for (const file of readdirSync(directory)) {
      if (!file.endsWith('.json')) continue;
      const artifact = JSON.parse(readFileSync(join(directory, file), 'utf8'));
      if (typeof artifact.fcp !== 'number' || !Array.isArray(artifact.fcpPerRun)) continue;
      sets.push({
        set: basename(directory),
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
  const byOldestFirst = (a, b) =>
    a.measuredAt.localeCompare(b.measuredAt) || a.route.localeCompare(b.route);
  sets.sort(byOldestFirst);
  return sets;
}

export function renderTable(sets) {
  const table = [
    '| Measured (UTC) | Route | Throttle | Runs | FCP median | FCP range | TTFB |',
    '| --- | --- | --- | --- | --- | --- | --- |',
  ];
  for (const set of sets) {
    table.push(
      `| ${set.measuredAt.replace('T', ' ').replace(/\.\d+Z$/, '')} | \`${set.route}\` | ${set.throttle} | ${set.runs} | ${set.fcp} ms | ${set.low}–${set.high} ms | ${set.ttfb} ms |`,
    );
  }
  return table;
}

export function renderDeltas(sets) {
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
  return deltas;
}

/** Latest set per route; `sets` is sorted oldest first. */
function latestPerRoute(sets) {
  const latest = new Map();
  for (const set of sets) latest.set(set.route, set);
  return latest;
}

/**
 * Compare the latest set in `current` with the latest set per route in
 * `baseline`. Returns markdown lines plus any route that cleared both limits.
 */
export function compareBaseline(
  current,
  baseline,
  { minMs = REGRESSION_MIN_MS, minFraction = REGRESSION_MIN_FRACTION } = {},
) {
  const previous = latestPerRoute(baseline);
  const rows = [];
  const regressions = [];
  for (const [route, latest] of [...latestPerRoute(current)].sort(([a], [b]) =>
    a.localeCompare(b),
  )) {
    const before = previous.get(route);
    if (!before) {
      rows.push(`| \`${route}\` | — | ${latest.fcp} ms | no earlier set |`);
      continue;
    }
    const delta = latest.fcp - before.fcp;
    const sign = delta > 0 ? '+' : '';
    const percent = before.fcp === 0 ? 0 : Math.round((delta / before.fcp) * 100);
    const regressed = delta >= minMs && delta / before.fcp >= minFraction;
    rows.push(
      `| \`${route}\` | ${before.fcp} ms (${before.measuredAt.slice(0, 10)}) | ${latest.fcp} ms | ${sign}${delta} ms (${sign}${percent}%)${regressed ? ' ⚠' : ''} |`,
    );
    if (regressed) regressions.push({ route, before: before.fcp, latest: latest.fcp, delta });
  }
  const limits = `+${minMs} ms and +${Math.round(minFraction * 100)}%`;
  const lines = [
    'Compared with the previous recorded set (latest per route):',
    '',
    '| Route | Previous | Latest | Change |',
    '| --- | --- | --- | --- |',
    ...rows,
    '',
    regressions.length > 0
      ? `${regressions.length} route${regressions.length === 1 ? '' : 's'} above ${limits}: reported, not a gate.`
      : `No route above ${limits}.`,
  ];
  const annotations = regressions.map(
    (entry) =>
      `::warning title=Route first-paint regression::${entry.route} ${entry.before} ms → ${entry.latest} ms (+${entry.delta} ms)`,
  );
  return { lines, regressions, annotations };
}

const csvCell = (value) => {
  const text = String(value ?? '');
  return /[",\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
};

export function toCsv(sets) {
  const header = [
    'measured_at',
    'set',
    'route',
    'throttle',
    'runs',
    'fcp_ms',
    'fcp_low_ms',
    'fcp_high_ms',
    'ttfb_ms',
  ];
  const rows = sets.map((set) =>
    [
      set.measuredAt,
      set.set,
      set.route,
      set.throttle,
      set.runs,
      set.fcp,
      set.low,
      set.high,
      set.ttfb,
    ]
      .map(csvCell)
      .join(','),
  );
  return [header.join(','), ...rows].join('\n') + '\n';
}

export function parseArgs(argv) {
  const options = { root: '../docs/measurements', baseline: null, csv: null, write: false };
  const positionals = [];
  for (let index = 0; index < argv.length; index += 1) {
    const arg = argv[index];
    if (arg === '--write') {
      options.write = true;
      continue;
    }
    if (arg === '--baseline' || arg === '--csv') {
      const value = argv[index + 1];
      if (!value || value.startsWith('--')) throw new Error(`${arg} needs a path`);
      options[arg.slice(2)] = value;
      index += 1;
      continue;
    }
    if (arg.startsWith('--')) throw new Error(`unknown option ${arg}`);
    positionals.push(arg);
  }
  if (positionals.length > 1) throw new Error('expected at most one measurements directory');
  if (positionals[0]) options.root = positionals[0];
  return options;
}

async function main() {
  const options = parseArgs(process.argv.slice(2));
  const sets = readSets(options.root);
  if (sets.length === 0) {
    console.error(`trend:routes: no route measurements under ${options.root}`);
    process.exit(1);
  }

  if (options.csv === '-') {
    process.stdout.write(toCsv(sets));
    return;
  }

  console.log(renderTable(sets).join('\n'));
  const deltas = renderDeltas(sets);
  if (deltas.length > 0) {
    console.log('');
    for (const line of deltas) console.log(line);
  }

  if (options.baseline) {
    let baseline = [];
    try {
      baseline = readSets(options.baseline);
    } catch (cause) {
      console.error(`trend:routes: cannot read ${options.baseline}: ${cause.message}`);
    }
    if (baseline.length === 0) {
      console.error(`trend:routes: no baseline measurements under ${options.baseline}`);
    } else {
      const comparison = compareBaseline(sets, baseline);
      console.log('');
      for (const line of comparison.lines) console.log(line);
      if (process.env.GITHUB_ACTIONS === 'true') {
        for (const annotation of comparison.annotations) console.log(annotation);
      }
    }
  }

  if (options.csv) {
    mkdirSync(dirname(resolve(options.csv)), { recursive: true });
    writeFileSync(options.csv, toCsv(sets));
    console.log(`\nwrote ${options.csv}`);
  }

  if (options.write) {
    const before = readFileSync(CHANGELOG, 'utf8');
    const start = before.indexOf(START);
    const end = before.indexOf(END, start + START.length);
    if (start === -1 || end === -1) {
      console.error(`trend:routes: ${CHANGELOG} has no ${START} … ${END} block`);
      process.exit(1);
    }
    const block = [
      START,
      '',
      ...renderTable(sets),
      ...(deltas.length > 0 ? ['', ...deltas.map((line) => `- ${line}`)] : []),
      '',
      END,
    ].join('\n');
    const next = before.slice(0, start) + block + before.slice(end + END.length);
    // Prettier pads markdown tables, and CI checks the changelog, so format the
    // result here instead of leaving a second command to run.
    writeFileSync(CHANGELOG, await formatMarkdown(next, { parser: 'markdown' }));
    console.log(`\nwrote the route table into ${CHANGELOG}`);
  }
}

const invokedDirectly =
  process.argv[1] !== undefined && resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (invokedDirectly) {
  try {
    await main();
  } catch (cause) {
    console.error(`trend:routes: ${cause.message}`);
    process.exit(1);
  }
}
