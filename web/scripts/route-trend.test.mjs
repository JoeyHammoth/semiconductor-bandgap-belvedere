import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import {
  compareBaseline,
  parseArgs,
  readSets,
  renderTable,
  routeOf,
  toCsv,
} from './route-trend.mjs';

const artifact = (route, fcp, measuredAt, runs = [fcp]) => ({
  measuredAt,
  url: `https://joeyhammoth.github.io/semiconductor-bandgap-belvedere/${route}/`,
  runs: runs.length,
  throttle: 'slow-4g',
  completed: runs.length,
  fcp,
  fcpPerRun: runs,
  ttfb: 180,
});

function setDirectory(root, name, files) {
  const directory = join(root, name);
  mkdirSync(directory, { recursive: true });
  for (const [file, value] of Object.entries(files)) {
    writeFileSync(join(directory, file), JSON.stringify(value));
  }
  return directory;
}

test('routeOf names the route and folds the landing page', () => {
  assert.equal(
    routeOf('https://joeyhammoth.github.io/semiconductor-bandgap-belvedere/thermal/'),
    'thermal',
  );
  assert.equal(routeOf('https://joeyhammoth.github.io/semiconductor-bandgap-belvedere/'), '/');
});

test('readSets reads one set, ignores traces, and sorts oldest first', () => {
  const root = mkdtempSync(join(tmpdir(), 'route-trend-'));
  try {
    setDirectory(root, 'routes-2026-12-07', {
      'thermal-slow-4g.json': artifact(
        'thermal',
        2724,
        '2026-12-07T08:26:00.130Z',
        [2592, 2724, 2976],
      ),
      'ledger-slow-4g.json': artifact('ledger', 1096, '2026-12-07T09:21:31.000Z'),
      'thermal-trace.json': [{ fcp: 1 }],
    });
    const sets = readSets(root);
    assert.equal(sets.length, 2);
    assert.deepEqual(
      sets.map((set) => set.route),
      ['thermal', 'ledger'],
    );
    assert.equal(sets[0].low, 2592);
    assert.equal(sets[0].high, 2976);
    assert.equal(sets[0].set, 'routes-2026-12-07');
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('readSets treats an unwrapped artifact directory as one set', () => {
  const root = mkdtempSync(join(tmpdir(), 'route-trend-'));
  try {
    const directory = join(root, 'previous');
    mkdirSync(directory, { recursive: true });
    writeFileSync(
      join(directory, 'infer-slow-4g.json'),
      JSON.stringify(artifact('infer', 700, '2026-12-07T10:00:00.000Z')),
    );
    const sets = readSets(directory);
    assert.equal(sets.length, 1);
    assert.equal(sets[0].route, 'infer');
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('renderTable keeps the changelog block format', () => {
  const [header] = renderTable([
    {
      measuredAt: '2026-12-07T08:26:00.130Z',
      route: 'thermal',
      throttle: 'slow-4g',
      runs: 5,
      fcp: 2724,
      low: 2592,
      high: 2976,
      ttfb: 348,
    },
  ]);
  assert.equal(
    header,
    '| Measured (UTC) | Route | Throttle | Runs | FCP median | FCP range | TTFB |',
  );
});

test('compareBaseline flags a rise above both limits and ignores noise', () => {
  const baseline = [
    {
      measuredAt: '2026-12-06T10:00:00.000Z',
      route: 'thermal',
      throttle: 'slow-4g',
      runs: 5,
      fcp: 700,
      low: 690,
      high: 710,
      ttfb: 180,
    },
    {
      measuredAt: '2026-12-06T10:00:00.000Z',
      route: 'infer',
      throttle: 'slow-4g',
      runs: 5,
      fcp: 700,
      low: 690,
      high: 710,
      ttfb: 180,
    },
  ];
  const current = [
    {
      measuredAt: '2026-12-07T10:00:00.000Z',
      route: 'thermal',
      throttle: 'slow-4g',
      runs: 5,
      fcp: 950,
      low: 940,
      high: 960,
      ttfb: 180,
    },
    {
      measuredAt: '2026-12-07T10:00:00.000Z',
      route: 'infer',
      throttle: 'slow-4g',
      runs: 5,
      fcp: 724,
      low: 710,
      high: 740,
      ttfb: 180,
    },
  ];
  const comparison = compareBaseline(current, baseline);
  assert.deepEqual(
    comparison.regressions.map((entry) => entry.route),
    ['thermal'],
  );
  assert.equal(comparison.annotations.length, 1);
  assert.match(comparison.annotations[0], /^::warning /);
  assert.ok(comparison.lines.some((line) => line.includes('⚠')));
});

test('toCsv writes a header and one row per set', () => {
  const csv = toCsv([
    {
      measuredAt: '2026-12-07T08:26:00.130Z',
      set: 'routes-2026-12-07',
      route: 'thermal',
      throttle: 'slow-4g',
      runs: 5,
      fcp: 2724,
      low: 2592,
      high: 2976,
      ttfb: 348,
    },
  ]);
  const [header, row] = csv.trimEnd().split('\n');
  assert.equal(header, 'measured_at,set,route,throttle,runs,fcp_ms,fcp_low_ms,fcp_high_ms,ttfb_ms');
  assert.equal(
    row,
    '2026-12-07T08:26:00.130Z,routes-2026-12-07,thermal,slow-4g,5,2724,2592,2976,348',
  );
});

test('parseArgs keeps the baseline path out of the positional root', () => {
  const options = parseArgs([
    '--baseline',
    '../previous',
    '--csv',
    'series.csv',
    'docs/measurements/routes-ci-2026-12-08-abc1234',
  ]);
  assert.equal(options.root, 'docs/measurements/routes-ci-2026-12-08-abc1234');
  assert.equal(options.baseline, '../previous');
  assert.equal(options.csv, 'series.csv');
  assert.equal(options.write, false);
  assert.throws(() => parseArgs(['--baseline']), /needs a path/);
});
