import assert from 'node:assert/strict';
import test from 'node:test';
import { chartSvg, parseArgs, tickStep } from './route-chart.mjs';

const set = (route, fcp, measuredAt) => ({
  set: 'routes-2026-12-07',
  measuredAt,
  route,
  throttle: 'slow-4g',
  runs: 5,
  fcp,
  low: fcp - 50,
  high: fcp + 50,
  ttfb: 180,
});

const series = [
  set('thermal', 2724, '2026-12-07T08:26:00.000Z'),
  set('ledger', 1412, '2026-12-07T09:21:00.000Z'),
  set('thermal', 1932, '2026-12-07T10:18:00.000Z'),
  set('ledger', 1096, '2026-12-07T10:24:00.000Z'),
];

test('tickStep rounds a span to a readable tick', () => {
  assert.equal(tickStep(800), 200);
  assert.equal(tickStep(50), 20);
  assert.equal(tickStep(0), 100);
});

test('chartSvg draws one line per route without gaps', () => {
  const svg = chartSvg(series);
  assert.match(svg, /^<svg xmlns=/);
  assert.match(svg, /4 recorded sets, 1096–2724 ms/);
  // Two routes, each with two points and therefore one polyline.
  assert.equal(svg.match(/<polyline /g).length, 2);
  assert.equal(svg.match(/<circle /g).length, 4);
  assert.match(svg, />\/thermal</);
  assert.match(svg, />\/ledger</);
  assert.doesNotMatch(svg, /NaN|undefined/);
});

test('chartSvg is deterministic', () => {
  assert.equal(chartSvg(series), chartSvg(series));
});

test('chartSvg centres a single set in the plot', () => {
  const svg = chartSvg([set('thermal', 2000, '2026-12-07T08:26:00.000Z')]);
  // PADDDING.left 66 + plotWidth 544 / 2.
  assert.match(svg, /<circle cx="338"/);
  assert.doesNotMatch(svg, /<polyline /);
});

test('chartSvg rejects an empty series', () => {
  assert.throws(() => chartSvg([]), /no measurements to chart/);
});

test('parseArgs reads the optional directory and --out', () => {
  assert.deepEqual(parseArgs([]), {
    root: '../docs/measurements',
    out: '../docs/measurements/route-series.svg',
  });
  assert.equal(parseArgs(['../other', '--out', 'x.svg']).out, 'x.svg');
  assert.throws(() => parseArgs(['--out']), /--out needs a path/);
  assert.throws(() => parseArgs(['--nope']), /unknown option/);
});
