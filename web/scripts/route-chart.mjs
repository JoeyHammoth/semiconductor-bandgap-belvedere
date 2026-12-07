#!/usr/bin/env node
// Draw every committed route measurement as one SVG, so the series a release
// commits can be read as a trend instead of a table of numbers.
//
// Usage (from web/):
//   npm run chart:routes
//   npm run chart:routes -- ../docs/measurements
//   npm run chart:routes -- ../docs/measurements/routes-ci-2026-12-08-abc1234 \
//     --out ../docs/measurements/route-series.svg
//
// The output is deterministic: the same measurements always produce the same
// bytes, so a rerun of the command either changes nothing or shows a real
// change. No clock, no font, no network.
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { readSets } from './route-trend.mjs';

const WIDTH = 760;
const HEIGHT = 380;
const PADDING = { top: 56, right: 150, bottom: 52, left: 66 };

// Chosen to stay distinguishable on a white page and in print; the order is
// stable so a route keeps its colour as sets are added.
const COLORS = [
  '#1f6feb',
  '#d29922',
  '#3fb950',
  '#a371f7',
  '#f85149',
  '#0d9488',
  '#8b949e',
  '#c2410c',
];

const font = 'ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif';
const ink = '#1f2328';
const muted = '#656d76';
const grid = '#d8dee4';

/** Round the tick step to 1/2/2.5/5 × 10^k so the labels stay readable. */
export function tickStep(span, target = 4) {
  if (!(span > 0)) return 100;
  const raw = span / target;
  const power = 10 ** Math.floor(Math.log10(raw));
  const norm = raw / power;
  const step = norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 2.5 ? 2.5 : norm <= 5 ? 5 : 10;
  return step * power;
}

const escape = (text) =>
  String(text).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

/**
 * `sets` is what `readSets` returns: one record per measured route, oldest
 * first. A route is a line over the chronological position of each set, so
 * runs made together line up even when they are minutes apart.
 */
export function chartSvg(sets) {
  if (sets.length === 0) throw new Error('no measurements to chart');

  const routes = [...new Set(sets.map((set) => set.route))].sort((a, b) => a.localeCompare(b));
  const color = new Map(routes.map((route, index) => [route, COLORS[index % COLORS.length]]));
  const position = new Map();
  sets.forEach((set, index) => {
    if (!position.has(set)) position.set(set, index);
  });

  const values = sets.map((set) => set.fcp);
  const lowest = Math.min(...values);
  const highest = Math.max(...values);
  const step = tickStep(highest - lowest || 200);
  const yMin = Math.floor(lowest / step) * step;
  const yMax = Math.ceil(highest / step) * step;
  const plotWidth = WIDTH - PADDING.left - PADDING.right;
  const plotHeight = HEIGHT - PADDING.top - PADDING.bottom;
  const x = (index) =>
    sets.length === 1
      ? PADDING.left + plotWidth / 2
      : PADDING.left + (index / (sets.length - 1)) * plotWidth;
  const y = (value) => PADDING.top + plotHeight - ((value - yMin) / (yMax - yMin)) * plotHeight;

  const parts = [];
  parts.push(
    `<svg xmlns="http://www.w3.org/2000/svg" width="${WIDTH}" height="${HEIGHT}" viewBox="0 0 ${WIDTH} ${HEIGHT}" role="img" aria-labelledby="chart-title chart-desc" font-family='${font}'>`,
    `<title id="chart-title">Route first paint across recorded sets</title>`,
    `<desc id="chart-desc">Median first contentful paint for ${routes.length} routes over ${sets.length} measurements, from ${lowest} to ${highest} milliseconds.</desc>`,
    `<rect width="${WIDTH}" height="${HEIGHT}" fill="#ffffff"/>`,
    `<text x="${PADDING.left}" y="26" font-size="15" font-weight="600" fill="${ink}">Route first paint (FCP median)</text>`,
    `<text x="${PADDING.left}" y="44" font-size="12" fill="${muted}">${sets.length} recorded set${sets.length === 1 ? '' : 's'}, ${lowest}–${highest} ms, Slow-4G</text>`,
  );

  // Horizontal grid and y labels.
  for (let value = yMin; value <= yMax + step / 2; value += step) {
    const top = Math.round(y(value) * 10) / 10;
    parts.push(
      `<line x1="${PADDING.left}" x2="${PADDING.left + plotWidth}" y1="${top}" y2="${top}" stroke="${grid}" stroke-width="1"/>`,
      `<text x="${PADDING.left - 10}" y="${top + 4}" font-size="11" text-anchor="end" fill="${muted}">${Math.round(value)}</text>`,
    );
  }
  parts.push(
    `<line x1="${PADDING.left}" x2="${PADDING.left}" y1="${PADDING.top}" y2="${PADDING.top + plotHeight}" stroke="${ink}" stroke-width="1"/>`,
    `<text x="16" y="${PADDING.top + plotHeight / 2}" font-size="11" fill="${muted}" transform="rotate(-90 16 ${PADDING.top + plotHeight / 2})" text-anchor="middle">FCP (ms)</text>`,
  );

  // One tick per set, thinned to at most seven labels.
  const every = Math.max(1, Math.ceil(sets.length / 7));
  sets.forEach((set, index) => {
    if (index % every !== 0 && index !== sets.length - 1) return;
    const left = Math.round(x(index) * 10) / 10;
    const label = escape(`${set.measuredAt.slice(5, 10)} ${set.measuredAt.slice(11, 16)}`);
    parts.push(
      `<line x1="${left}" x2="${left}" y1="${PADDING.top + plotHeight}" y2="${PADDING.top + plotHeight + 4}" stroke="${ink}"/>`,
      `<text x="${left}" y="${PADDING.top + plotHeight + 18}" font-size="10" text-anchor="middle" fill="${muted}">${label}</text>`,
    );
  });

  // One polyline per route, with a dot carrying the exact value.
  for (const route of routes) {
    const points = sets
      .map((set, index) => ({ set, index }))
      .filter((entry) => entry.set.route === route);
    const coordinates = points.map((entry) => `${x(entry.index)},${y(entry.set.fcp)}`).join(' ');
    if (points.length > 1) {
      parts.push(
        `<polyline points="${coordinates}" fill="none" stroke="${color.get(route)}" stroke-width="2" stroke-linejoin="round"/>`,
      );
    }
    for (const entry of points) {
      const cx = Math.round(x(entry.index) * 10) / 10;
      const cy = Math.round(y(entry.set.fcp) * 10) / 10;
      parts.push(
        `<circle cx="${cx}" cy="${cy}" r="3" fill="${color.get(route)}"><title>${escape(route)}: ${entry.set.fcp} ms at ${escape(entry.set.measuredAt)}</title></circle>`,
      );
    }
  }

  // Legend, pinned to the right of the plot in alphabetical order.
  routes.forEach((route, index) => {
    const top = PADDING.top + 8 + index * 20;
    parts.push(
      `<rect x="${PADDING.left + plotWidth + 24}" y="${top - 8}" width="10" height="10" fill="${color.get(route)}"/>`,
      `<text x="${PADDING.left + plotWidth + 40}" y="${top}" font-size="11" fill="${ink}">/${route === '/' ? '' : route}</text>`,
    );
  });

  parts.push('</svg>');
  return parts.join('\n') + '\n';
}

export function parseArgs(argv) {
  const options = { root: '../docs/measurements', out: '../docs/measurements/route-series.svg' };
  const positionals = [];
  for (let index = 0; index < argv.length; index += 1) {
    const arg = argv[index];
    if (arg === '--out') {
      const value = argv[index + 1];
      if (!value || value.startsWith('--')) throw new Error('--out needs a path');
      options.out = value;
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

function main() {
  const options = parseArgs(process.argv.slice(2));
  const sets = readSets(options.root);
  if (sets.length === 0) {
    console.error(`chart:routes: no route measurements under ${options.root}`);
    process.exit(1);
  }
  mkdirSync(dirname(resolve(options.out)), { recursive: true });
  writeFileSync(options.out, chartSvg(sets));
  console.log(`chart:routes: wrote ${sets.length} measurements to ${options.out}`);
}

const invokedDirectly =
  process.argv[1] !== undefined && resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (invokedDirectly) {
  try {
    main();
  } catch (cause) {
    console.error(`chart:routes: ${cause.message}`);
    process.exit(1);
  }
}
