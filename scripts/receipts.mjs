#!/usr/bin/env node
// Write the provenance facts the site footer publishes ("Receipts").
//
//   node scripts/receipts.mjs --collect   before `vite build`
//   node scripts/receipts.mjs --finish    after `vite build`
//
// The collect step writes static/data/receipts.json so the path is part of the
// build manifest (vite preview will not serve a file added to build/ after the
// fact). The finish step measures the built JS/CSS and overwrites the copy in
// build/, then removes the temporary source file.
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, readdirSync, readFileSync, statSync, unlinkSync, writeFileSync } from 'node:fs';
import { extname, join } from 'node:path';
import { gzipSync } from 'node:zlib';

const webDir = process.cwd();
const root = join(webDir, '..');
const buildDir = join(webDir, 'build');
const sourcePath = join(webDir, 'static', 'data', 'receipts.json');
const builtPath = join(buildDir, 'data', 'receipts.json');
// `vite preview` serves the Vite client output, not build/, so the finished
// facts must land in both copies.
const previewPath = join(webDir, '.svelte-kit', 'output', 'client', 'data', 'receipts.json');
const mode = process.argv[2];

if (mode !== '--collect' && mode !== '--finish') {
  console.error('receipts: pass --collect (before build) or --finish (after build)');
  process.exit(1);
}

function commit() {
  if (process.env.GITHUB_SHA) return process.env.GITHUB_SHA;
  try {
    return execFileSync('git', ['rev-parse', 'HEAD'], { cwd: root, encoding: 'utf8' }).trim();
  } catch {
    return 'dev';
  }
}

function walk(dir) {
  const files = [];
  for (const entry of readdirSync(dir)) {
    const path = join(dir, entry);
    if (statSync(path).isDirectory()) files.push(...walk(path));
    else files.push(path);
  }
  return files;
}

function gzipBytes(dir) {
  return walk(dir)
    .filter((file) => ['.js', '.mjs', '.css'].includes(extname(file).toLowerCase()))
    .reduce((bytes, file) => bytes + gzipSync(readFileSync(file), { level: 9 }).byteLength, 0);
}

if (mode === '--collect') {
  const manifest = JSON.parse(readFileSync(join(root, 'data', 'manifest.json'), 'utf8'));
  const entries = Object.keys(manifest.files ?? {});
  const data =
    entries.length === 0
      ? { state: 'none', label: 'none — synthetic only' }
      : {
          state: 'hashed',
          label: `sha256 ${createHash('sha256').update(JSON.stringify(manifest.files)).digest('hex').slice(0, 12)}`,
          files: entries.length,
        };

  const calibration = JSON.parse(
    readFileSync(join(webDir, 'static', 'data', 'npe-calibration.json'), 'utf8'),
  );

  const receipts = {
    schemaVersion: 1,
    commit: commit(),
    builtAt: new Date().toISOString(),
    data,
    // CI sets this only where the required checks passed; a local build must
    // not pretend to know the test state.
    tests: process.env.BGO_TEST_STATUS ?? 'not recorded in this build',
    bundle: { jsCssGzipBytes: null },
    sbc: {
      pValues: calibration.sbc?.p_values ?? [],
      pass: calibration.sbc?.pass === true,
      simulations: calibration.sbc?.simulations ?? 0,
    },
  };

  writeFileSync(sourcePath, `${JSON.stringify(receipts, null, 2)}\n`);
  console.log(`receipts: collected commit ${receipts.commit.slice(0, 7)}`);
} else {
  if (!existsSync(buildDir)) {
    console.error('receipts: web/build is missing; run `vite build` first');
    process.exit(1);
  }
  if (!existsSync(builtPath)) {
    console.error('receipts: build/data/receipts.json is missing; the collect step did not run');
    process.exit(1);
  }

  const receipts = JSON.parse(readFileSync(builtPath, 'utf8'));
  receipts.bundle = { jsCssGzipBytes: gzipBytes(buildDir) };
  const document = `${JSON.stringify(receipts, null, 2)}\n`;
  writeFileSync(builtPath, document);
  if (existsSync(previewPath)) writeFileSync(previewPath, document);
  if (existsSync(sourcePath)) unlinkSync(sourcePath);
  console.log(
    `receipts: bundle ${(receipts.bundle.jsCssGzipBytes / 1024).toFixed(1)} KB gzip, tests ${receipts.tests}`,
  );
}
